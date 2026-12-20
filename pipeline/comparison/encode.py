"""Fit independent PCA and extract frozen scFoundation embeddings. No annotation access."""

import csv, importlib.util, time
import h5py
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from common import Path, np, sha, read, save
from prepare import column

root = Path("comparison")
vendor = root / "vendor"
model_dir = vendor / "scFoundation-main/model"
cache = root / "cache"
checkpoint = vendor / "models.ckpt"
refs = {
    checkpoint: "9f40bf324d3d0084c4b288d06f5af4fddd12206e2a3f022551d12e89e33a0ea9",
    model_dir
    / "OS_scRNA_gene_index.19264.tsv": "bb337ea195d94e7b033543abc02a42e7060d6562eba97deb077f7dcecec62661",
    model_dir
    / "pretrainmodels/mae_autobin.py": "b68161adf0f6b5be8a0353f8d6f3c00519689498e5cf7a62e4e762a67854ca8f",
    model_dir
    / "pretrainmodels/transformer.py": "dfa1b30e6da09bb25f7c1c05c9d5f41a4a26799f8b250b87f0d187c4373b286c",
}


def counts():
    with h5py.File("raw/rna.h5ad") as f:
        names = column(f["var"], "_index").tolist()
        ids = {s: i for i, s in enumerate(column(f["obs"], "_index"))}
        if not (cache / "native.npz").exists():
            group = f["X"]
            m = sparse.csr_matrix(
                tuple(group[k][:] for k in ["data", "indices", "indptr"]),
                shape=group.attrs["shape"],
            )
            rows = np.concatenate(
                [np.load("data/" + r + ".npz")["ids"] for r in ["train", "test"]]
            )
            assert len(set(rows)) == 14000
            x = m[[ids[c] for c in rows]].astype("f")
            x.eliminate_zeros()
            x.sort_indices()
            sparse.save_npz(cache / "native.npz", x)
    x = sparse.load_npz(cache / "native.npz")
    if not (cache / "shared.npz").exists():
        vocab = read("raw/vocab.json")
        v = np.full(len(vocab), -1)
        for i, g in enumerate(names):
            if g in vocab:
                v[vocab[g]] = i
        genes = np.vstack(
            [np.load("data/" + r + ".npz")["genes"][:, 1:] for r in ("train", "test")]
        )
        rr, cc = np.where(genes != vocab["<pad>"])
        idx = v[genes[rr, cc]]
        assert min(idx) >= 0
        sel = sparse.csr_matrix((np.ones(len(rr), "f"), (rr, idx)), shape=x.shape)
        view = x.multiply(sel).tocsr()
        view.eliminate_zeros()
        assert (np.diff(view.indptr) == (genes != vocab["<pad>"]).sum(1)).all()
        sparse.save_npz(cache / "shared.npz", view)
    return names


def pca(x, view):
    # Normalized dispersion within equal-width bins of log mean.
    x = normalize(x, norm="l1") * 10000
    tr = x[:10000].astype(float)
    mu = tr.mean(axis=0).A1
    var = (tr.power(2).mean(axis=0).A1 - mu**2) * 10000 / 9999
    z = np.full(len(mu), -np.inf)
    bins = np.minimum(19, (np.log1p(mu) / np.log1p(mu.max()) * 20).astype(int))
    for b in range(20):
        ix = (bins == b) & (var > 0) & (mu > 0)
        if ix.sum() > 1:
            disp = np.log(var[ix] / mu[ix])
            z[ix] = (disp - disp.mean()) / max(1e-12, disp.std(ddof=1))
        elif ix.sum():
            z[ix] = 1
    hvg = np.argsort(-z, kind="stable")[:2000]
    assert np.isfinite(z[hvg]).all()
    X = x[:, hvg].toarray()
    np.log1p(X, out=X)
    fit = PCA(n_components=50, svd_solver="randomized", random_state=42).fit(X[:10000])
    np.savez(
        cache / f"PCA_{view}.npz",
        x=normalize(fit.transform(X[10000:])),
        genes=hvg,
        components=fit.components_,
        mean=fit.mean_,
    )


def module(name):
    spec = importlib.util.spec_from_file_location(
        name, model_dir / f"pretrainmodels/{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model():
    import torch

    w = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["cell"]
    c = w["config"]["model_config"][w["config"]["model"]]
    e = c["encoder"]
    assert e["module_type"] == "transformer" and not e["norm_first"]
    m = torch.nn.Module()
    m.token_emb = module("mae_autobin").AutoDiscretizationEmbedding2(
        e["hidden_dim"],
        c["seq_len"],
        c["bin_num"],
        c["bin_alpha"],
        c["mask_token_id"],
        c["pad_token_id"],
    )
    m.pos_emb = torch.nn.Embedding(c["seq_len"] + 1, e["hidden_dim"])
    m.encoder = module("transformer").pytorchTransformerModule(
        c["seq_len"], e["hidden_dim"], e["depth"], e["heads"]
    )
    state = {
        k[6:]: v
        for k, v in w["state_dict"].items()
        if k.startswith(("model.token_emb.", "model.pos_emb.", "model.encoder."))
    }
    m.load_state_dict(state, strict=True)
    print("Strictly loaded", len(state), "encoder tensors")
    torch.backends.mha.set_fastpath_enabled(False)
    return m.eval().requires_grad_(False).cuda()


def encode(m, x, view):
    import torch

    lengths = np.diff(x.indptr)
    assert min(lengths) > 0

    def batch(ix):
        n = lengths[ix]
        width = int(n.max()) + 2
        v = np.zeros((len(ix), width), "f")
        ids = np.zeros(v.shape, "int64")
        for j, i in enumerate(ix):
            row = x.getrow(i)
            total = float(row.sum())
            k = n[j]
            v[j, :k] = np.log1p(row.data.astype(float) / total * 1e4)
            v[j, k : k + 2] = [4, np.log10(total)]
            ids[j, :k] = row.indices
            ids[j, k : k + 2] = [19264, 19265]
        v = torch.from_numpy(v).cuda()
        ids = torch.from_numpy(ids).cuda()
        mask = v == 0
        h = m.encoder(m.token_emb(v[:, :, None]) + m.pos_emb(ids), mask)
        # Same order as get_embedding.py, with reduction excluding padding.
        out = []
        for j, k in enumerate(n):
            out.append(
                torch.cat([h[j, k + 1], h[j, k], h[j, :k].amax(0), h[j, :k].mean(0)])
            )
        return torch.stack(out).cpu().numpy()

    order = np.argsort(lengths)
    out = np.zeros((len(order), 3072), "f")
    start = time.monotonic()
    with torch.inference_mode():
        ix = order[[0, len(order) // 2]]
        both = batch(ix)
        for i, r in zip(ix, both):
            single = batch([i])[0]
            assert (
                np.dot(single, r) / (np.linalg.norm(single) * np.linalg.norm(r))
                > 0.999999
            )
        for i in range(0, len(order), 4):
            ix = order[i : i + 4]
            out[ix] = batch(ix)
            if i % 400 == 0:
                print(view, i, round(time.monotonic() - start, 1), "s")
    assert np.isfinite(out).all() and (np.linalg.norm(out, axis=1) > 0).all()
    np.savez(cache / f"scFoundation_{view}.npz", x=normalize(out), lengths=lengths)


def main():
    protocol = read("protocol.json")
    for f, h in refs.items():
        assert sha(f) == h, f
    for f in ["raw/rna.h5ad", "raw/vocab.json", "data/train.npz", "data/test.npz"]:
        assert sha(f) == protocol["files"][f]
    names = counts()
    with open(model_dir / "OS_scRNA_gene_index.19264.tsv") as f:
        genes = [r["gene_name"] for r in csv.DictReader(f, delimiter="\t")]
    assert len(genes) == len(set(genes)) == 19264
    source = {s: i for i, s in enumerate(names)}
    cols = np.array([source.get(g, -1) for g in genes])
    use = np.where(cols >= 0)[0]
    proj = sparse.csr_matrix(
        (np.ones(len(use), "f"), (cols[use], use)), shape=(len(names), len(genes))
    )
    model = None
    for view in ("shared", "native"):
        x = sparse.load_npz(cache / f"{view}.npz")
        if not (cache / f"PCA_{view}.npz").exists():
            pca(x, view)
        if not (cache / f"scFoundation_{view}.npz").exists():
            if model is None:
                model = load_model()
            mapped = (x[10000:] @ proj).tocsr()
            mapped.sort_indices()
            print(
                view,
                len(use),
                "matched genes, lengths",
                np.percentile(np.diff(mapped.indptr), [0, 50, 100]),
            )
            encode(model, mapped, view)
    save(
        root / "provenance.json",
        dict(
            inputs={str(f): h for f, h in refs.items()},
            plan=sha(root / "plan.md"),
            original=sha("protocol.json"),
            test=sha("data/test.npz"),
            outputs={f.name: sha(f) for f in cache.glob("*_*.npz")},
        ),
    )


if __name__ == "__main__":
    main()
