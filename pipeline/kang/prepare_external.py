from common import read, save, sha, digest, Path, np
from prepare import tokenize, column, h5py, sparse
from sklearn.preprocessing import normalize
import csv
from comparison import encode as scf

D = Path("kang/cache")
source = D / "data.h5ad"


def prepare():
    assert (
        sha(source)
        == "e6a5adac64dcdeb36eaba27db49b63e0c64bb0ed4a64c6705971506b41c39830"
    )
    with h5py.File(source) as f:
        ids = f["obs"]["index"].astype(str)
        donor = f["obs"]["replicate"]
        condition = f["obs"]["label"]
        genes = f["var"]["index"].astype(str)
        a = f["X"]
        x = sparse.csc_matrix(
            tuple(a[k][:] for k in ("data", "indices", "indptr")),
            shape=a.attrs["h5sparse_shape"],
        ).tocsr()
        assert np.array_equal(x.sum(1).A1, f["obs"]["nCount_RNA"])
        assert (
            len(set(ids)) == len(ids) == 24673
            and len(set(genes)) == len(genes) == 15706
        )
        assert x.min() >= 0 and np.all(x.data == np.floor(x.data))
        assert (
            set(donor) == set(range(8))
            and len(set(f["uns/replicate_categories"][:])) == 8
        )
    x.eliminate_zeros()
    x.sort_indices()
    x = x.astype("f")
    vocab = read("raw/vocab.json")
    valid = np.array([vocab.get(k, -1) for k in genes])
    use = np.where(valid >= 0)[0]
    mapped = x @ sparse.csr_matrix(
        (np.ones(len(use), "f"), (use, valid[use])), shape=(len(genes), len(vocab))
    )
    mapped.sort_indices()
    ok = np.diff(mapped.indptr) >= 100
    ix = np.concatenate(
        [
            sorted(
                np.flatnonzero((donor == j) & ok),
                key=lambda i: digest("cell-jepa-v1/" + ids[i]),
            )[:2000]
            for j in range(8)
        ]
    )
    assert all(set(condition[ix][donor[ix] == j]) == {0, 1} for j in range(8))
    x = x[ix]
    mapped = mapped[ix]
    ids = ids[ix]
    g = np.full((len(ids), 601), vocab["<pad>"], "i4")
    g[:, 0] = vocab["<cls>"]
    v = np.full(g.shape, -2, "i1")
    for i, cid in enumerate(ids):
        gi, vi = tokenize(mapped.getrow(i), cid)
        g[i, 1 : len(gi) + 1] = gi
        v[i, 1 : len(gi) + 1] = vi
    reverse = np.full(len(vocab), -1)
    reverse[valid[use]] = use
    r, c = np.where(v > 0)
    sel = sparse.csr_matrix(
        (np.ones(len(r), "f"), (r, reverse[g[r, c]])), shape=x.shape
    )
    shared = x.multiply(sel).tocsr()
    assert np.array_equal(np.diff(shared.indptr), (v > 0).sum(1))
    np.savez(D / "tokens.npz", genes=g, values=v, ids=ids, ix=ix, donor=donor[ix])
    with h5py.File("raw/rna.h5ad") as f:
        hao = column(f["var"], "_index")
    with open(scf.model_dir / "OS_scRNA_gene_index.19264.tsv") as f:
        foundation = [r["gene_name"] for r in csv.DictReader(f, delimiter="\t")]
    index = {gene: i for i, gene in enumerate(genes)}

    def project(matrix, names):
        cols = np.array([index.get(g, -1) for g in names])
        take = np.flatnonzero(cols >= 0)
        result = (
            matrix
            @ sparse.csr_matrix(
                (np.ones(len(take), "f"), (cols[take], take)),
                shape=(len(genes), len(names)),
            )
        ).tocsr()
        result.sort_indices()
        return result

    audit = dict(
        sha=sha(source),
        cells=len(ids),
        counts=np.bincount(donor[ix]).tolist(),
        vocab_overlap=len(use),
        excluded=int((~ok).sum()),
    )
    for name, mat in [("native", x), ("shared", shared)]:
        sparse.save_npz(D / (name + ".npz"), project(mat, foundation))
        features = project(mat, hao)
        pca = np.load("followup/cache/PCA_" + name + ".npz")
        z = normalize(features, norm="l1")[:, pca["genes"]].toarray()
        projected = (np.log1p(z * 1e4) - pca["mean"]) @ pca["components"].T
        np.save(D / ("PCA_" + name + ".npy"), projected)
        audit[name + "_hvg_overlap"] = sum(k in index for k in hao[pca["genes"]])
    save(D / "audit.json", audit)
    print(audit)


def foundation(view):
    for f, h in scf.refs.items():
        assert sha(f) == h
    scf.cache = D
    x = sparse.load_npz(D / (view + ".npz"))
    model = scf.load_model()
    donor = np.load(D / "tokens.npz")["donor"]
    for j in range(8):
        key = f"{view}_{j}"
        if not (D / f"scFoundation_{key}.npz").exists():
            scf.encode(model, x[donor == j], key)
        print("finished", key, flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        prepare()
    else:
        foundation(sys.argv[1])
