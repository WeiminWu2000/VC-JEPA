from common import read, save, sha, digest, rng, split, Path, np
import h5py
from scipy import sparse
import csv


def column(g, k):
    a = g[k]
    if isinstance(a, h5py.Dataset):
        return a.asstr()[:]
    if "values" in a:
        return np.where(a["mask"][:], "", a["values"].asstr()[:])
    cats = a["categories"].asstr()[:]
    return np.append(cats, "")[a["codes"][:]]


def tokenize(row, cid):
    x = row.data
    bins = np.quantile(x, np.linspace(0, 1, 50))
    left = np.digitize(x, bins)
    values = np.ceil(
        left
        + rng("bin/" + cid).random(len(x)) * (np.digitize(x, bins, right=True) - left)
    ).astype("i1")
    assert values.min() >= 1 and values.max() <= 50
    idx = (
        rng("gene/" + cid).choice(len(x), 600, replace=False)
        if len(x) > 600
        else np.arange(len(x))
    )
    return row.indices[idx], values[idx]


def main():
    if Path("data/audit.json").exists():
        return
    src = "raw/rna.h5ad"
    assert sha(src, "md5") == "a662a8d96be9aaa584aee1c33c37b8d2"
    vocab = read("raw/vocab.json")
    with h5py.File(src) as f:
        o = f["obs"]
        v = f["var"]
        ids = column(o, o.attrs["_index"])
        genes = column(v, v.attrs["_index"])
        donor = column(o, "donor")
        visit = column(o, "time")
        assert (
            len(ids) == len(set(ids)) == 161764
            and all(ids)
            and all(donor)
            and all(visit)
        )
        assert (
            len(genes) == 20729 and all(genes) and len(set(genes) & set(vocab)) > 10000
        )
        assert np.array_equal(
            column(o, "orig.ident"), [d + "_" + t for d, t in zip(donor, visit)]
        )
        groups = split(donor)
        counts = {
            d: {t: int(np.sum((donor == d) & (visit == t))) for t in sorted(set(visit))}
            for d in sorted(set(donor))
        }
        assert len(set(visit)) == 3 and all(
            min(x.values()) > 0 for x in counts.values()
        )
        x = f["X"]
        shape = tuple(x.attrs["shape"])
        assert shape == (len(ids), len(genes))
        mat = {"csr_matrix": sparse.csr_matrix, "csc_matrix": sparse.csc_matrix}[
            x.attrs["encoding-type"]
        ]((x["data"][:], x["indices"][:], x["indptr"][:]), shape=shape).tocsr()
        for i in range(0, len(mat.data), 10000000):
            a = mat.data[i : i + 10000000]
            assert np.isfinite(a).all() and a.min() >= 0 and (a == np.floor(a)).all()
        mat.eliminate_zeros()
        valid = np.array([vocab.get(g, -1) for g in genes])
        use = np.where(valid >= 0)[0]
        remap = sparse.csr_matrix(
            (np.ones(len(use), "f"), (use, valid[use])), shape=(len(genes), len(vocab))
        )
        raw_n = np.diff(mat.indptr)
        mat = mat @ remap
        mat.sum_duplicates()
        mat.sort_indices()
        n = np.diff(mat.indptr)
        keys = np.array([digest("cell-jepa-v1/" + s) for s in ids])
        audit = dict(
            split=groups,
            visits=counts,
            genes=len(genes),
            unique=len(set(genes)),
            matched=len(set(genes) & set(vocab)),
            donors={},
            raw_sha256=sha(src),
        )
        for role, ds in groups.items():
            rows = []
            for d in ds:
                ix = np.flatnonzero((donor == d) & (n >= 100))
                sel = ix[np.argsort(keys[ix])[:2000]]
                audit["donors"][d] = dict(
                    total=int(sum(donor == d)),
                    empty=int(sum((donor == d) & (raw_n == 0))),
                    eligible=len(ix),
                    selected=len(sel),
                    below100=int(sum((donor == d) & (n < 100))),
                )
                rows.extend(sel)
            g = np.full((len(rows), 601), vocab["<pad>"], "i4")
            g[:, 0] = vocab["<cls>"]
            y = np.full(g.shape, -2, "i1")
            for j, i in enumerate(rows):
                gi, yi = tokenize(mat.getrow(i), ids[i])
                g[j, 1 : 1 + len(gi)] = gi
                y[j, 1 : 1 + len(gi)] = yi
            sparse.save_npz("data/" + role + "_counts.npz", mat[rows])
            np.savez(
                "data/" + role + ".npz",
                genes=g,
                values=y,
                ids=ids[rows].astype(str),
                length=(y > 0).sum(1),
            )
            with open("data/" + role + ".csv", "w") as out:
                w = csv.writer(out)
                w.writerow(["cell", "donor", "visit", "hash"])
                w.writerows(zip(ids[rows], donor[rows], visit[rows], keys[rows]))
            if role == "test":
                labels = column(o, "celltype.l1")
                with open("data/labels.csv", "w") as out:
                    w = csv.writer(out)
                    w.writerow(["cell", "celltype.l1"])
                    w.writerows(zip(ids[rows], labels[rows]))
            print(role, g.shape, flush=True)
        save("data/audit.json", audit)


if __name__ == "__main__":
    main()
