from common import Path, np, read, save, sha, digest
from prepare import column, tokenize, h5py, sparse

D = Path("followup/cache")
ds = ["P5", "P3", "P8", "P7", "P2"]


def main():
    protocol = read("protocol.json")
    assert sha("raw/rna.h5ad") == protocol["files"]["raw/rna.h5ad"]
    assert ds == protocol["split"]["train"][1:] + protocol["split"]["validation"]
    vocab = read("raw/vocab.json")
    with h5py.File("raw/rna.h5ad") as f:
        ids = column(f["obs"], "_index")
        donor = column(f["obs"], "donor")
        genes = column(f["var"], "_index")
        group = f["X"]
        x = sparse.csr_matrix(
            tuple(group[k][:] for k in ["data", "indices", "indptr"]),
            shape=group.attrs["shape"],
        )
        x.eliminate_zeros()
        valid = np.array([vocab.get(g, -1) for g in genes])
        use = np.flatnonzero(valid >= 0)
        remap = sparse.csr_matrix(
            (np.ones(len(use), "f"), (use, valid[use])), shape=(len(genes), len(vocab))
        )
        original = set(
            s
            for r in ("train", "test", "validation")
            for s in np.load("data/" + r + ".npz")["ids"]
        )
        chosen = []
        for d in ds:
            ii = np.flatnonzero(donor == d)
            ix = sorted(ii, key=lambda i: digest("cell-jepa-v1/" + ids[i]))
            ix = [
                i
                for i in ix
                if ids[i] not in original
                and (valid[x.indices[x.indptr[i] : x.indptr[i + 1]]] >= 0).sum() >= 100
            ][:2000]
            assert len(ix) == 2000
            chosen += ix
        assert len(set(ids[chosen])) == 10000 and not set(ids[chosen]) & original
        native = x[chosen].astype("f")
        del x
        native.sort_indices()
        sparse.save_npz(D / "fresh_native.npz", native, compressed=False)
        mat = native @ remap
        mat.sort_indices()
        g = np.full((len(chosen), 601), vocab["<pad>"], "i4")
        g[:, 0] = vocab["<cls>"]
        y = np.full(g.shape, -2, "i1")
        for i, cid in enumerate(ids[chosen]):
            gi, yi = tokenize(mat.getrow(i), cid)
            g[i, 1 : 1 + len(gi)] = gi
            y[i, 1 : 1 + len(gi)] = yi
        np.savez(
            D / "fresh.npz",
            genes=g,
            values=y,
            ids=ids[chosen].astype(str),
            length=(y > 0).sum(1),
        )
        lookup = np.full(len(vocab), -1)
        lookup[valid[use]] = use
        rr, cc = np.where(g[:, 1:] != vocab["<pad>"])
        pick = sparse.csr_matrix(
            (np.ones(len(rr), "f"), (rr, lookup[g[:, 1:][rr, cc]])), shape=native.shape
        )
        shared = native.multiply(pick).tocsr()
        assert np.array_equal(np.diff(shared.indptr), (y > 0).sum(1))
        sparse.save_npz(D / "fresh_shared.npz", shared, compressed=False)
        save(
            "followup/cohort.json",
            dict(
                train="P4",
                fresh=ds,
                previous=protocol["split"]["test"],
                sha={f.name: sha(f) for f in D.glob("fresh*.npz")},
                selection="next 2000 eligible after removing all pilot cells, same SHA256 ordering and bins",
            ),
        )


if __name__ == "__main__":
    main()
