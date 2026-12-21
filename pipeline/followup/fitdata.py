from cohort import D, column, h5py, np, sparse, sha, tokenize, read, digest, save


def main():
    vocab = read("raw/vocab.json")
    assert sha("raw/rna.h5ad") == read("protocol.json")["files"]["raw/rna.h5ad"]
    with h5py.File("raw/rna.h5ad") as f:
        ids = column(f["obs"], "_index")
        donor = column(f["obs"], "donor")
        genes = column(f["var"], "_index")
        group = f["X"]
        m = sparse.csr_matrix(
            tuple(group[k][:] for k in ["data", "indices", "indptr"]),
            shape=group.attrs["shape"],
        )
        m.eliminate_zeros()
        valid = np.array([vocab.get(g, -1) for g in genes])
        use = np.flatnonzero(valid >= 0)
        remap = sparse.csr_matrix(
            (np.ones(len(use), "f"), (use, valid[use])), shape=(len(genes), len(vocab))
        )
        ix = sorted(
            np.flatnonzero(donor == "P4"),
            key=lambda i: digest("cell-jepa-v1/" + ids[i]),
        )
        ix = [
            i
            for i in ix
            if (valid[m.indices[m.indptr[i] : m.indptr[i + 1]]] >= 0).sum() >= 100
        ][:11000]
        assert len(ix) == 11000 and np.array_equal(
            ids[ix][:2000], np.load("data/train.npz")["ids"][:2000]
        )
        assert not set(ids[ix]) & set(np.load(D / "fresh.npz")["ids"])
        x = m[ix].astype("f")
        del m
        x.sort_indices()
        sparse.save_npz(D / "fit_native.npz", x, compressed=False)
        mat = x @ remap
        mat.sort_indices()
        g = np.full((len(ix), 601), vocab["<pad>"], "i4")
        g[:, 0] = vocab["<cls>"]
        y = np.full(g.shape, -2, "i1")
        for i, cid in enumerate(ids[ix]):
            gi, yi = tokenize(mat.getrow(i), cid)
            g[i, 1 : 1 + len(gi)] = gi
            y[i, 1 : 1 + len(gi)] = yi
        np.savez(
            D / "fit.npz",
            genes=g,
            values=y,
            ids=ids[ix].astype(str),
            length=(y > 0).sum(1),
            vocabulary=valid,
        )
        lookup = np.full(len(vocab), -1)
        lookup[valid[use]] = use
        rr, cc = np.where(g[:, 1:] != vocab["<pad>"])
        sel = sparse.csr_matrix(
            (np.ones(len(rr), "f"), (rr, lookup[g[:, 1:][rr, cc]])), shape=x.shape
        )
        shared = x.multiply(sel).tocsr()
        assert np.array_equal(np.diff(shared.indptr), (y > 0).sum(1))
        sparse.save_npz(D / "fit_shared.npz", shared, compressed=False)
        save(
            "followup/fit.json",
            dict(
                train="P4",
                n=10000,
                dev=1000,
                sha={f.name: sha(f) for f in D.glob("fit*.npz")},
            ),
        )


if __name__ == "__main__":
    main()
