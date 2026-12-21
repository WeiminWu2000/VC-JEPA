from comparison import encode as scf
from cohort import D, column, h5py, np, sparse, sha
import csv


def main():
    for f, h in scf.refs.items():
        assert sha(f) == h
    with h5py.File("raw/rna.h5ad") as f:
        names = column(f["var"], "_index")
    with open(scf.model_dir / "OS_scRNA_gene_index.19264.tsv") as f:
        genes = [r["gene_name"] for r in csv.DictReader(f, delimiter="\t")]
    index = {g: i for i, g in enumerate(names)}
    cols = np.array([index.get(g, -1) for g in genes])
    use = np.where(cols >= 0)[0]
    proj = sparse.csr_matrix(
        (np.ones(len(use), "f"), (cols[use], use)), shape=(len(names), len(genes))
    )
    scf.cache = D
    model = scf.load_model()
    for view in ["native", "shared"]:
        mat = (sparse.load_npz(D / f"fresh_{view}.npz") @ proj).tocsr()
        mat.sort_indices()
        for j in range(5):
            name = f"{view}_D{j + 1}"
            dest = D / f"scFoundation_{name}.npz"
            if dest.exists():
                continue
            x = mat[j * 2000 : (j + 1) * 2000]
            order = np.argsort(np.diff(x.indptr))
            features = np.zeros((2000, 3072), "f")
            parts = []
            for i in range(0, 2000, 200):
                tag = f"{name}_{i}"
                part = D / f"scFoundation_{tag}.npz"
                idx = order[i : i + 200]
                if not part.exists():
                    scf.encode(model, x[idx], tag)
                with np.load(part) as data:
                    features[idx] = data["x"]
                parts.append(part)
            assert np.isfinite(features).all()
            np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)
            np.savez(dest, x=features, lengths=np.diff(x.indptr))
            for f in parts:
                f.unlink()
            print("complete", name)


if __name__ == "__main__":
    main()
