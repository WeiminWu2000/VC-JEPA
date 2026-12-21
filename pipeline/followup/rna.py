"""Train-fitted RNA covariates and reconstruction context, never using cell types."""

from cohort import D, sparse, np, read
from common import masks
from sklearn.preprocessing import normalize
from comparison import encode as base
import sys, hashlib, time


def data(role, view="native"):
    if role in ["fit", "fresh"]:
        return sparse.load_npz(D / f"{role}_{view}.npz")
    x = sparse.load_npz(f"comparison/cache/{view}.npz")
    return x[:10000] if role == "train" else x[10000:]


def get_tokens(role):
    path = D / f"{role}.npz" if role in ["fit", "fresh"] else "data/" + role + ".npz"
    with np.load(path) as f:
        return [f[k] for k in ["genes", "values", "ids", "length"]]


def prepare_pca():
    base.cache = D
    for view in ("native", "shared"):
        if not (D / f"PCA_{view}.npz").exists():
            x = sparse.vstack(
                (data("fit", view)[:10000], data("fresh", view)), format="csr"
            )
            base.pca(x, view)
            print("PCA", view, x.shape)


def prepare(role):
    v = np.load(D / "fit.npz")["vocabulary"]
    index = np.zeros(len(read("raw/vocab.json")), dtype=np.int32) - 1
    index[v[v >= 0]] = np.where(v >= 0)[0]
    pca = np.load(
        D / "PCA_native.npz"
        if role in ["fit", "fresh"]
        else "comparison/cache/PCA_native.npz"
    )
    hvg, mean, projection = [pca[k] for k in ["genes", "mean", "components"]]
    x = data(role)
    genes, y, ids, length = get_tokens(role)
    assert len(ids) == x.shape[0]
    order = hashlib.sha256(ids.tobytes()).hexdigest()
    rr, cc = np.where(y > 0)
    chosen = index[genes[rr, cc]]
    assert np.all(chosen >= 0)
    x.sort_indices()
    idx = sparse.csr_matrix(
        (np.arange(1, x.nnz + 1, dtype=np.int32), x.indices, x.indptr), shape=x.shape
    )
    pos = np.asarray(idx[rr, chosen]).ravel() - 1
    assert pos.min() >= 0 and np.all(x.indices[pos] == chosen)
    del idx

    def transform(mat):
        t = normalize(mat, norm="l1")[:, hvg].toarray()
        return (np.log1p(t * 1e4) - mean) @ projection.T

    clean = transform(x)
    if role in ["fresh", "test"]:
        np.testing.assert_allclose(normalize(clean), pca["x"], atol=1e-5)
    np.savez(D / f"{role}_rna_clean.npz", x=clean, order=order)
    if role in ["fresh", "test"]:
        return
    t = time.monotonic()
    for epoch in range(5):
        for seed in [17, 42, 73]:
            key = f"{seed}_{epoch}"
            dest = D / f"{role}_rna_{key}.npz"
            if dest.exists():
                continue
            m = masks(ids, length, seed, epoch)
            # Mask other expressed genes independently. The two paths always agree on sampled genes.
            drop = (
                np.random.default_rng([459, seed, epoch]).random(
                    x.nnz, dtype=np.float32
                )
                < 0.4
            )
            drop[pos] = m[rr, cc]
            arr = x.data.copy()
            arr[drop] = 0
            assert np.all((arr[pos] == 0) == m[rr, cc])
            masked = sparse.csr_matrix((arr, x.indices, x.indptr), shape=x.shape)
            z = transform(masked)
            assert np.isfinite(z).all() and not np.array_equal(z, clean)
            tmp = dest.with_suffix(".part.npz")
            np.savez(tmp, x=z, mask=np.packbits(m, axis=1), order=order)
            tmp.replace(dest)
            print(role, key, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    prepare_pca()
    for role in sys.argv[1:]:
        prepare(role)
