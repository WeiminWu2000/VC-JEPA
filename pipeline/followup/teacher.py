"""Label-free target constructed only from the fitting cells."""

from common import np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize
from cohort import D


def features(role, key, centers=None):
    with np.load(D / f"{role}_rna_{key}.npz") as f:
        rna = f["x"]
        order = f["order"].item()
        mask = f["mask"] if key != "clean" else None
    if role == "test":
        assert key == "clean"
        cls = np.vstack([np.load(f"runs/eval/A_{i}.npz")["x"] for i in range(2)])
    else:
        with np.load(D / f"{role}_cls_{key}.npz") as f:
            assert f["order"].item() == order
            if mask is not None:
                assert np.array_equal(f["mask"], mask)
            cls = f["x"]
    if centers is None:
        assert role in ("fit", "train") and key == "clean"
        centers = (cls[:10000].mean(0), rna[:10000].mean(0))
    # Equal cosine weight on centered scGPT and training PCA features.
    z = np.concatenate(
        [normalize(cls - centers[0]), normalize(rna - centers[1])], axis=1
    ) / np.sqrt(2.0)
    return z.astype("f"), centers, mask


def neighborhoods(x, reference, k, exclude=False):
    blocks = []
    for start in range(0, len(x), 512):
        s = x[start : start + 512] @ reference.T
        if exclude:
            j = np.arange(len(s))
            s[j, start + j] = -np.inf
        ids = np.argpartition(-s, k - 1, axis=1)[:, :k]
        dist = np.maximum(1 - np.take_along_axis(s, ids, axis=1), 0)
        w = np.exp(-dist / np.maximum(dist[:, :].max(1, keepdims=True), 1.0e-6))
        blocks.append((ids, w))
    rows = np.arange(len(x) + 1) * k
    return csr_matrix(
        (
            np.vstack([w for _, w in blocks]).ravel().astype(float),
            np.vstack([ids for ids, _ in blocks]).ravel(),
            rows,
        ),
        shape=(len(x), len(reference)),
    )


def targets(x, k=40, power=6, dim=32):
    assert len(x) == 10000
    graph = neighborhoods(x, x, k, True)
    graph = (graph + graph.T) * 0.5
    root = 1 / np.sqrt(graph.sum(1).A1)
    M = diags(root) @ graph @ diags(root)
    vals, V = eigsh(
        M,
        k=dim + 1,
        which="LA",
        v0=np.random.default_rng(42).normal(size=len(x)),
        tol=1e-8,
    )
    assert abs(vals[-1] - 1) < 1.0e-6
    vals = vals[-2::-1]
    V = V[:, -2::-1]
    V *= np.sign(V[np.abs(V).argmax(0), np.arange(dim)])
    y = normalize(root[:, None] * V * vals**power).astype("f")
    assert np.isfinite(y).all()
    return y, vals


def build(role):
    x, centers, _ = features(role, "clean")
    y, vals = targets(x[:10000])
    print("eigenvalues", vals, flush=True)
    np.savez(
        D / f"{role}_teacher.npz",
        target=y,
        eigenvalues=vals,
        cls=centers[0],
        rna=centers[1],
    )


if __name__ == "__main__":
    import sys

    for role in sys.argv[1:]:
        build(role)
