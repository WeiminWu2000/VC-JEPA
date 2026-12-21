"""P4 development only. Evaluate masked expression recovery and graph stability."""

from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score
from adapt import D, SEEDS, get_tokens, load_view, target_stats
from denoise import Student, reliability
from common import read, save, sha
from evaluate import graph
from residual import nearest

ROOT = Path("followup/development")


def make_probe(g, y):
    # A local mean among neighbors expressing this sampled gene, shrunk by
    # one observation toward the fitting-cell mean. All arms share this readout.
    r, c = np.where(y[:10000] > 0)
    inds = (r, g[r, c])
    shape = (10000, 60697)
    counts = csr_matrix((np.ones(len(r), "f"), inds), shape=shape)
    assert counts.max() == 1
    values = csr_matrix((y[r, c].astype("f") / 50, inds), shape=shape)
    prior = target_stats(g[:10000], y[:10000])

    def probe(ids, mask):
        assert ids.shape == (1000, 15) and 0 <= ids.min() and ids.max() < 10000
        row, col = np.where(mask)
        genes = g[10000:][row, col]
        truth = y[10000:][row, col] / 50.0
        assert truth.min() > 0 and len(np.unique(row)) == 1000
        num = prior[genes].astype(float)
        den = np.ones(len(num))
        for j in range(15):
            ix = ids[row, j]
            num += values[ix, genes].A1
            den += counts[ix, genes].A1

        def mse(pred):
            return np.mean(
                np.bincount(row, weights=(pred - truth) ** 2) / np.bincount(row)
            )

        return float(mse(num / den)), float(mse(prior[genes]))

    return probe


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    g, y, ids, n = get_tokens("fit")
    assert len(set(ids)) == 11000
    probe = make_probe(g, y)
    with np.load(D / "fit_teacher.npz") as f:
        centers = f["cls"], f["rna"]
    x = load_view("fit", "clean", centers)[0]
    weights = torch.tensor(reliability())
    assert torch.equal(weights, torch.tensor(read(ROOT / "repeatable/weights.json")))
    records = {}
    for seed in SEEDS:
        view, m = load_view("fit", f"{seed}_4", centers)
        mask = m[10000:].numpy()
        assert np.array_equal(mask.sum(1), n[10000:] * 2 // 5)
        query = view[10000:]
        features = {
            "PCA": (x[:, 512:], query[:, 512:]),
            "weighted_PCA": (x[:, 512:] * weights, query[:, 512:] * weights),
            "scGPT": (x[:, :512], query[:, :512]),
        }
        init = set()
        for method, arm, folder in (
            ("reconstruction", "B", "denoise"),
            ("direct", "C", "denoise"),
            ("weighted", "C", "repeatable"),
        ):
            key = arm + str(seed)
            path = ROOT / folder / (key + ".pt")
            run = read(path.parent / "diagnostics.json")[key]
            assert sha(path) == run["sha"] and run["steps"] == 780
            init.add(run["initial"])
            model = Student().eval()
            model.net.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            features[method] = model(x), model(query)
        assert len(init) == 1
        rows = {}
        for name, (bank, q) in features.items():
            neighbors = nearest(q, bank[:10000]).numpy()
            err, prior = probe(neighbors, mask)
            c, z = [
                graph(torch.nn.functional.normalize(t, dim=1).numpy())[1]
                for t in (bank[10000:], q)
            ]
            assert len(set(c)) > 1 and len(set(z)) > 1
            rows[name] = dict(
                masked_mse=err,
                prior_mse=prior,
                stability=float(adjusted_rand_score(c, z)),
                clean_clusters=len(set(c)),
                masked_clusters=len(set(z)),
            )
            print(seed, name, rows[name], flush=True)
        records[str(seed)] = rows
    save(ROOT / "probe.json", records)


if __name__ == "__main__":
    main()
