"""Clean graphs and off-panel RNA agreement. Only Hao P4, no cell labels."""

from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
import torch
from common import read, save, sha
from evaluate import graph

D = Path("followup/cache")
DEV = Path("followup/development")


def panel():
    for k, v in read("followup/fit.json")["sha"].items():
        assert sha(D / k) == v
    counts = load_npz(D / "fit_native.npz")
    with np.load(D / "fit.npz") as data:
        assert len(set(data["ids"])) == counts.shape[0] == 11000
        candidates = data["vocabulary"] < 0
    pcs = np.load(D / "PCA_native.npz")["genes"]
    candidates[pcs] = False
    selected = np.flatnonzero(candidates & (counts[:10000].getnnz(axis=0) >= 100))
    assert not np.intersect1d(selected, pcs).size and len(selected) > 0
    signal = np.log1p(
        normalize(counts.astype(float), norm="l1")[:, selected].toarray() * 1e4
    )
    # Standardize using fitting cells only. All cells share a library size denominator.
    mu = signal[:10000].mean(0)
    sd = signal[:10000].std(0)
    assert np.all(sd > 0)
    return (signal[10000:] - mu) / sd


def metrics(z, signal):
    knn, groups = graph(normalize(z))
    assert not np.any(knn == np.arange(len(knn))[:, None])
    predicted = signal[knn].mean(1)
    ratio = np.square(signal - predicted).sum() / np.square(signal).sum()
    return (knn, groups), dict(
        clusters=len(set(groups)), neighbor_mse_ratio=float(ratio)
    )


def compare(a, b):
    x, g = a
    y, h = b
    return dict(
        overlap=float((x[:, :, None] == y[:, None, :]).any(2).mean()),
        partition_ari=float(adjusted_rand_score(g, h)),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    signal = panel()
    with np.load(D / "fit_cls_clean.npz") as a, np.load(D / "fit_rna_clean.npz") as b:
        assert a["order"].item() == b["order"].item()
        cls, pc = a["x"][10000:], b["x"][10000:]
    assert len(cls) == len(pc) == len(signal) == 1000
    graphs = {}
    stats = {}
    for k, z in (("PCA", pc), ("scGPT", cls)):
        graphs[k], stats[k] = metrics(z, signal)
    for variant in ("denoise", "anchored"):
        folder = DEV / variant / "encoders"
        info = read(folder / "verification.json")
        for seed in [17, 42, 73]:
            for arm in "BC":
                key = arm + str(seed)
                path = folder / (key + ".pt")
                assert sha(path) == info[key]["artifact"]
                model = torch.jit.load(str(path), map_location="cpu").eval()
                z = model(torch.tensor(cls), torch.tensor(pc)).numpy()
                np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-6)
                name = variant + key
                graphs[name], stats[name] = metrics(z, signal)
                stats[name]["vs_PCA"] = compare(graphs[name], graphs["PCA"])
                if arm == "C":
                    stats[name]["vs_control"] = compare(
                        graphs[name], graphs[variant + "B" + str(seed)]
                    )
    save(
        DEV / "clean_check.json",
        dict(genes=signal.shape[1], cells=len(signal), models=stats),
    )
    print("Off-panel genes", signal.shape[1])
    for k, v in stats.items():
        print(k, v, flush=True)


if __name__ == "__main__":
    main()
