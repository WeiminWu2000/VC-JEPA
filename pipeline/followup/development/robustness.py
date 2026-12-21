"""Compare clean and masked partitions of the same unlabeled P4 development cells."""

from itertools import combinations
from statistics import mean
import numpy as np
import torch
from torch.nn.functional import normalize
from sklearn.metrics import adjusted_rand_score
from common import read, save, sha
from adapt import load_view, D, SEEDS
from denoise import Student, out
from evaluate import graph
from residual import nearest, overlap


def partition(x):
    return graph(normalize(x, dim=1).contiguous().numpy())[1]


def measure(bank, queries, reference):
    clean = bank[10000:]
    labels = partition(clean)
    masked = [partition(q) for q in queries]
    assert all(1 < len(np.unique(z)) < 1000 for z in [labels, *masked])
    recalls = [overlap(reference, nearest(q, bank[:10000])) for q in queries]
    return dict(
        by_mask=recalls,
        clean_neighbors=overlap(reference, nearest(clean, bank[:10000])),
        masked_neighbors=mean(recalls),
        agreement=mean(float(adjusted_rand_score(labels, m)) for m in masked),
        between_masks=mean(
            float(adjusted_rand_score(a, b)) for a, b in combinations(masked, 2)
        ),
        clusters=len(set(labels)),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    with np.load(D / "fit_teacher.npz") as a:
        centers = a["cls"], a["rna"]
    clean, _ = load_view("fit", "clean", centers)
    assert clean.shape == (11000, 562)
    ref = nearest(clean[10000:, 512:], clean[:10000, 512:])
    records = {}
    for seed in SEEDS:
        queries = [
            load_view("fit", f"{seed}_{e}", centers)[0][10000:] for e in range(5)
        ]
        entries = {}
        for key, col in (("PCA", slice(512, None)), ("CLS", slice(None, 512))):
            entries[key] = measure(clean[:, col], [q[:, col] for q in queries], ref)
        starts = set()
        for variant in ("direct", "bounded", "anchored"):
            folder = out if variant == "direct" else out.parent / variant
            bounded = variant == "bounded"
            for arm in "BC":
                key = arm + str(seed)
                log = read(folder / "diagnostics.json")[key]
                starts.add(log["initial"])
                path = folder / (key + ".pt")
                assert sha(path) == log["sha"] and log["steps"] == 780
                model = Student(bounded=bounded).eval()
                model.net.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                z = model(clean)
                qs = [model(q) for q in queries]
                for view, embed in zip([clean, *queries], [z, *qs], strict=True):
                    assert torch.isfinite(embed).all()
                    if bounded:
                        cos = (embed * normalize(view[:, 512:], dim=1)).sum(1)
                        assert cos.min() >= (1.04**-0.5) - 1e-6
                scores = measure(z, qs, ref)
                assert abs(scores["clean_neighbors"] - log["clean"]) < 0.001
                name = variant + "_" + arm
                entries[name] = scores
                print(seed, name, scores, flush=True)
        assert len(starts) == 1
        records[str(seed)] = entries
    save(out.parent / "robustness.json", records)
    for k in entries:
        print(
            k,
            {
                m: round(mean(a[k][m] for a in records.values()), 5)
                for m in entries[k]
                if m != "by_mask"
            },
        )


if __name__ == "__main__":
    main()
