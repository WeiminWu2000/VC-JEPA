"""Lock all embeddings before evaluating on the thirteen independent people."""

from common import sha, save, read, Path, np
import csv
import h5py
import multiprocessing
from math import comb
from sklearn.preprocessing import normalize
from evaluate import graph, scores, METRICS

R = Path("wilk")
D = R / "cache"
OUT = R / "results"
SEEDS = (17, 42, 73)
PAIRED = [
    "C",
    "B",
    "original_B",
    "pilot_B",
    "pilot_C",
    "direct_B",
    "direct_C",
    "fusion_B",
    "fusion_C",
]
SINGLE = [
    "A",
    "PCA_native",
    "PCA_shared",
    "scFoundation_native",
    "scFoundation_shared",
    "untrained",
]


def names(k):
    return [k + str(s) for s in SEEDS] if k in PAIRED else [k]


def contrast(a):
    d = np.asarray(a, dtype=float)
    assert d.shape == (13,) and np.isfinite(d).all()
    wins = int((d > 0).sum())
    p = sum(comb(13, i) for i in range(wins, 14)) / 8192
    return dict(
        differences=d.tolist(),
        mean=float(d.mean()),
        wins=wins,
        p=p,
        passes=bool(p < 0.05 and d.mean() > 0),
    )


def lock():
    files = [
        R / "PLAN.md",
        R / "run.sh",
        *R.glob("*.py"),
        Path("evaluate.py"),
        Path("comparison/encode.py"),
        Path("prepare.py"),
        Path("model.py"),
        D / "data.h5ad",
        D / "tokens.npz",
        D / "audit.json",
        D / "cls.npz",
        D / "fused.npz",
        D / "anchored.npz",
        Path("kang/transfer.py"),
        Path("common.py"),
        Path("raw/best_model.pt"),
        Path("raw/vocab.json"),
    ]
    for v in ["native", "shared"]:
        files.extend(
            [D / f"PCA_{v}.npy", D / f"{v}.npz", Path(f"followup/cache/PCA_{v}.npz")]
        )
        files.extend(D / f"scFoundation_{v}_{j}.npz" for j in range(13))
    for seed in SEEDS:
        files.append(Path(f"followup/original/runs/B{seed}/last.pt"))
        for arm in "BC":
            files.extend(
                [
                    Path(f"runs/{arm}{seed}/last.pt"),
                    Path(f"followup/development/denoise/encoders/{arm}{seed}.pt"),
                    Path(f"followup/development/anchored/encoders/{arm}{seed}.pt"),
                ]
            )
    files.extend(
        [
            Path("followup/cache/fit_cls_clean.npz"),
            Path("comparison/vendor/models.ckpt"),
        ]
    )
    state = {str(f): sha(f) for f in sorted(files)}
    assert state[str(D / "data.h5ad")] == read(D / "audit.json")["sha"]
    path = OUT / "lock.json"
    if path.exists():
        assert state == read(path)
    else:
        save(path, state)


def load():
    global data, group, labels
    with np.load(D / "tokens.npz") as f:
        group = f["donor"]
        ix = f["ix"]
        ids = f["ids"]
    assert len(set(ids)) == len(ids) == len(ix)
    assert np.bincount(group).tolist() == read(D / "audit.json")["counts"]
    with np.load(D / "cls.npz") as f:
        assert np.array_equal(ids, f["ids"])
        data = {k: f[k] for k in f.files if k != "ids"}
    with np.load(D / "fused.npz") as f:
        data.update({("fusion_" + k if k[0] in "BC" else k): f[k] for k in f.files})
    with np.load(D / "anchored.npz") as f:
        data.update({k: f[k] for k in f.files})
    for v in ("native", "shared"):
        data["PCA_" + v] = normalize(np.load(D / f"PCA_{v}.npy"))
        assert np.all(np.diff(group) >= 0)
        parts = []
        for j in range(13):
            part = np.load(D / f"scFoundation_{v}_{j}.npz")["x"]
            assert part.shape == ((group == j).sum(), 3072)
            parts.append(part)
        data["scFoundation_" + v] = np.vstack(parts)
    assert set(data) == {k for m in PAIRED + SINGLE for k in names(m)}
    for x in data.values():
        assert len(x) == len(ids) and np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    for seed in SEEDS:
        for a in "BC":
            np.testing.assert_allclose(
                data["fusion_" + a + str(seed)][:, 512:] * np.sqrt(2),
                data["direct_" + a + str(seed)],
                atol=1.0e-6,
            )
    with h5py.File(D / "data.h5ad") as f:
        from prepare import column

        assert np.array_equal(ids, column(f["obs"], "index")[ix].astype(str))
        _, people = np.unique(column(f["obs"], "donor_id"), return_inverse=True)
        assert np.array_equal(group, people[ix])
        labels = column(f["obs"], "cell_type_coarse")[ix].astype(str)
    valid = ~np.isin(
        np.char.lower(np.char.strip(labels)),
        ["", "unknown", "na", "nan", "none", "unassigned"],
    )
    group = group.astype(int)
    group[~valid] = -1
    save(
        OUT / "eligibility.json",
        {
            "scored": np.bincount(group[valid], minlength=13).tolist(),
            "missing": int((~valid).sum()),
        },
    )


def run(j):
    idx = np.flatnonzero(group == j)
    rows = {}
    for k, x in data.items():
        dest = D / f"metric_{j}_{k}.json"
        if not dest.exists():
            z = x[idx]
            _, c = graph(z)
            save(
                dest,
                dict(
                    method=k,
                    donor=j + 1,
                    cells=len(idx),
                    clusters=len(set(c)),
                    **scores(z, labels[idx], c),
                ),
            )
        rows[k] = read(dest)
    print("completed donor", j + 1, len(idx), flush=True)
    return rows


def analyze(rows):
    donors = {
        m: [float(np.mean([r[k]["AvgBIO"] for k in names(m)])) for r in rows]
        for m in PAIRED + SINGLE
    }
    means = {m: float(np.mean(v)) for m, v in donors.items()}
    gaps = {
        m: contrast(np.subtract(donors["C"], v)) for m, v in donors.items() if m != "C"
    }
    result = dict(
        donors=donors,
        means=means,
        comparisons=gaps,
        primary=gaps["B"]["passes"],
        global_p=max(x["p"] for x in gaps.values()),
        all_pass=all(x["passes"] for x in gaps.values()),
    )
    with open(OUT / "scores.csv", "w") as out:
        w = csv.DictWriter(
            out,
            fieldnames=["method", "donor", "cells", "clusters", *METRICS],
            lineterminator="\n",
        )
        w.writeheader()
        for r in rows:
            w.writerows(r.values())
    save(OUT / "summary.json", result)
    print(means, result["primary"], result["global_p"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    assert contrast([1] * 10 + [-1] * 3)["p"] == 378 / 8192
    assert not contrast([1] * 9 + [0] * 4)["passes"]
    lock()
    load()
    with multiprocessing.get_context("fork").Pool(8) as pool:
        analyze(pool.map(run, range(13)))
