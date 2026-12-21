"""Donor-level inference for a fixed method and all prespecified comparators."""

from itertools import product
from math import comb
import numpy as np


def contrast(x, formal=True):
    a = np.array(x, dtype=float)
    n = len(a)
    wins = int((a > 0).sum())
    assert np.isfinite(a).all()
    v = dict(differences=a.tolist(), mean=float(a.mean()), wins=wins, n=n)
    if formal:
        assert n == 5
        p = sum(comb(n, i) for i in range(wins, n + 1)) / 2**n
        flips = np.array(list(product([-1, 1], repeat=n))) @ a
        v.update(
            p_sign=p,
            p_flip=float(np.mean(flips >= a.sum() - 1.0e-12)),
            passes=p < 0.05 and a.mean() > 0,
        )
    return v


def analyze(rows, formal):
    seeds = [17, 42, 73]
    columns = ["NMI", "ARI", "ASW_raw", "ASW_scaled", "AvgBIO"]
    n = 5 if formal else 2
    refs = [
        "B",
        "original_B",
        "A",
        "PCA_native",
        "PCA_shared",
        "scFoundation_native",
        "scFoundation_shared",
    ]

    def by_donor(key):
        names = (
            [f"{key}{s}" for s in seeds] if key in ["B", "C", "original_B"] else [key]
        )
        assert all(len(rows[k]) == n for k in names)
        return [
            {m: float(np.mean([rows[k][i][m] for k in names])) for m in columns}
            for i in range(n)
        ]

    donors = {k: by_donor(k) for k in ["C", *refs]}
    mean = {
        k: {m: float(np.mean([r[m] for r in d])) for m in columns}
        for k, d in donors.items()
    }
    comparisons = {
        k: contrast(
            [
                a["AvgBIO"] - b["AvgBIO"]
                for a, b in zip(donors["C"], donors[k], strict=True)
            ],
            formal,
        )
        for k in refs
    }
    pairs = {
        str(s): [
            a["AvgBIO"] - b["AvgBIO"]
            for a, b in zip(rows[f"C{s}"], rows[f"B{s}"], strict=True)
        ]
        for s in seeds
    }
    assert abs(np.mean(list(pairs.values())) - comparisons["B"]["mean"]) < 1.0e-12
    out = dict(averages=mean, donors=donors, comparisons=comparisons, paired=pairs)
    if formal:
        out.update(
            primary=comparisons["B"]["passes"],
            global_p=max(v["p_sign"] for v in comparisons.values()),
            all_pass=all(v["passes"] for v in comparisons.values()),
        )
    return out
