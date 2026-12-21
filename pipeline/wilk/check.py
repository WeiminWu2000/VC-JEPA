"""Verify every exported comparison without a GPU, model package or raw RNA."""

from pathlib import Path
from statistics import mean
from itertools import product
from math import isclose
import csv
import json
import sys
import hashlib


def check(folder):
    report = json.loads((folder / "summary.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    eligibility = json.loads((folder / "eligibility.json").read_text())
    assert sum(eligibility["scored"]) + eligibility["missing"] == audit["cells"]
    assert all(
        0 < n <= total
        for n, total in zip(eligibility["scored"], audit["counts"], strict=True)
    )
    lock = json.loads((folder / "lock.json").read_text())
    assert lock["wilk/cache/data.h5ad"] == audit["sha"]
    for f in [*Path(__file__).parent.glob("*.py"), Path(__file__).with_name("PLAN.md")]:
        assert hashlib.sha256(f.read_bytes()).hexdigest() == lock["wilk/" + f.name]
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    fitted = [
        "B",
        "C",
        "original_B",
        "pilot_B",
        "pilot_C",
        "direct_B",
        "direct_C",
        "fusion_B",
        "fusion_C",
    ]
    fixed = [
        "untrained",
        "A",
        "PCA_native",
        "PCA_shared",
        "scFoundation_native",
        "scFoundation_shared",
    ]
    names = {k: [k + str(s) for s in (17, 42, 73)] for k in fitted}
    names.update({k: [k] for k in fixed})
    raw = {}
    for row in rows:
        j = int(row["donor"])
        key = (j, row["method"])
        assert key not in raw and 1 <= j <= 13
        assert int(row["cells"]) == eligibility["scored"][j - 1]
        assert 1 < int(row["clusters"]) < int(row["cells"])
        scaled = (1 + float(row["ASW_raw"])) / 2
        assert isclose(scaled, float(row["ASW_scaled"]), abs_tol=1e-12)
        raw[key] = mean([scaled, float(row["ARI"]), float(row["NMI"])])
        assert isclose(raw[key], float(row["AvgBIO"]), abs_tol=1e-12)
    assert len(raw) == 429
    assert set(report["comparisons"]) == set(names) - {"C"}
    vals = {}
    for k, variants in names.items():
        vals[k] = [mean(raw[j, m] for m in variants) for j in range(1, 14)]
        for a, b in zip(vals[k], report["donors"][k], strict=True):
            assert isclose(a, b, abs_tol=1e-12)
        assert isclose(mean(vals[k]), report["means"][k], abs_tol=1e-12)
    ps = []
    for k, rec in report["comparisons"].items():
        diffs = [a - b for a, b in zip(vals["C"], vals[k], strict=True)]
        assert all(
            isclose(x, y, abs_tol=1e-12)
            for x, y in zip(diffs, rec["differences"], strict=True)
        )
        wins = sum(d > 0 for d in diffs)
        p = mean(sum(s) >= wins for s in product((0, 1), repeat=13))
        assert wins == rec["wins"] and p == rec["p"]
        assert isclose(mean(diffs), rec["mean"], abs_tol=1e-12)
        assert rec["passes"] == (p < 0.05 and mean(diffs) > 0)
        ps.append(p)
        print(k, round(mean(vals[k]), 6), round(mean(diffs), 6), wins, p)
    assert max(ps) == report["global_p"]
    assert report["primary"] == report["comparisons"]["B"]["passes"]
    assert report["all_pass"] == all(
        r["passes"] for r in report["comparisons"].values()
    )
    print("Verified", len(raw), "records. Primary mean", mean(vals["C"]))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
