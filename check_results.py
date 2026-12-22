"""Verify the published aggregates without external packages or cell-level data."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
from pipeline.ari import pilot, table

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METRICS = ("NMI", "ARI", "ASW_raw", "ASW_scaled", "AvgBIO")


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{actual} differs from {expected}")


def check_score(row):
    close(row["ASW_scaled"], (1 + row["ASW_raw"]) / 2)
    close(row["AvgBIO"], mean(row[k] for k in ("NMI", "ARI", "ASW_scaled")))


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable consistency checks.")
    protocol = read("protocol.json")
    assert protocol == read("protocol.yaml")
    for path, h in protocol["files"].items():
        if "/" not in path:
            assert digest(ROOT / "pipeline" / path) == h, path
    assert digest(RESULTS / "load.json") == protocol["files"]["logs/load.json"]
    summary = read("summary.json")
    fixed = read("fixed.json")
    seeds = protocol["seeds"]
    assert set(fixed) == {arm + str(s) for arm in "BC" for s in seeds}
    times = {"B": [], "C": []}
    for seed in seeds:
        b, c = [read(f"training/{a}{seed}/history.json") for a in "BC"]
        assert len(b) == len(c) == 5
        for i, (x, y) in enumerate(zip(b, c, strict=True)):
            assert x["mask"] == y["mask"] == protocol["mask_hash"][f"{seed}_{i}"]
            assert x["rng"] == y["rng"] and x["steps"] == y["steps"] == (i + 1) * 156
        for arm in "BC":
            key = arm + str(seed)
            run = read(f"training/{key}/run.json")
            assert run["checkpoint_hash"] == fixed[key]
            assert run["protocol"] == digest(RESULTS / "protocol.json")
            assert run["initial"] == protocol["profile"][arm]["initial"]
            times[arm].append(run["training_seconds"])
    close(sum(times["C"]) / sum(times["B"]), summary["time_ratio"])
    scores = {}
    with (RESULTS / "report_metrics.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = r["arm"] + r["seed"]
            assert r["checkpoint_hash"] == (
                protocol["files"]["raw/best_model.pt"] if key == "A" else fixed[key]
            )
            assert int(r["n_cells"]) == 2000
            cell = scores.setdefault((key, r["donor"]), {})
            assert r["metric"] not in cell
            cell[r["metric"]] = float(r["value"])
    assert len(scores) == 14
    for key in ["A", *fixed]:
        pair = [scores[key, d] for d in ("D1", "D2")]
        for j, row in enumerate(pair):
            assert set(row) == set(METRICS)
            check_score(row)
            for k in METRICS:
                close(row[k], summary["donors"][key][j][k])
                close(mean(r[k] for r in pair), summary["average"][key][k])
    gains = []
    for seed in seeds:
        delta = [
            scores[f"C{seed}", d]["AvgBIO"] - scores[f"B{seed}", d]["AvgBIO"]
            for d in ("D1", "D2")
        ]
        for j, x in enumerate(delta):
            close(x, summary["by_donor"][str(seed)][j])
        close(mean(delta), summary["paired"][str(seed)])
        gains.append(mean(delta))
    close(mean(gains), summary["mean"])
    assert sum(x > 0 for x in gains) == summary["positive"]
    external = read("comparison/results.json")
    provenance = read("comparison/provenance.json")
    assert provenance["original"] == digest(RESULTS / "protocol.json")
    assert provenance["plan"] == digest(ROOT / "pipeline/comparison/plan.md")
    assert provenance["test"] == protocol["files"]["data/test.npz"]
    with (RESULTS / "comparison/scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r["method"], r["donor"]) for r in rows}) == 21
    for r in rows:
        key, d = r["method"], r["donor"]
        values = {k: float(r[k]) for k in METRICS}
        check_score(values)
        for k, val in values.items():
            pair = [row[k] for row in external["donors"][key]]
            close(mean(pair), external["means"][key][k])
            close(val, mean(pair) if d == "equal_mean" else pair[int(d[1]) - 1])
            if key in ("A", "B", "C") and d != "equal_mean":
                runs = ["A"] if key == "A" else [f"{key}{s}" for s in seeds]
                close(val, mean(scores[run, d][k] for run in runs))
        ref = next(v for v in rows if v["method"] == "C" and v["donor"] == d)
        close(float(r["C_minus_method"]), float(ref["AvgBIO"]) - values["AvgBIO"])
    close(
        external["means"]["C"]["AvgBIO"] - external["means"]["A"]["AvgBIO"],
        summary["vs_A"],
    )
    html = (ROOT / "demo/index.html").read_text(encoding="utf-8")
    data = json.loads(
        re.search(r'<script id="payload" type="application/json">(.*?)</script>', html)[
            1
        ]
    )
    display = pilot(summary)
    assert data["results"] == display
    assert all(k not in html for k in ("AvgBIO", "ASW_", "NMI"))
    for name in ("README.md", "blog.md"):
        assert table() in (ROOT / name).read_text(), name
    for key, ds in display["donors"].items():
        for j, value in enumerate(ds):
            close(value, scores[key, f"D{j + 1}"]["ARI"])
    for seed in seeds:
        close(
            display["paired"][str(seed)],
            summary["average"][f"C{seed}"]["ARI"]
            - summary["average"][f"B{seed}"]["ARI"],
        )
    assert len(data["maps"]) == 2
    for m in data["maps"]:
        assert len(m["ids"]) == len(set(m["ids"])) == 2000
        assert all(re.fullmatch(r"[0-9a-f]{12}", i) for i in m["ids"])
        assert len(m["arms"]) == 3
        for arm in m["arms"]:
            assert (
                len(arm["neighbors"]) == len(arm["xy"]) == len(arm["clusters"]) == 2000
            )
            for i, idx in enumerate(arm["neighbors"]):
                assert (
                    len(idx) == len(set(idx)) == 15
                    and i not in idx
                    and min(idx) >= 0
                    and max(idx) < 2000
                )
    print(table())


if __name__ == "__main__":
    main()
