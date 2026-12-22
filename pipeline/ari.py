"""ARI-only presentation of the frozen evaluations. No training dependencies."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 42, 73)


def pilot(summary):
    donors = {k: [row["ARI"] for row in rows] for k, rows in summary["donors"].items()}
    average = {k: mean(v) for k, v in donors.items()}
    by_donor = {
        str(s): [c - b for c, b in zip(donors[f"C{s}"], donors[f"B{s}"], strict=True)]
        for s in SEEDS
    }
    paired = {s: mean(v) for s, v in by_donor.items()}
    return dict(
        donors=donors,
        average=average,
        by_donor=by_donor,
        paired=paired,
        mean=mean(paired.values()),
        positive=sum(v > 0 for v in paired.values()),
    )


def table():
    """Wilk only. Give each donor the same weight after averaging training seeds."""
    models = {
        "**VC-JEPA**": {f"C{s}" for s in SEEDS},
        "scFoundation": {"scFoundation_native"},
        "scGPT": {"A"},
    }
    scores = {}
    with (ROOT / "results/wilk/scores.csv").open() as f:
        for row in csv.DictReader(f):
            key = (int(row["donor"]), row["method"])
            if key in scores:
                raise ValueError(f"Duplicate score for {key}")
            scores[key] = float(row["ARI"])
    donors = sorted({d for d, _ in scores})
    if donors != list(range(1, 14)):
        raise ValueError("Expected all 13 Wilk donors")
    lines = ["| Model | ARI ↑ |", "|---|---:|"]
    for model, runs in models.items():
        value = mean(mean(scores[d, run] for run in runs) for d in donors)
        lines.append(f"| {model} | {value:.5f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
