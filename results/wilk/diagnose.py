"""Recompute VC-JEPA minus each foundation model. Optional replay ignores cached scores."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SEEDS = ("C17", "C42", "C73")
BASES = ("scFoundation_native", "A")
DONORS = range(1, 14)
METRICS = ("NMI", "ARI", "ASW_scaled", "AvgBIO")


def read_rows():
    with (HERE / "scores.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["method"] in SEEDS + BASES]
    indexed = {(int(r["donor"]), r["method"]): r for r in rows}
    assert len(indexed) == len(rows) == 65
    for j in DONORS:
        assert len({indexed[j, k]["cells"] for k in SEEDS + BASES}) == 1
    return indexed


def compare(rows):
    report = json.loads((HERE / "summary.json").read_text())
    results = {}
    for base in BASES:

        def delta(j, metric, models=SEEDS):
            return mean(float(rows[j, s][metric]) for s in models) - float(
                rows[j, base][metric]
            )

        diffs = [delta(j, "AvgBIO") for j in DONORS]
        ref = report["comparisons"][base]
        assert all(
            isclose(a, b, abs_tol=1e-12)
            for a, b in zip(diffs, ref["differences"], strict=True)
        )
        assert isclose(mean(diffs), ref["mean"], abs_tol=1e-12)
        seed_gaps = [mean(delta(j, "AvgBIO", [s]) for j in DONORS) for s in SEEDS]
        components = {m: mean(delta(j, m) for j in DONORS) for m in METRICS[:-1]}
        assert isclose(mean(components.values()), mean(diffs), abs_tol=1e-12)
        results[base] = dict(
            mean_delta=mean(diffs),
            seed_deltas=seed_gaps,
            component_deltas=components,
            wins=sum(v > 0 for v in diffs),
            losses=[j for j in DONORS if diffs[j - 1] < 0],
            min_leave_one_out=min((sum(diffs) - v) / 12 for v in diffs),
            min_seed_leave_one_out=min(
                mean(delta(j, "AvgBIO", [s]) for j in DONORS if j != skip)
                for skip in DONORS
                for s in SEEDS
            ),
        )
    return results


def score_donor(j):
    from evaluate import graph, scores

    idx = groups == j - 1
    output = {}
    for key, x in matrices.items():
        z = x[idx] if key != BASES[0] else x[j - 1]
        _, clusters = graph(z)
        output[key] = dict(
            cells=len(z),
            clusters=len(set(clusters)),
            **scores(z, labels[idx], clusters),
        )
    return j, output


def replay(root, rows):
    import multiprocessing as mp
    import numpy as np
    import h5py
    from scipy.sparse import load_npz
    import torch

    sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
    from common import sha
    from prepare import column

    global matrices, groups, labels
    torch.set_num_threads(1)
    lock = json.loads((HERE / "lock.json").read_text())

    def verified(k):
        p = root / k
        if sha(p) != lock[k]:
            raise ValueError(f"Mismatch with the original run for {k}")
        return p

    for k in ("evaluate.py", "common.py", "prepare.py"):
        assert sha(HERE.parents[1] / "pipeline" / k) == lock[k]

    def cached(name):
        return verified("wilk/cache/" + name)

    with np.load(cached("tokens.npz")) as t, np.load(cached("cls.npz")) as f:
        ids, groups, ix = t["ids"], t["donor"], t["ix"]
        assert np.array_equal(f["ids"], ids)
        cls = f["A"]
    with h5py.File(cached("data.h5ad")) as f:
        obs = f["obs"]
        assert np.array_equal(column(obs, "index")[ix].astype(str), ids)
        assert np.array_equal(
            np.unique(column(obs, "donor_id"), return_inverse=True)[1][ix], groups
        )
        labels = column(obs, "cell_type_coarse")[ix].astype(str)
    assert len(set(ids)) == len(ids) == 25020 and np.all(np.diff(groups) >= 0)
    lengths = np.diff(load_npz(cached("native.npz")).indptr)
    chunks = []
    for j in DONORS:
        with np.load(cached(f"scFoundation_native_{j - 1}.npz")) as a:
            assert np.array_equal(lengths[groups == j - 1], a["lengths"])
            chunks.append(a["x"])
    matrices = {"A": cls, BASES[0]: chunks}
    pcs = torch.tensor(np.load(cached("PCA_native.npy")), dtype=torch.float)
    with torch.inference_mode(), np.load(cached("anchored.npz")) as stored:
        for key in SEEDS:
            model = torch.jit.load(
                str(verified(f"followup/development/anchored/encoders/{key}.pt")),
                map_location="cpu",
            ).eval()
            z = model(torch.tensor(cls), pcs).numpy()
            np.testing.assert_allclose(z, stored[key], rtol=0, atol=2e-6)
            matrices[key] = z
    for a in [cls, *chunks, *(matrices[s] for s in SEEDS)]:
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    with mp.get_context("fork").Pool(6) as pool:
        for j, output in pool.imap_unordered(score_donor, DONORS):
            for k, measurements in output.items():
                for m, v in measurements.items():
                    assert isclose(v, float(rows[j, k][m]), rel_tol=0, abs_tol=1e-6), (
                        j,
                        k,
                        m,
                        v,
                        rows[j, k][m],
                    )
            print("Replayed donor", j, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--replay",
        type=Path,
        help="Path to original pipeline with frozen caches and exported adapters",
    )
    args = cli.parse_args()
    rows = read_rows()
    if args.replay:
        replay(args.replay, rows)
    compare(rows)  # Retain the checks against the archived protocol.
    sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
    from ari import table

    print(table())
