from common import Path, read, sha, save, np
from cohort import D, column, h5py
from evaluate import graph, scores, METRICS
from decision import analyze
import csv

root = Path("followup")


def matrices(scope):
    if scope == "fit":
        x = {"A": np.load(D / "fresh_cls_clean.npz")["x"]}
        for view in ("shared", "native"):
            x[f"PCA_{view}"] = np.load(D / f"PCA_{view}.npz")["x"]
            x[f"scFoundation_{view}"] = np.vstack(
                [np.load(D / f"scFoundation_{view}_D{i}.npz")["x"] for i in range(1, 6)]
            )
        for seed in (17, 42, 73):
            x[f"original_B{seed}"] = np.load(root / "original" / f"B{seed}.npy")
    else:
        x = {}
    for arm in "BC":
        for seed in (17, 42, 73):
            x[f"{arm}{seed}"] = np.load(root / "runs" / scope / f"{arm}{seed}.npy")
    return x


def lock():
    files = [f for f in root.glob("*.py")] + [
        root / "analysis_plan.md",
        root / "run.sh",
        root / "original/protocol.json",
        root / "method.md",
        root / "cohort.json",
        root / "fit.json",
        Path("evaluate.py"),
        Path("protocol.json"),
    ]
    for scope in ("fit", "train"):
        folder = root / "runs" / scope
        fixed = read(folder / "fixed.json")
        assert len(fixed) == 6
        for name, h in fixed.items():
            assert sha(folder / name) == h
        files.extend(folder.iterdir())
    for seed in (17, 42, 73):
        base = root / f"original/runs/B{seed}"
        assert sha(base / "last.pt") == read(base / "run.json")["checkpoint_hash"]
        files.extend(
            [base / "last.pt", base / "run.json", base / "history.json",
             root / f"original/B{seed}.npy"]
        )
    files.extend(
        [
            D / "fresh_cls_clean.npz",
            D / "fresh.npz",
            D / "fit.npz",
            Path("comparison/results.json"),
            Path("runs/eval/summary.json"),
        ]
    )
    for scope in ("fit", "train"):
        files.append(D / f"{scope}_teacher.npz")
    for view in ("native", "shared"):
        files.append(D / f"PCA_{view}.npz")
        files.extend([D / f"scFoundation_{view}_D{i}.npz" for i in range(1, 6)])
    files.extend(D.glob("*_cls_*.npz"))
    files.extend(D.glob("*_rna_*.npz"))
    state = {str(f): sha(f) for f in sorted(files)}
    if (root / "fixed.json").exists():
        assert read(root / "fixed.json") == state
    else:
        save(root / "fixed.json", state)


def evaluate(scope):
    formal = scope == "fit"
    output = root / "results" / scope
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        return
    ids = np.load(D / "fresh.npz" if formal else "data/test.npz")["ids"]
    if formal:
        with h5py.File("raw/rna.h5ad") as f:
            o = f["obs"]
            lookup = {cid: i for i, cid in enumerate(column(o, "_index"))}
            ix = [lookup[cid] for cid in ids]
            ds = column(o, "donor")[ix]
            assert np.array_equal(
                ds, np.repeat(read(root / "cohort.json")["fresh"], 2000)
            )
            labels = column(o, "celltype.l1")[ix].astype(str)
    else:
        table = {
            r["cell"]: r["celltype.l1"]
            for r in csv.DictReader(Path("data/labels.csv").read_text().splitlines())
        }
        labels = np.array([table[i] for i in ids])
    valid = ~np.isin(
        np.char.lower(np.char.strip(labels)),
        ["", "na", "nan", "unknown", "unassigned", "none"],
    )
    count = len(ids) // 2000
    rows = {}
    if not formal:
        pilot = read("runs/eval/summary.json")["donors"]
        rows["A"] = pilot["A"]
        for s in (17, 42, 73):
            rows[f"original_B{s}"] = pilot[f"B{s}"]
        for k, v in read("comparison/results.json")["donors"].items():
            if "_" in k:
                rows[k] = v
    for name, x in matrices(scope).items():
        assert len(x) == len(ids)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1.0e-5)
        rows[name] = []
        for i in range(count):
            idx = i * 2000 + np.flatnonzero(valid[i * 2000 : (i + 1) * 2000])
            path = output / f"{name}_{i}.json"
            if path.exists():
                record = read(path)
            else:
                knn, c = graph(x[idx])
                record = dict(
                    n_cells=len(idx),
                    clusters=int(len(set(c))),
                    **scores(x[idx], labels[idx], c),
                )
                np.savez(
                    output / f"{name}_{i}.npz", clusters=c, neighbors=knn, index=idx
                )
                save(path, record)
            rows[name].append(record)
            print(scope, name, i, record["AvgBIO"], flush=True)
    result = analyze(rows, formal)
    save(output / "per_run.json", rows)
    with open(output / "scores.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "donor", "n_cells", *METRICS])
        for k, v in rows.items():
            for j, r in enumerate(v):
                writer.writerow(
                    [
                        k,
                        j + 1,
                        int(valid[j * 2000 : j * 2000 + 2000].sum()),
                        *[r[m] for m in METRICS],
                    ]
                )
    save(output / "summary.json", result)
    print(result["comparisons"])


if __name__ == "__main__":
    lock()
    for scope in ["fit", "train"]:
        evaluate(scope)
