from common import Path, np, sha, save, read
from evaluate import graph, scores, aggregate, METRICS
import csv

root = Path("comparison")
cache = root / "cache"
protocol = read("protocol.json")
p = read(root / "provenance.json")
assert p["plan"] == sha(root / "plan.md") and p["original"] == sha("protocol.json")
assert p["test"] == sha("data/test.npz")
for name, h in p["outputs"].items():
    assert sha(cache / name) == h
for f in ["data/test.csv", "data/labels.csv"]:
    assert sha(f) == protocol["files"][f]
meta = list(csv.DictReader(Path("data/test.csv").read_text().splitlines()))
labels = {
    r["cell"]: r["celltype.l1"]
    for r in csv.DictReader(Path("data/labels.csv").read_text().splitlines())
}
assert [r["cell"] for r in meta] == np.load("data/test.npz")["ids"].tolist()
ref = read("runs/eval/summary.json")
out = {}
for method in [
    "PCA_native",
    "PCA_shared",
    "scFoundation_native",
    "scFoundation_shared",
]:
    out[method] = []
    with np.load(cache / (method + ".npz")) as f:
        x = f["x"]
        assert len(x) == 4000
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        for j, d in enumerate(protocol["split"]["test"]):
            idx = [i for i, r in enumerate(meta) if r["donor"] == d]
            y = np.array([labels[meta[i]["cell"]] for i in idx])
            ids = np.array([meta[i]["hash"][:12] for i in idx])
            with np.load(f"runs/eval/A_{j}.npz") as orig:
                np.testing.assert_array_equal(ids, orig["ids"])
                np.testing.assert_array_equal(y, orig["labels"])
            assert len(y) == 2000 and all(y)
            knn, cl = graph(x[idx])
            row = scores(x[idx], y, cl)
            print(method, j, row)
            np.savez(
                cache / f"graph-{method}-{j}.npz", ids=ids, neighbors=knn, clusters=cl
            )
            out[method].append(row)
for arm in ["A", "B", "C"]:
    keys = ["A"] if arm == "A" else [arm + str(seed) for seed in protocol["seeds"]]
    out[arm] = [
        {k: float(np.mean([ref["donors"][key][j][k] for key in keys])) for k in METRICS}
        for j in range(2)
    ]
av = {k: aggregate(v) for k, v in out.items()}
delta = {
    k: [out["C"][i]["AvgBIO"] - r["AvgBIO"] for i, r in enumerate(rows)]
    + [av["C"]["AvgBIO"] - av[k]["AvgBIO"]]
    for k, rows in out.items()
    if k != "C"
}
assert (
    abs(delta["B"][2] - ref["mean"]) < 1e-12
    and abs(delta["A"][2] - ref["vs_A"]) < 1e-12
)
save(root / "results.json", dict(means=av, donors=out, delta_C_minus_reference=delta))
with open(root / "scores.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["method", "donor", *METRICS, "C_minus_method"])
    for k, rows in out.items():
        for j, row in enumerate(rows + [av[k]]):
            w.writerow(
                [
                    k,
                    ["D1", "D2", "equal_mean"][j],
                    *[row[m] for m in METRICS],
                    delta.get(k, [0] * 3)[j],
                ]
            )
print(delta)
