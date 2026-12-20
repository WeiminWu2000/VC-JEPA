from common import Path, read, save, sha, np
import csv
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)
import igraph as ig
import leidenalg

METRICS = ["NMI", "ARI", "ASW_raw", "ASW_scaled", "AvgBIO"]


def graph(x):
    assert len(x) > 15 and np.isfinite(x).all()
    np.random.seed(42)
    distances = cdist(x, x, "euclidean")
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, kind="stable")[:, :15]
    links = np.zeros(distances.shape, bool)
    links[np.arange(len(x))[:, None], neighbors] = True
    edges = np.argwhere(np.triu(links | links.T, 1))
    partition = leidenalg.find_partition(
        ig.Graph(n=len(x), edges=edges.tolist(), directed=False),
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=1.0,
        seed=42,
        n_iterations=-1,
    )
    return neighbors, np.array(partition.membership)


def scores(x, y, clusters):
    if not 1 < len(set(y)) < len(y) or not all(y):
        raise ValueError("Invalid reference classes or undefined silhouette")
    nmi = float(normalized_mutual_info_score(y, clusters, average_method="arithmetic"))
    ari = float(adjusted_rand_score(y, clusters))
    raw = float(silhouette_score(x, y, metric="euclidean"))
    scaled = (raw + 1) / 2
    out = dict(zip(METRICS, [nmi, ari, raw, scaled, (nmi + ari + scaled) / 3]))
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Undefined score")
    return out


def aggregate(donors):
    assert len(donors) == 2
    return {k: float(np.mean([r[k] for r in donors])) for k in METRICS}


def summary(rows, seeds):
    av = {k: aggregate(v) for k, v in rows.items()}
    delta = {str(s): av[f"C{s}"]["AvgBIO"] - av[f"B{s}"]["AvgBIO"] for s in seeds}
    diff = [v for v in delta.values()]
    return dict(
        average=av,
        paired=delta,
        mean=float(np.mean(diff)),
        positive=sum(v > 0 for v in diff),
        mixed=min(diff) < 0 < max(diff),
        all_positive=min(diff) > 0,
        vs_A=float(np.mean([av[f"C{s}"]["AvgBIO"] for s in seeds]) - av["A"]["AvgBIO"]),
        by_donor={
            str(s): [
                c["AvgBIO"] - b["AvgBIO"]
                for b, c in zip(rows[f"B{s}"], rows[f"C{s}"], strict=True)
            ]
            for s in seeds
        },
    )


def main():
    from model import Online, torch, PAD
    from train import inputs, MICRO

    p = read("protocol.json")
    fixed = read("runs/fixed.json")
    assert set(fixed) == {a + str(s) for s in p["seeds"] for a in "BC"}
    for key, h in fixed.items():
        assert (
            h
            == sha(f"runs/{key}/last.pt")
            == read(f"runs/{key}/run.json")["checkpoint_hash"]
        )
    for f, h in p["files"].items():
        assert sha(f) == h, f
    out = Path("runs/eval")
    out.mkdir(exist_ok=True)
    if (out / "summary.json").exists():
        return
    g, y, ids, lens = inputs("test")
    meta = list(csv.DictReader(Path("data/test.csv").read_text().splitlines()))
    assert [v["cell"] for v in meta] == ids.tolist()
    label_map = {
        r["cell"]: r["celltype.l1"].strip()
        for r in csv.DictReader(Path("data/labels.csv").read_text().splitlines())
    }
    labels = np.array([label_map[i] for i in ids])
    keep = ~np.isin(
        np.char.lower(labels), ["", "na", "nan", "none", "unknown", "unassigned"]
    )
    donors = np.array([r["donor"] for r in meta])
    hashes = np.array([r["hash"][:12] for r in meta])
    assert len(set(hashes)) == len(ids)
    model = Online().cuda().eval()
    del model.decoder
    records = []
    rows = {}
    for key in ["A"] + list(fixed):
        if key == "A":
            run = dict(
                arm="A",
                seed="",
                training_seconds=0,
                peak_vram=0,
                trainable_parameters=0,
                checkpoint_hash=sha("raw/best_model.pt"),
            )
        else:
            run = read(f"runs/{key}/run.json")
            model.last.load_state_dict(
                torch.load(
                    f"runs/{key}/last.pt", map_location="cuda", weights_only=True
                )
            )
        rows[key] = []
        for j, d in enumerate(p["split"]["test"]):
            idx = np.flatnonzero((donors == d) & keep)
            path = out / f"{key}_{j}.npz"
            if not path.exists():
                with torch.inference_mode():
                    x = (
                        torch.cat(
                            [
                                model.clean(
                                    g[ix],
                                    y[ix],
                                    g[ix].eq(PAD) if lens.min() < 600 else None,
                                )
                                for ix in (
                                    idx[i : i + MICRO]
                                    for i in range(0, len(idx), MICRO)
                                )
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
                knn, c = graph(x)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    x=x,
                    neighbors=knn,
                    clusters=c,
                    ids=hashes[idx],
                    labels=labels[idx],
                    checkpoint=run["checkpoint_hash"],
                )
                tmp.replace(path)
            with np.load(path) as a:
                assert a["checkpoint"] == run["checkpoint_hash"] and np.array_equal(
                    a["ids"], hashes[idx]
                )
                score = scores(a["x"], labels[idx], a["clusters"])
            row = dict(
                donor="D" + str(j + 1),
                n_cells=len(idx),
                excluded=int(sum(donors == d) - len(idx)),
                **score,
            )
            print(key, row, flush=True)
            rows[key].append(row)
            for metric, value in score.items():
                records.append(
                    dict(
                        modality="Cell",
                        backbone="scGPT whole-human",
                        adaptation={"A": "Original", "B": "CPT", "C": "CPT + JEPA"}[
                            key[0]
                        ],
                        arm=run["arm"],
                        seed=run["seed"],
                        donor=row["donor"],
                        n_cells=len(idx),
                        metric=metric,
                        direction="higher",
                        value=value,
                        **{
                            k: run[k]
                            for k in (
                                "training_seconds",
                                "peak_vram",
                                "trainable_parameters",
                                "checkpoint_hash",
                            )
                        },
                    )
                )
    with open("report_metrics.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    result = summary(rows, p["seeds"])
    result["donors"] = rows
    result["time_ratio"] = sum(
        read(f"runs/C{s}/run.json")["training_seconds"] for s in p["seeds"]
    ) / sum(read(f"runs/B{s}/run.json")["training_seconds"] for s in p["seeds"])
    save(out / "summary.json", result)


if __name__ == "__main__":
    main()
