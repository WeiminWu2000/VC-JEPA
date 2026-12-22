from ari import pilot
from common import np, read, Path, sha
from scipy.linalg import orthogonal_procrustes
import json


def layouts():
    maps = []
    for j in range(2):
        views = []
        base = None
        for k in ["A", "B42", "C42"]:
            src = Path(f"runs/eval/{k}_{j}.npz")
            dest = src.with_name("map_" + src.name)
            with np.load(src) as a:
                if not views:
                    ids = a["ids"].tolist()
                    labels = a["labels"].tolist()
                    assert ids == sorted(ids)
                else:
                    assert ids == a["ids"].tolist() and labels == a["labels"].tolist()
                if dest.exists():
                    with np.load(dest) as cached:
                        assert cached["source"] == sha(src)
                        xy = cached["xy"]
                else:
                    import umap

                    xy = (
                        umap.UMAP(
                            n_neighbors=15,
                            min_dist=0.1,
                            n_components=2,
                            metric="euclidean",
                            random_state=42,
                            n_jobs=1,
                        )
                        .fit_transform(a["x"])
                        .astype(float)
                    )
                    xy -= xy.mean(0)
                    xy /= max(np.sqrt((xy**2).sum(1).mean()), 1.0e-12)
                    if views:
                        xy = xy @ orthogonal_procrustes(xy, base)[0]
                    np.savez(dest, xy=xy, source=sha(src))
                if not views:
                    base = xy
                views.append(
                    dict(
                        xy=xy.round(6).tolist(),
                        neighbors=a["neighbors"].tolist(),
                        clusters=a["clusters"].tolist(),
                    )
                )
        maps.append(dict(ids=ids, labels=labels, arms=views))
    return maps


def effect(s):
    ds = s["by_donor"]
    lim = max(0.00001, max(abs(d) for row in ds.values() for d in row) * 1.14)

    def x(d):
        return 312 + 220 * d / lim

    buf = [
        '<svg xmlns="http://www.w3.org/2000/svg" class="chart" viewBox="0 0 650 160" role="img" aria-label="Paired ARI change by donor and seed" font-family="DejaVu Sans,sans-serif" font-size="14" fill="#2d4648">'
    ]

    def line(a, b, y, color, width=1):
        buf.append(
            f'<line x1="{a}" x2="{b}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="{width}"/>'
        )

    def txt(a, b, t, align="start"):
        buf.append(f'<text x="{a}" y="{b}" text-anchor="{align}">{t}</text>')

    def dot(a, b, j):
        if j == 0:
            buf.append(f'<circle cx="{a}" cy="{b}" r="5" fill="#2974b3"/>')
        elif j == 1:
            buf.append(
                f'<rect x="{a - 5}" y="{b - 5}" width="10" height="10" fill="#cb7133"/>'
            )
        else:
            buf.append(
                f'<path d="M{a} {b - 7}l7 7 -7 7 -7 -7Z" fill="#123d38" stroke="white" stroke-width="1.2"/>'
            )

    for j, t in enumerate(["Donor 1", "Donor 2", "Donor mean"]):
        dot(105 + j * 150, 12, j)
        txt(117 + j * 150, 17, t)
    buf.append(
        '<line x1="312" x2="312" y1="28" y2="132" stroke="#243f42" stroke-width="1.6" stroke-dasharray="4 3"/>'
    )
    for i, (seed, row) in enumerate(ds.items()):
        y = 45 + i * 34
        txt(2, y + 5, "Seed " + seed)
        line(92, 532, y, "#dee5e2")
        line(x(row[0]), x(row[1]), y, "#98aaa7", 2)
        for j, v in enumerate(row):
            dot(x(v), y + (-4 if j == 0 else 4), j)
        d = s["paired"][seed]
        dot(x(d), y, 2)
        txt(644, y + 5, f"{d:+.5f}", "end")
    for d in [-lim, 0, lim]:
        txt(x(d), 153, f"{d:+.4f}" if d else "0", "middle")
    return "".join(buf) + "</svg>"


def main():
    s = pilot(read("runs/eval/summary.json"))
    maps = layouts()
    payload = dict(
        results=s, maps=maps, types=sorted(set(t for m in maps for t in m["labels"]))
    )
    svg = effect(s)
    Path("demo/effect.svg").write_text(svg)
    Path("demo/index.html").write_text(
        Path("page.html")
        .read_text()
        .replace("@@SVG@@", svg)
        .replace(
            "@@JSON@@",
            json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
                "<", r"\u003c"
            ),
        )
    )
    Path("demo/caption.txt").write_text(
        f"Can cells find their own kind? Donor 1, seed 42 for CPT and CPT + JEPA. Colors denote local Leiden clusters. Rings mark one matched cell and its 15 nearest neighbors per model. Independent UMAPs were aligned by cell ID for display only. Cross-map distances and movements have no biological interpretation. Mean paired ARI change across both donors and all seeds was {s['mean']:+.5f}.\n"
    )


if __name__ == "__main__":
    main()
