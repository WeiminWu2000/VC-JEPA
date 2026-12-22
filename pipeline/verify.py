from ari import pilot
from common import Path, read, save, sha, np
import csv
import json
import os
import re
from PIL import Image
from playwright.sync_api import sync_playwright
from scipy.spatial.distance import cdist


def check_data():
    html = Path("demo/index.html").read_text()
    data = json.loads(
        re.search('<script id="payload" type="application/json">(.*?)</script>', html)[
            1
        ]
    )
    s = read("runs/eval/summary.json")
    assert data["results"] == pilot(s) and Path("demo/effect.svg").read_text() in html
    p = read("protocol.json")
    assert p == read("protocol.yaml")
    for file, h in p["files"].items():
        assert sha(file) == h, file
    rows = list(csv.DictReader(Path("report_metrics.csv").read_text().splitlines()))
    assert len(rows) == 10 * (1 + 2 * len(p["seeds"]))
    for row in rows:
        key = row["arm"] + row["seed"]
        v = s["donors"][key][int(row["donor"][-1]) - 1]
        assert (
            float(row["value"]) == v[row["metric"]]
            and int(row["n_cells"]) == v["n_cells"]
        )
        assert row["checkpoint_hash"] == sha(
            "raw/best_model.pt" if key == "A" else f"runs/{key}/last.pt"
        )
    for k, donors in s["donors"].items():
        for j, r in enumerate(donors):
            with np.load(f"runs/eval/{k}_{j}.npz") as a:
                d = cdist(a["x"], a["x"])
                np.fill_diagonal(d, np.inf)
                knn = np.argsort(d, kind="stable")[:, :15]
                np.testing.assert_array_equal(knn, a["neighbors"])
                if k in ("A", "B42", "C42"):
                    display = data["maps"][j]
                    view = display["arms"][["A", "B42", "C42"].index(k)]
                    assert (
                        display["ids"] == a["ids"].tolist()
                        and display["labels"] == a["labels"].tolist()
                    )
                    assert (
                        view["neighbors"] == knn.tolist()
                        and view["clusters"] == a["clusters"].tolist()
                    )
                    np.testing.assert_allclose(
                        view["xy"],
                        np.load(f"runs/eval/map_{k}_{j}.npz")["xy"],
                        atol=5.1e-7,
                    )
            assert r["ASW_scaled"] == (1 + r["ASW_raw"]) / 2
            assert (
                abs(r["AvgBIO"] - (r["ASW_scaled"] + r["NMI"] + r["ARI"]) / 3) < 1e-15
            )
        for metric, v in s["average"][k].items():
            assert v == sum(d[metric] for d in donors) / 2
    for seed in p["seeds"]:
        b, c = [read(f"runs/{k}{seed}/history.json") for k in "BC"]
        assert len(b) == len(c) == 5
        for i, (x, y) in enumerate(zip(b, c)):
            assert x["mask"] == y["mask"] == p["mask_hash"][f"{seed}_{i}"]
            assert x["steps"] == y["steps"] == (i + 1) * (5 * p["training_cap"] // 64)
            assert x["rng"] == y["rng"]
        assert abs(np.mean(s["by_donor"][str(seed)]) - s["paired"][str(seed)]) < 1e-12
    assert abs(s["mean"] - np.mean(list(s["paired"].values()))) < 1e-12
    return data


def browser_test(browser, data, mobile):
    size = {"width": 390, "height": 844} if mobile else {"width": 1600, "height": 900}
    ctx = browser.new_context(
        viewport=size, has_touch=mobile, is_mobile=mobile, offline=True
    )
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda req: errors.append(req.url) if not req.url.startswith("file:") else None,
    )
    page.goto(Path("demo/index.html").resolve().as_uri())
    page.wait_for_selector("#plot2", timeout=10000)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    if not mobile:
        assert page.evaluate(
            'document.querySelector("footer").getBoundingClientRect().bottom<=900'
        )
        page.screenshot(path="demo/figure.png")
        assert Image.open("demo/figure.png").size == (1600, 900)
    assert (
        page.locator("#mean").inner_text().replace("−", "-")
        == f"{data['results']['mean']:+.5f}"
    )
    for key, values in data["results"]["average"].items():
        cells = page.locator(f'tr[data-key="{key}"] td').all_inner_texts()
        assert cells[1:] == [
            f"{v:.5f}" for v in [*data["results"]["donors"][key], values]
        ]

    def act(loc, **kw):
        (loc.tap if mobile else loc.click)(**kw)

    for j, d in enumerate(data["maps"]):
        if j:
            page.select_option("#donor", str(j))
        for i, key in enumerate(("A", "B42", "C42")):
            assert (
                page.inner_text(f"#score{i}")
                == f"ARI {data['results']['donors'][key][j]:.5f}"
            )
        assert page.inner_text("#cell") == "Cell " + d["ids"][0]
        assert page.inner_text("#reveal") == "Reveal cell types"
        act(page.locator("#reveal"))
        assert page.locator("#legend span").count() == len(data["types"])
        for a in range(3):
            xy = page.evaluate(f"current.arms[{a}].screen")
            pts = np.array(xy)
            dist = cdist(pts, pts)
            np.fill_diagonal(dist, np.inf)
            i = int(dist.min(1)[1:].argmax()) + 1
            x, y = xy[i]
            act(page.locator(f"#plot{a}"), position=dict(x=x, y=y))
            assert page.inner_text("#cell") == "Cell " + d["ids"][i]
            for k, view in enumerate(d["arms"]):
                n = sum(d["labels"][h] == d["labels"][i] for h in view["neighbors"][i])
                assert page.inner_text(f"#match{k}") == f"{n} / 15 same type"
                assert page.inner_text(f"#detail{k}") == d["labels"][i]
        act(page.locator("#reveal"))
        assert "Local cluster" in page.inner_text("#detail1")
    assert not errors, errors
    ctx.close()
    return size


def main():
    data = check_data()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path=os.environ.get("CHROME"),
        )
        sizes = [browser_test(browser, data, mobile) for mobile in (False, True)]
        browser.close()
    save(
        "logs/verification.json",
        dict(
            offline=sizes,
            donors=2,
            verified="Both color modes, each panel, donor selection, shared-label counts, table, neighbors, effects, masks, RNG and hashes",
        ),
    )
    print("Offline verification passed", sizes)


if __name__ == "__main__":
    main()
