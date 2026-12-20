import unittest, csv, inspect
from common import np, read, masks, split
from model import Online, torch, expression, PAD, CLS
from prepare import tokenize
from scipy.sparse import load_npz
from evaluate import graph, scores, aggregate, METRICS
import train


class Tests(unittest.TestCase):
    def test_split(self):
        a = read("data/audit.json")
        self.assertEqual(split(a["donors"]), a["split"])
        seen = set()
        for role, ds in a["split"].items():
            with open("data/" + role + ".csv") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(set(ds), {r["donor"] for r in rows})
            for d in ds:
                keys = [r["hash"] for r in rows if r["donor"] == d]
                self.assertEqual(keys, sorted(keys))
            with np.load("data/" + role + ".npz") as f:
                ids = f["ids"].tolist()
                self.assertEqual(ids, [r["cell"] for r in rows])
                self.assertTrue(seen.isdisjoint(ids))
                seen.update(ids)
                self.assertEqual(set(f.files), {"ids", "genes", "values", "length"})
                self.assertTrue((f["length"] >= 100).all())
        self.assertEqual(len(seen), 16000)

    def test_mask_and_sampling(self):
        x = load_npz("data/train_counts.npz")
        with np.load("data/train.npz") as f:
            ids = f["ids"][:64]
            n = f["length"][:64]
            g = f["genes"][:64]
            y = f["values"][:64]
            for i in [0, 1, 63]:
                gi, yi = tokenize(x.getrow(i), ids[i])
                np.testing.assert_array_equal(gi, g[i, 1 : 1 + n[i]])
                np.testing.assert_array_equal(yi, y[i, 1 : 1 + n[i]])
            a = masks(ids, n, 17, 0)
            np.testing.assert_array_equal(a, masks(ids[::-1], n[::-1], 17, 0)[::-1])
            self.assertFalse(np.array_equal(a, masks(ids, n, 17, 1)))
            self.assertFalse(a[(g == CLS) | (g == PAD)].any())
            np.testing.assert_array_equal(a.sum(1), n * 2 // 5)
            self.assertFalse(masks(["tiny"], [100], 73, 1)[0, 101:].any())

    def test_loss(self):
        y = torch.tensor([[-2, 50, 50, -2], [-2, 50, 50, -2]])
        pred = torch.tensor([[999, 0, 0, 999], [999, 25, 999, 999]])
        m = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0]], dtype=torch.bool)
        self.assertAlmostEqual(expression(pred, y, m).item(), 0.625)

    def test_no_labels(self):
        for k in ["labels.csv", "celltype", "test.npz", "h5py", "read_csv"]:
            self.assertNotIn(k, inspect.getsource(train))

    def test_inference(self):
        model = Online().eval()
        with np.load("data/train.npz") as f:
            g = torch.tensor(f["genes"][:2, :64]).long()
            y = torch.tensor(f["values"][:2, :64]).float()
        with torch.inference_mode():
            h = model.clean(g, y, None)
            del model.decoder
            torch.testing.assert_close(h, model.clean(g, y, None))
            y[:, 1:20] = -1
            self.assertFalse(torch.equal(h, model.clean(g, y, None)))

    def test_scores(self):
        x = np.array([[0.0], [0.0], [1.0], [1.0]])
        r = scores(x, ["a", "a", "b", "b"], [1, 1, 0, 0])
        self.assertEqual(r, dict.fromkeys(METRICS, 1.0))
        wrong = scores(x, ["a", "a", "b", "b"], [0, 1, 0, 1])
        self.assertAlmostEqual(wrong["AvgBIO"], 1 / 6)
        self.assertAlmostEqual(
            aggregate([dict(r, n_cells=1), dict(wrong, n_cells=100)])["AvgBIO"], 7 / 12
        )
        with self.assertRaises(ValueError):
            scores(x, ["a"] * 4, [0] * 4)
        x = np.arange(20)[:, None].astype(float)
        n, c = graph(x)
        self.assertFalse((n == np.arange(20)[:, None]).any())
        self.assertEqual(n.shape, (20, 15))
        np.testing.assert_array_equal(c, graph(x)[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
