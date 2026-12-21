"""Run before any annotation join. Uses fitted artifacts and real, unlabeled cells."""

import unittest, hashlib
from common import np, sha, read, Path, masks
from decision import contrast
from cohort import D
from teacher import features
import adapt, torch
from rna import get_tokens


class FollowupChecks(unittest.TestCase):
    def test_design(self):
        fit = np.load(D / "fit.npz")["ids"]
        fresh = np.load(D / "fresh.npz")["ids"]
        self.assertEqual(len(set(fit)), 11000)
        self.assertEqual(len(set(fresh)), 10000)
        self.assertTrue(set(fit).isdisjoint(fresh))
        for role in ["train", "validation", "test"]:
            self.assertTrue(set(np.load(f"data/{role}.npz")["ids"]).isdisjoint(fresh))
        for name in (
            "adapt",
            "teacher",
            "features",
            "rna",
            "cohort",
            "fitdata",
            "external",
            "original",
        ):
            code = Path("followup/" + name + ".py").read_text()
            for field in ("celltype.l1", "labels.csv"):
                self.assertNotIn(field, code)
        for m in ("cohort", "fit"):
            for f, h in read(f"followup/{m}.json")["sha"].items():
                self.assertEqual(sha(D / f), h)

    def test_inference_unit(self):
        self.assertEqual(contrast([1, 1, 1, 1, 1])["p_sign"], 1 / 32)
        self.assertEqual(contrast([1, 1, -0.001, 1, 1])["p_sign"], 6 / 32)
        self.assertFalse(contrast([0, 1, 1, 1, 1])["passes"])
        self.assertEqual(contrast([1, 2, 3, 4, 5])["p_flip"], 1 / 32)

    def test_actual_views_and_optimization(self):
        for role in ["fit", "train"]:
            g, y, ids, n = get_tokens(role)
            target = np.load(D / f"{role}_teacher.npz")
            a = target["target"]
            self.assertEqual(a.shape, (10000, 32))
            np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
            self.assertGreater(a.var(0).sum(), 0.05)
            clean, centers, _ = features(role, "clean")
            order = hashlib.sha256(ids.tobytes()).hexdigest()
            for s in (17, 42, 73):
                b, c = [read(adapt.OUT / role / f"{arm}{s}.json") for arm in "BC"]
                self.assertEqual(b["initial"], c["initial"])
                for i in range(5):
                    key = f"{s}_{i}"
                    x, _, packed = features(role, key, centers)
                    self.assertFalse(np.array_equal(x, clean))
                    with np.load(D / f"{role}_cls_{key}.npz") as f:
                        self.assertEqual(f["order"].item(), order)
                    m = masks(ids, n, s, i)
                    np.testing.assert_array_equal(np.packbits(m, axis=1), packed)
                    self.assertTrue((y[m] > 0).all())
                    left, right = b["history"][i], c["history"][i]
                    self.assertEqual(left["rng"], right["rng"])
                    self.assertEqual(left["steps"], right["steps"])
                    self.assertEqual(left["mask_hash"], right["mask_hash"])
                    self.assertEqual(
                        left["mask_hash"], hashlib.sha256(m.tobytes()).hexdigest()
                    )
                    self.assertGreater(right["aux_grad"], 0)
                    self.assertIsNone(left["J"])
                    self.assertGreater(right["rank"], 1)
                self.assertEqual(b["history"][-1]["steps"], 780)

    def test_gradients(self):
        torch.manual_seed(17)
        model = adapt.Adapter().eval()
        x, _, packed = features("fit", "17_0", features("fit", "clean")[1])
        h = model(torch.from_numpy(x[:16]))
        z = torch.tensor(
            np.load(D / "fit_teacher.npz")["target"][:16], requires_grad=True
        )
        q = torch.randn(32, 32, requires_grad=True)
        loss = adapt.latent(h, q, z)
        loss.backward()
        self.assertIsNone(z.grad)
        self.assertGreater(model.cell[0].weight.grad.norm().item(), 0)
        self.assertGreater(q.grad.norm().item(), 0)
        g, y, _, _ = get_tokens("fit")
        m = np.unpackbits(packed[:16], axis=1, count=601).astype(bool)
        pred = adapt.reconstruction(
            h,
            model.decode,
            torch.tensor(g[:16]).long(),
            torch.tensor(y[:16]),
            torch.tensor(m),
        )
        hand = []
        for j in range(16):
            w = model.decode(torch.tensor(g[j, m[j]]).long())
            hand.append(
                (w[:, :32] @ h[j] + w[:, 32] - torch.tensor(y[j, m[j]]) / 50.0)
                .square()
                .mean()
            )
        torch.testing.assert_close(pred, torch.stack(hand).mean())

    def test_baselines(self):
        for s in (17, 42, 73):
            run = read(f"followup/original/runs/B{s}/run.json")
            self.assertEqual(run["steps"], 780)
            self.assertEqual(
                run["initial"], read("protocol.json")["profile"]["B"]["initial"]
            )
            self.assertEqual(
                run["checkpoint_hash"], sha(f"followup/original/runs/B{s}/last.pt")
            )
            self.assertEqual(np.load(f"followup/original/B{s}.npy").shape, (10000, 512))
        for view in ("shared", "native"):
            self.assertEqual(np.load(D / f"PCA_{view}.npz")["x"].shape, (10000, 50))
            for j in range(1, 6):
                with np.load(D / f"scFoundation_{view}_D{j}.npz") as f:
                    self.assertEqual(f["x"].shape, (2000, 3072))
                    np.testing.assert_allclose(
                        np.linalg.norm(f["x"], axis=1), 1, atol=1e-5
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
