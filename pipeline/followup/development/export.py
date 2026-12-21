"""Export the direct paired encoders. Verify deployed outputs on P4 only."""

import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt import D, SEEDS, load_view
from common import read, save, sha
from denoise import Student, out


class Inference(nn.Module):
    def __init__(self, net, cls_center, rna_center):
        super().__init__()
        self.net = net
        self.register_buffer("cls_center", torch.tensor(cls_center))
        self.register_buffer("rna_center", torch.tensor(rna_center))

    def forward(self, cls, pcs):
        x = F.normalize(cls - self.cls_center, dim=1)
        y = F.normalize(pcs - self.rna_center, dim=1)
        features = torch.cat((x, y), dim=1) / 1.4142135623730951
        return F.normalize(
            F.normalize(features[:, 512:], dim=1) + self.net(features), dim=1
        )


@torch.inference_mode()
def main(anchored=False):
    source = out.parent / "anchored" if anchored else out
    torch.set_num_threads(4)
    folder = source / "encoders"
    folder.mkdir(exist_ok=True)
    with np.load(D / "fit_cls_clean.npz") as a, np.load(D / "fit_rna_clean.npz") as b:
        assert a["order"].item() == b["order"].item()
        cls, pcs = a["x"], b["x"]
    centers = cls[:10000].mean(0), pcs[:10000].mean(0)
    features, _ = load_view("fit", "clean", centers)
    inputs = torch.tensor(cls[10000:]), torch.tensor(pcs[10000:])
    assert [tuple(t.shape) for t in inputs] == [(1000, 512), (1000, 50)]
    weights = read(source / "diagnostics.json")
    summary = {}
    for seed in SEEDS:
        assert weights[f"B{seed}"]["initial"] == weights[f"C{seed}"]["initial"]
        for arm in "BC":
            key = f"{arm}{seed}"
            path = source / (key + ".pt")
            assert sha(path) == weights[key]["sha"]
            model = Student().eval()
            model.net.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            expected = model(features[10000:])
            deployed = torch.jit.script(Inference(model.net, *centers).eval())
            artifact = folder / (key + ".pt")
            torch.jit.save(deployed, str(artifact))
            loaded = torch.jit.load(str(artifact)).eval()
            assert all(
                k.startswith("net.") or k.endswith("_center")
                for k in loaded.state_dict()
            )
            actual = loaded(*inputs)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
            torch.testing.assert_close(
                loaded(inputs[0][:1], inputs[1][:1]), actual[:1], atol=2e-6, rtol=0
            )
            torch.testing.assert_close(
                actual.norm(dim=1), torch.ones(1000), atol=1e-6, rtol=0
            )
            summary[key] = dict(
                source=sha(path),
                artifact=sha(artifact),
                max_error=float((actual - expected).abs().max()),
            )
            print(key, summary[key]["max_error"])
    save(folder / "verification.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchored", action="store_true")
    main(parser.parse_args().anchored)
