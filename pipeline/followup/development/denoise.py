"""Predict all 50 clean RNA coordinates. Uses only P4 train and unlabeled dev rows."""

from residual import nearest, overlap
from common import save, np, Path, sha
from adapt import get_tokens, load_view, target_stats, signature, SEEDS, D
import argparse
from common import read
import torch
from torch import nn
from torch.nn import functional as F

out = Path("followup/development/denoise")
device = "cuda"


class Student(nn.Module):
    def __init__(self, bounded=False):
        super().__init__()
        self.bounded = bounded
        self.net = nn.Sequential(
            nn.Linear(562, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 50),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.head = nn.Embedding(60697, 51)
        nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, x):
        anchor = F.normalize(x[:, 512:], dim=1)
        delta = self.net(x)
        if self.bounded:
            # Keep only the tangent component, with norm strictly below 0.2.
            delta = delta - (delta * anchor).sum(1, keepdim=True) * anchor
            delta = delta / torch.sqrt(1 + 25 * delta.square().sum(1, keepdim=True))
        return F.normalize(anchor + delta, dim=1)


def reliability():
    """Per-PC repeatability of masked RNA on the fitting cells only."""
    views = []
    for key in ("17_0", "42_0"):
        with np.load(D / f"fit_rna_{key}.npz") as data:
            x = data["x"][:10000].astype(np.float64)
            assert x.shape == (10000, 50)
            views.append((x - x.mean(0)) / x.std(0))
    weights = np.clip(np.mean(views[0] * views[1], axis=0), 0, 1)
    assert np.isfinite(weights).all() and weights.sum() > 0
    return weights.astype("f")


def run(weighted=False, bounded=False, anchored=False):
    assert sum((weighted, bounded, anchored)) <= 1
    dest = out.parent / "repeatable" if weighted else out
    if bounded:
        dest = out.parent / "bounded"
    if anchored:
        dest = out.parent / "anchored"
    dest.mkdir(exist_ok=True, parents=True)
    g, y, _, n = get_tokens("fit")
    with np.load(D / "fit_teacher.npz") as data:
        centers = data["cls"], data["rna"]
    clean = load_view("fit", "clean", centers)[0].to(device)
    assert len(clean) == 11000
    target = F.normalize(clean[:10000, 512:], dim=1).detach()
    if weighted:
        weights = reliability()
        save(dest / "weights.json", weights.tolist())
        target = F.normalize(target * torch.tensor(weights, device=device), dim=1)
    ref = nearest(clean[10000:, 512:], clean[:10000, 512:])
    bias = torch.tensor(target_stats(g[:10000], y[:10000]), device=device)
    genes = torch.tensor(g[:10000], dtype=torch.long, device=device)
    values = torch.tensor(y[:10000], dtype=torch.float, device=device) / 50.0
    results = {}
    if weighted:
        previous = read(out / "diagnostics.json")
        for s in SEEDS:
            key = f"B{s}"
            assert sha(out / (key + ".pt")) == previous[key]["sha"]
            results[key] = previous[key]
    for seed in SEEDS:
        views = []
        for epoch in range(5):
            x, m = load_view("fit", f"{seed}_{epoch}", centers)
            assert np.array_equal(m.sum(1).numpy(), n * 2 // 5)
            with np.load(f"followup/original/data/plan_{seed}_{epoch}.npz") as plan:
                assert np.array_equal(
                    np.packbits(m[:10000].numpy(), axis=1), plan["mask"]
                )
                views.append(
                    (
                        x.to(device),
                        m[:10000].to(device),
                        torch.tensor(plan["order"][:9984], device=device),
                    )
                )
        for arm in "C" if weighted else "BC":
            torch.manual_seed(seed)
            model = Student(bounded=bounded).to(device)
            model.head.weight.data[:, 50].copy_(bias)
            init = signature(model)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
            for epoch, (x, m, order) in enumerate(views):
                model.train()
                for step, ix in enumerate(order.split(64)):
                    h = model(x[ix])
                    mask = m[ix]
                    r, c = torch.where(mask)
                    w = model.head(genes[ix[r], c])
                    err = (w[:, :50] * h[r]).sum(1) + w[:, 50] - values[ix[r], c]
                    rec = (err.square() / mask.sum(1)[r]).sum() / 64
                    loss = rec
                    if anchored:
                        # Apply the same clean identity penalty to both arms.
                        clean_delta = model.net(clean[ix])
                        loss = loss + 0.2 * clean_delta.square().sum(1).mean()
                    if arm == "C":
                        j = 1 - (h * target[ix]).sum(1).mean()
                        if step == 0:
                            assert (
                                torch.autograd.grad(
                                    j, model.net[-1].weight, retain_graph=True
                                )[0].norm()
                                > 0
                            )
                        loss = loss + 0.2 * j
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
                opt.param_groups[0]["lr"] *= 0.9
            if bounded or anchored:
                if arm == "B":
                    stream = torch.cuda.get_rng_state()
                else:
                    assert torch.equal(stream, torch.cuda.get_rng_state())
            model.eval()
            key = arm + str(seed)
            path = dest / (key + ".pt")
            torch.save(model.net.state_dict(), path)
            with torch.no_grad():
                bank = model(clean[:10000])
                query = model(x[10000:])
                scores = dict(
                    clean=overlap(ref, nearest(model(clean[10000:]), bank)),
                    masked=overlap(ref, nearest(query, bank)),
                    cosine=float(
                        (query * F.normalize(clean[10000:, 512:], dim=1)).sum(1).mean()
                    ),
                    initial=init,
                    sha=sha(path),
                    steps=780,
                )
                results[key] = scores
                print(key, scores, flush=True)
        assert (
            results["B" + str(seed)]["initial"] == results["C" + str(seed)]["initial"]
        )
    save(dest / "diagnostics.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weighted", action="store_true")
    cli.add_argument("--bounded", action="store_true")
    cli.add_argument("--anchored", action="store_true")
    args = cli.parse_args()
    run(args.weighted, args.bounded, args.anchored)
