"""Matched cell adapters over the frozen whole-human scGPT and training PCA."""

import hashlib, time, sys
from common import np, read, save, sha, Path
from teacher import D, features, build
from rna import get_tokens
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (17, 42, 73)
OUT = Path("followup/runs")
device = "cpu"


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(
            nn.Linear(562, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 32),
        )
        self.decode = nn.Embedding(60697, 33, sparse=False)
        nn.init.normal_(self.decode.weight, std=0.01)

    def forward(self, x):
        return F.normalize(self.cell(x), dim=1)


def tensor(x):
    return torch.as_tensor(x, device=device)


def signature(model):
    return hashlib.sha256(
        b"".join(
            v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()
        )
    ).hexdigest()


def target_stats(g, y):
    use = y > 0
    num = np.bincount(g[use], minlength=60697)
    s = np.bincount(g[use], weights=y[use] / 50.0, minlength=60697)
    return ((s + 5) / (num + 10)).astype("f")


def load_view(role, key, centers):
    z, _, m = features(role, key, centers)
    return tensor(z), tensor(
        np.unpackbits(m, axis=1, count=601).astype(bool)
    ) if m is not None else None


def reconstruction(h, head, g, y, mask):
    # Only masked expression positions are predicted. Repeated gene indices accumulate gradients.
    r, c = torch.where(mask)
    w = head(g[r, c])
    residual = (w[:, :32] * h[r]).sum(1) + w[:, 32] - y[r, c].float() / 50
    counts = mask.sum(1)
    return (residual.square() / counts[r]).sum() / len(h)


def latent(h, Q, target):
    # Learn a rotation with a Cayley transform. The training predictor cannot rescale latent distances.
    I = torch.eye(len(Q), device=h.device)
    S = Q - Q.T
    R = torch.linalg.solve(I + S, I - S)
    return (1 - (h @ R * target.detach()).sum(1)).mean()


def fit(role, seed, arm, inputs, teacher, genes, values, bias, clean):
    torch.manual_seed(seed)
    model = Adapter().to(device)
    with torch.no_grad():
        model.decode.weight[:, 32].copy_(bias)
    init = signature(model)
    Q = nn.Parameter(torch.zeros(32, 32, device=device))
    params = list(model.parameters()) + ([Q] if arm == "C" else [])
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
    history = []
    t = time.monotonic()
    for epoch, (x, mask, order) in enumerate(inputs):
        assert len(order) == 10000 and (values[mask] > 0).all()
        model.train()
        losses = []
        aux_grad = None
        for i in range(0, 9984, 64):
            ix = order[i : i + 64]
            opt.zero_grad(set_to_none=True)
            h = model(x[ix])
            rec = reconstruction(h, model.decode, genes[ix], values[ix], mask[ix])
            j = rec.new_zeros(())
            if arm == "C":
                j = latent(h, Q, teacher[ix])
                if i == 0:
                    aux_grad = (
                        torch.autograd.grad(j, model.cell[0].weight, retain_graph=True)[
                            0
                        ]
                        .norm()
                        .item()
                    )
                    assert aux_grad > 0 and not teacher.requires_grad
            (rec + 0.2 * j).backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack([rec.detach(), j.detach()]))
        model.eval()
        with torch.no_grad():
            val = model(clean[10000:]) if len(clean) > 10000 else model(clean[:1000])
            var = val.var(0).mean().item()
            spect = torch.linalg.svdvals(val - val.mean(0))
            p = spect / spect.sum()
            rank = torch.exp(-torch.special.xlogy(p, p).sum()).item()
            rec, j = torch.stack(losses).mean(0).tolist()
            stats = dict(
                epoch=epoch + 1,
                steps=(epoch + 1) * 156,
                expr=rec,
                J=j if arm == "C" else None,
                aux_grad=aux_grad,
                variance=var,
                rank=rank,
                mask_hash=hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest(),
                rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            )
            if len(clean) > 10000:
                ref = model(x[10000:])
                stats.update(
                    matched=float((ref * val).sum(1).mean()),
                    shuffled=float((ref * val.roll(1, 0)).sum(1).mean()),
                    held_reconstruction=float(
                        reconstruction(
                            ref,
                            model.decode,
                            genes[10000:],
                            values[10000:],
                            mask[10000:],
                        )
                    ),
                )
        print(role, arm, seed, epoch, rec, j, rank, flush=True)
        history.append(stats)
        opt.param_groups[0]["lr"] *= 0.9
    assert var > 0 and signature(model) != init
    dest = OUT / role / f"{arm}{seed}.pt"
    tmp = dest.with_suffix(".tmp")
    torch.save(model.cell.state_dict(), tmp)
    tmp.replace(dest)
    save(
        dest.with_suffix(".json"),
        dict(
            initial=init, history=history, sha=sha(dest), seconds=time.monotonic() - t
        ),
    )
    return history


def train(role):
    (OUT / role).mkdir(exist_ok=True, parents=True)
    if not (D / f"{role}_teacher.npz").exists():
        build(role)
    with np.load(D / f"{role}_teacher.npz") as f:
        centers = f["cls"], f["rna"]
        teacher = tensor(f["target"])
    g, y, ids, n = get_tokens(role)
    bias = tensor(target_stats(g[:10000], y[:10000]))
    g, y = tensor(g.astype("int64")), tensor(y)
    clean, _ = load_view(role, "clean", centers)
    for seed in SEEDS:
        views = []
        for epoch in range(5):
            key = f"{seed}_{epoch}"
            x, m = load_view(role, key, centers)
            assert (m.sum(1).numpy() == n * 2 // 5).all()
            order = np.random.default_rng([seed, epoch]).permutation(10000)
            folder = Path("followup/original/data") if role == "fit" else Path("data")
            with np.load(folder / f"plan_{key}.npz") as f:
                assert np.array_equal(order, f["order"])
                assert np.array_equal(np.packbits(m[:10000].numpy(), axis=1), f["mask"])
            views.append((x, m, order))
        stats = []
        for arm in "BC":
            dest = OUT / role / f"{arm}{seed}.json"
            if not dest.exists():
                fit(role, seed, arm, views, teacher, g, y, bias, clean)
            entry = read(dest)
            assert entry["sha"] == sha(dest.with_suffix(".pt"))
            stats.append(entry)
        b, c = stats
        assert b["initial"] == c["initial"]
        for l, r in zip(b["history"], c["history"], strict=True):
            assert all(l[k] == r[k] for k in ("rng", "mask_hash", "steps"))
    save(
        OUT / role / "fixed.json",
        {p.name: sha(p) for p in sorted((OUT / role).glob("*.pt"))},
    )


def inference(role, query):
    with np.load(D / f"{role}_teacher.npz") as f:
        centers = f["cls"], f["rna"]
    clean, _ = load_view(query, "clean", centers)
    with torch.no_grad():
        for arm in "BC":
            for seed in SEEDS:
                key = f"{arm}{seed}"
                model = Adapter().cell
                path = OUT / role / f"{key}.pt"
                assert sha(path) == read(OUT / role / "fixed.json")[path.name]
                model.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                x = F.normalize(model.eval()(clean), dim=1).numpy()
                np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1.0e-5)
                np.save(OUT / role / f"{key}.npy", x)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for role in sys.argv[1:]:
        train(role)
