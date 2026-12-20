from common import Path, read, save, sha, np, masks
from model import make_pair, expression, auxiliary, ema, PAD, CLS, torch, nn, F
import time, hashlib, sys

MICRO = 16


def signature(module):
    h = hashlib.sha256()
    for name, x in module.state_dict().items():
        h.update(name.encode())
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def inputs(role, limit=None):
    with np.load("data/" + role + ".npz") as f:
        ids = f["ids"]
        n = f["length"]
        idx = np.arange(len(ids))
        if limit:
            idx = idx.reshape(5, -1)[:, :limit].ravel()
        g = torch.tensor(f["genes"][idx], device="cuda", dtype=torch.long)
        y = torch.tensor(f["values"][idx], device="cuda", dtype=torch.float)
    assert (
        (g[:, 0] == CLS).all()
        and (y[:, 0] == -2).all()
        and ((g[:, 1:] == PAD) == (y[:, 1:] == -2)).all()
    )
    return (g, y, ids[idx], n[idx])


def batch(data, idx, m):
    g, y = data[0][idx], data[1][idx]
    return g, y, m[idx], g.eq(PAD) if data[3].min() < 600 else None


def losses(pair, b, check=False, cached=None):
    model, teacher, pred = pair
    g, y, m, pad = b
    with torch.autocast("cuda", torch.bfloat16):
        prefix = model.prefix(g, y.masked_fill(m, -1), pad)
        out = model.last(prefix, src_key_padding_mask=pad)
        rec = expression(model.decoder(out)["pred"], y, m)
        j = rec.new_zeros(())
        if teacher is not None:
            with torch.no_grad():
                clean = model.prefix(g, y, pad) if cached is None else cached
                z = teacher(clean, src_key_padding_mask=pad)[:, 0]
            j = auxiliary(pred(out[:, 0]), z)
            if check:
                assert not torch.equal(prefix, clean) and not z.requires_grad
                grad = (
                    torch.autograd.grad(
                        j, model.last.linear1.weight, retain_graph=True
                    )[0]
                    .norm()
                    .item()
                )
                assert grad > 0
                print("auxiliary gradient", grad)
    return rec, j


def parameters(pair):
    model, _, pred = pair
    return {
        pfx + k: v
        for pfx, module in [("online.", model), ("predictor.", pred)]
        if module is not None
        for k, v in module.named_parameters()
        if v.requires_grad
    }


def optimizer(pair):
    return torch.optim.AdamW(
        list(parameters(pair).values()), lr=1e-4, weight_decay=0.01
    )


def step(pair, opt, data, idx, m, check=False, cache=None):
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(2, device="cuda")
    for start in range(0, len(idx), MICRO):
        ix = idx[start : start + MICRO]
        cached = None if cache is None else cache[ix]
        rec, j = losses(pair, batch(data, ix, m), check and start == 0, cached)
        scale = len(ix) / len(idx)
        ((rec + 0.2 * j) * scale).backward()
        total += torch.stack([rec.detach(), j.detach()]) * scale
    nn.utils.clip_grad_norm_(
        list(parameters(pair).values()), 1, error_if_nonfinite=True
    )
    opt.step()
    if pair[1] is not None:
        ema(pair[1], pair[0].last)
    return total


def smoke():
    data = inputs("train")
    idx = np.arange(64)
    m = torch.tensor(masks(data[2][:64], data[3][:64], 42, 0), device="cuda")
    assert not m[:, 0].any() and (data[1][:64][m] > 0).all()
    profile = {"gpu": torch.cuda.get_device_name(), "micro": MICRO}
    for arm in "BC":
        pair = make_pair(arm, 42)
        model, teacher, pred = pair
        save("logs/load.json", model.audit)
        initial = signature(model)
        frozen = [p.detach().clone() for p in model.parameters() if not p.requires_grad]
        before = signature(model.last)
        enc = model.value_encoder(
            torch.tensor([[-2.0, -1.0, 0.0, 1.0]], device="cuda")
        )[0]
        assert torch.pdist(enc).min() > 0
        opt = optimizer(pair)
        if teacher:
            assert signature(teacher) == before
        old = model.last.linear1.weight.detach().clone()
        loss = step(pair, opt, data, idx, m, True)
        assert (
            signature(model.last) != before
            and model.last.linear1.weight.grad.norm() > 0
        )
        if teacher:
            torch.testing.assert_close(
                teacher.linear1.weight, 0.99 * old + 0.01 * model.last.linear1.weight
            )
            assert all(p.grad is None for p in teacher.parameters())
        assert all(
            p.grad is None and torch.equal(p, x)
            for p, x in zip(
                [p for p in model.parameters() if not p.requires_grad],
                frozen,
                strict=True,
            )
        )
        if arm == "B":
            ref = loss[0].item()
        else:
            assert (
                abs(loss[0].item() - ref) < 1e-6 and initial == profile["B"]["initial"]
            )
        del frozen
        torch.cuda.reset_peak_memory_stats()
        start = sync()
        for _ in range(5):
            step(pair, opt, data, idx, m)
        dt = (sync() - start) / 5
        profile[arm] = dict(
            initial=initial,
            step_seconds=dt,
            cells_per_second=64 / dt,
            peak_bytes=torch.cuda.max_memory_allocated(),
            loss=loss.tolist(),
            names=list(parameters(pair)),
            count=sum(x.numel() for x in parameters(pair).values()),
        )
        print(arm, dt, loss.tolist(), profile[arm]["peak_bytes"])
        del pair, model, teacher, pred, opt
    pair = make_pair("B", 42)
    pair[0].last.eval()
    opt = optimizer(pair)
    g, y, mask, pad = batch(data, idx[:4], m)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        h = pair[0].prefix(g, y.masked_fill(mask, -1), pad)
    curve = []
    for _ in range(80):
        model = pair[0]
        opt.zero_grad()
        rec = expression(
            model.decoder(model.last(h.float(), src_key_padding_mask=pad))["pred"],
            y,
            mask,
        )
        rec.backward()
        opt.step()
        curve.append(rec.item())
    print("overfit", curve[0], curve[-1])
    assert curve[-1] < curve[0] * 0.9
    profile["tiny_overfit"] = curve
    save("logs/profile.json", profile)


@torch.no_grad()
def monitor(pair, train, val, vm):
    model, teacher, pred = pair
    model.eval()
    values = []
    with torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(val[2]), MICRO):
            b = batch(val, slice(i, i + MICRO), vm)
            values.append(losses((model, None, None), b)[0])
        dm = torch.tensor(masks(train[2][:64], train[3][:64], 42, 0), device="cuda")
        hs = []
        zs = []
        ps = []
        for i in range(0, 64, MICRO):
            g, y, m, pad = batch(train, slice(i, i + MICRO), dm)
            h = model.last(
                model.prefix(g, y.masked_fill(m, -1), pad), src_key_padding_mask=pad
            )[:, 0]
            z = (teacher if teacher else model.last)(
                model.prefix(g, y, pad), src_key_padding_mask=pad
            )[:, 0]
            hs.append(h.float())
            zs.append(z.float())
            ps.append(pred(h).float() if pred else h.float())
    model.last.train()
    model.decoder.train()
    h, z, p = map(torch.cat, (hs, zs, ps))
    s = torch.linalg.svdvals((h - h.mean(0)).cpu())
    prob = s / s.sum().clamp_min(1e-12)
    score = dict(
        validation=torch.stack(values).mean().item(),
        variance=h.var(0).mean().item(),
        effective_rank=float(torch.exp(-torch.special.xlogy(prob, prob).sum())),
        matched=F.cosine_similarity(p, z).mean().item(),
        shuffled=F.cosine_similarity(p, z.roll(1, 0)).mean().item(),
        cls_matched=F.cosine_similarity(h, z).mean().item(),
        cls_shuffled=F.cosine_similarity(h, z.roll(1, 0)).mean().item(),
    )
    assert np.isfinite(list(score.values())).all()
    return score


@torch.no_grad()
def clean_cache(model, data):
    g, y, _, length = data
    cache = torch.empty((*g.shape, 512), device="cuda", dtype=torch.float32)
    with torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(g), MICRO):
            ix = slice(i, i + MICRO)
            pad = g[ix].eq(PAD) if length.min() < 600 else None
            cache[ix] = model.prefix(g[ix], y[ix], pad)
            if i == 0:
                assert torch.equal(cache[ix], model.prefix(g[ix], y[ix], pad))
    return cache


def atomic_pt(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(arm, seed, protocol, train, val, vm):
    name = f"{arm}{seed}"
    dest = Path("runs") / name
    dest.mkdir(exist_ok=True)
    resume = dest / "resume.pt"
    final = dest / "last.pt"
    if (dest / "run.json").exists():
        assert sha(final) == read(dest / "run.json")["checkpoint_hash"]
        return
    wall_start = sync()
    pair = make_pair(arm, seed)
    model, teacher, pred = pair
    config = protocol["profile"][arm]
    assert (
        signature(model) == config["initial"]
        and list(parameters(pair)) == config["names"]
    )
    opt = optimizer(pair)
    modules = [x for x in (model.last, model.decoder, teacher, pred) if x is not None]
    steps = len(train[2]) // 64
    history = []
    wall_prior = 0.0
    elapsed = 0.0
    peak = 0
    cache_seconds = 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["protocol"] == sha("protocol.json")
        for x, w in zip(modules, state["modules"], strict=True):
            x.load_state_dict(w)
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        history = state["history"]
        wall_prior = state["wall_seconds"]
        elapsed = state["elapsed"]
        peak = state["peak"]
        cache_seconds = state["cache_seconds"]
        assert state["step"] == len(history) * steps
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    cache = clean_cache(model, train) if teacher and len(history) < 5 else None
    t = sync() - start
    elapsed += t
    cache_seconds += t
    print(name, "cache", t)
    for epoch in range(len(history), 5):
        key = f"{seed}_{epoch}"
        with np.load("data/plan_" + key + ".npz") as f:
            order = f["order"]
            m = np.unpackbits(f["mask"], axis=1, count=601).astype(bool)
        assert (
            hashlib.sha256(m[order].tobytes()).hexdigest() == protocol["mask_hash"][key]
        )
        m = torch.tensor(m, device="cuda")
        start = sync()
        losses_epoch = []
        for i in range(steps):
            idx = order[i * 64 : (i + 1) * 64]
            losses_epoch.append(step(pair, opt, train, idx, m, cache=cache))
            if (i + 1) % 40 == 0:
                print(name, epoch, i + 1, losses_epoch[-1].tolist(), sync() - start)
        dt = sync() - start
        elapsed += dt
        e, j = torch.stack(losses_epoch).mean(0).tolist()
        stats = monitor(pair, train, val, vm)
        stats.update(
            epoch=epoch + 1,
            steps=(epoch + 1) * steps,
            expression=e,
            J=j if teacher else None,
            seconds=dt,
            lr=opt.param_groups[0]["lr"],
            mask=protocol["mask_hash"][key],
            rng=hashlib.sha256(
                torch.cuda.get_rng_state().numpy().tobytes()
            ).hexdigest(),
        )
        history.append(stats)
        print(name, stats)
        peak = max(peak, torch.cuda.max_memory_allocated())
        for group in opt.param_groups:
            group["lr"] *= 0.9
        atomic_pt(
            resume,
            dict(
                modules=[x.state_dict() for x in modules],
                opt=opt.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
                history=history,
                elapsed=elapsed,
                wall_seconds=wall_prior + sync() - wall_start,
                peak=peak,
                step=(epoch + 1) * steps,
                cache_seconds=cache_seconds,
                protocol=sha("protocol.json"),
            ),
        )
        save(dest / "history.json", history)
    atomic_pt(final, model.last.state_dict())
    save(
        dest / "run.json",
        dict(
            arm=arm,
            seed=seed,
            training_seconds=elapsed,
            wall_seconds=wall_prior + sync() - wall_start,
            cache_seconds=cache_seconds,
            peak_vram=peak,
            trainable_parameters=config["count"],
            gpu=torch.cuda.get_device_name(),
            checkpoint_hash=sha(final),
            initial=config["initial"],
            steps=steps * 5,
            protocol=sha("protocol.json"),
        ),
    )
    resume.unlink(missing_ok=True)


def full():
    p = read("protocol.json")
    assert read("protocol.yaml") == p
    for f, h in p["files"].items():
        if f.startswith(("data/test", "data/labels", "raw/rna")):
            continue
        assert sha(f) == h, f
    train = inputs("train", p["training_cap"])
    val = inputs("validation")
    vm = torch.tensor(masks(val[2], val[3], 42, 0), device="cuda")
    for seed in p["seeds"]:
        for arm in "BC":
            fit(arm, seed, p, train, val, vm)
        b, c = [read(f"runs/{arm}{seed}/history.json") for arm in "BC"]
        assert all(
            x[k] == y[k]
            for x, y in zip(b, c, strict=True)
            for k in ("mask", "steps", "rng", "lr")
        )
    save(
        "runs/fixed.json",
        {f"{a}{s}": sha(f"runs/{a}{s}/last.pt") for s in p["seeds"] for a in "BC"},
    )


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[1]]()
