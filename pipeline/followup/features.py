"""Immutable scGPT features. No clean contextual states enter the masked path."""

from cohort import D, np, sha, read
from common import masks, Path
from model import Online, torch, PAD
import time, sys, hashlib, copy

SEEDS = [17, 42, 73]


def tokens(role):
    if role in ("fit", "fresh"):
        path = D / (role + ".npz")
        assert (
            sha(path)
            == read("followup/" + ("fit" if role == "fit" else "cohort") + ".json")[
                "sha"
            ][path.name]
        )
    else:
        path = Path("data") / (role + ".npz")
        assert sha(path) == read("protocol.json")["files"][str(path)]
    with np.load(path) as f:
        return tuple(f[k] for k in ["genes", "values", "ids", "length"])


def views(role):
    yield "clean", None, None
    if role in ["fit", "train"]:
        for epoch in range(5):
            for seed in SEEDS:
                yield f"{seed}_{epoch}", seed, epoch


@torch.inference_mode()
def extract(role):
    assert (
        sha("raw/best_model.pt") == read("protocol.json")["files"]["raw/best_model.pt"]
    )
    model = Online().cuda().eval()
    del model.decoder
    heads = [model.last]
    if role == "fresh":
        for number in SEEDS:
            folder = Path(f"followup/original/runs/B{number}")
            assert (
                sha(folder / "last.pt") == read(folder / "run.json")["checkpoint_hash"]
            )
            last = copy.deepcopy(model.last)
            last.load_state_dict(
                torch.load(folder / "last.pt", map_location="cuda", weights_only=True)
            )
            heads.append(last.eval())
    genes, values, ids, length = tokens(role)
    g = torch.tensor(genes, dtype=torch.long, device="cuda")
    y = torch.tensor(values, dtype=torch.float, device="cuda")
    for key, seed, epoch in views(role):
        dest = D / f"{role}_cls_{key}.npz"
        if dest.exists():
            continue
        t = time.perf_counter()
        if seed is None:
            v = y
            packed = np.empty(0, "u1")
        else:
            mask = masks(ids, length, seed, epoch)
            assert (values[mask] > 0).all() and not mask[:, 0].any()
            packed = np.packbits(mask, axis=1)
            if role == "train":
                with np.load(f"data/plan_{key}.npz") as f:
                    assert np.array_equal(packed, f["mask"])
            v = y.masked_fill(torch.from_numpy(mask).cuda(), -1)
        rows = []
        parts = []
        with torch.autocast("cuda", torch.bfloat16, enabled=seed is not None):
            for begin in range(0, len(y), 1024):
                part = D / f"partial_{role}_{key}_{begin}.npy"
                if not part.exists():
                    chunks = []
                    for i in range(begin, min(len(y), begin + 1024), 16):
                        ix = slice(i, i + 16)
                        pad = g[ix].eq(PAD) if length[ix].min() < 600 else None
                        if role == "fresh":
                            prefix = model.prefix(g[ix], v[ix], pad)
                            chunk = torch.stack(
                                [
                                    torch.nn.functional.normalize(
                                        layer(prefix, src_key_padding_mask=pad)[
                                            :, 0
                                        ].float(),
                                        dim=-1,
                                    )
                                    for layer in heads
                                ],
                                dim=1,
                            )
                            if i == 0:
                                torch.testing.assert_close(
                                    chunk[:, 0], model.clean(g[ix], v[ix], pad)
                                )
                            chunks.append(chunk)
                        else:
                            chunks.append(model.clean(g[ix], v[ix], pad))
                    temporary = part.with_suffix(".tmp.npy")
                    np.save(temporary, torch.cat(chunks).cpu().numpy())
                    temporary.replace(part)
                rows.append(np.load(part))
                parts.append(part)
                if begin % 4096 == 0:
                    print(role, key, begin, time.perf_counter() - t)
        z = np.vstack(rows)
        if role == "fresh":
            for j, number in enumerate(SEEDS):
                np.save(f"followup/original/B{number}.npy", z[:, j + 1])
            z = z[:, 0]
        assert len(z) == len(ids)
        assert np.isfinite(z).all()
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1.0e-5)
        tmp = dest.with_suffix(".part.npz")
        np.savez(tmp, x=z, mask=packed, order=hashlib.sha256(ids.tobytes()).hexdigest())
        tmp.replace(dest)
        for part in parts:
            part.unlink()
        print(role, key, len(z), time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    for role in sys.argv[1:]:
        extract(role)
