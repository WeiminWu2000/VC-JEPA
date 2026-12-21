"""Refit the unchanged published reconstruction baseline exclusively on P4."""

from features import tokens, SEEDS, torch
from common import read, sha, np, masks, Path, save
import train, os, hashlib


def prepare():
    dest = Path("followup/original")
    dest.mkdir(exist_ok=True)
    (dest / "data").mkdir(exist_ok=True)
    (dest / "runs").mkdir(exist_ok=True)
    for d in ("raw", "source"):
        if not (dest / d).exists():
            (dest / d).symlink_to(Path(d).resolve(), target_is_directory=True)
    g, y, ids, length = tokens("fit")
    config = dict(
        profile=read("protocol.json")["profile"],
        seeds=SEEDS,
        training_cap=2000,
        mask_hash={},
        source=sha("train.py"),
        fit=sha("followup/fit.json"),
        train="first 10000 P4",
        monitor="next 1000 P4",
    )
    for role, ix in [("train", slice(10000)), ("validation", slice(10000, None))]:
        np.savez(
            dest / "data" / f"{role}.npz",
            genes=g[ix],
            values=y[ix],
            ids=ids[ix],
            length=length[ix],
        )
    for seed in SEEDS:
        for epoch in range(5):
            order = np.random.default_rng([seed, epoch]).permutation(10000)
            m = masks(ids[:10000], length[:10000], seed, epoch)
            key = f"{seed}_{epoch}"
            np.savez(
                dest / "data" / f"plan_{key}.npz",
                order=order,
                mask=np.packbits(m, axis=1),
            )
            config["mask_hash"][key] = hashlib.sha256(m[order].tobytes()).hexdigest()
    p = dest / "protocol.json"
    if p.exists():
        assert config == read(p)
    else:
        save(p, config)
    return dest, config


def main():
    root = Path.cwd()
    dest, p = prepare()
    os.chdir(dest)
    tr = train.inputs("train")
    val = train.inputs("validation")
    vm = torch.tensor(masks(val[2], val[3], 42, 0), device="cuda")
    for seed in SEEDS:
        train.fit("B", seed, p, tr, val, vm)
    os.chdir(root)


if __name__ == "__main__":
    main()
