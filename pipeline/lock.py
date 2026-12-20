from common import np, save, read, sha, Path, masks
import hashlib


def lock():
    if Path("protocol.json").exists():
        assert read("protocol.json") == read("protocol.yaml")
        return
    audit = read("data/audit.json")
    profile = read("logs/profile.json")
    seconds = sum(profile[a]["step_seconds"] for a in "BC")
    # Conservative 50% allowance for validation, diagnostics and contention.
    hours = seconds * 156 * 5 * 3 * 1.5 / 3600
    cap = 2000 if hours <= 24 else 1000
    seeds = [17, 42, 73] if hours / 2 <= 24 else [42]
    assert all(x["selected"] == 2000 for x in audit["donors"].values())
    with np.load("data/train.npz") as f:
        ix = np.arange(len(f["ids"])).reshape(5, -1)[:, :cap].ravel()
        ids = f["ids"][ix]
        length = f["length"][ix]
    hashes = {}
    for seed in seeds:
        for epoch in range(5):
            order = np.random.default_rng([seed, epoch]).permutation(len(ids))
            m = masks(ids, length, seed, epoch)
            key = f"{seed}_{epoch}"
            np.savez(f"data/plan_{key}.npz", order=order, mask=np.packbits(m, axis=1))
            hashes[key] = hashlib.sha256(m[order].tobytes()).hexdigest()
    p = dict(
        title="Can cells find their own kind?",
        status="Local protocol lock, no external registration",
        cohort="GSE164378 RNA only, Zenodo 22883697",
        split=audit["split"],
        selection="ascending SHA256(cell-jepa-v1/ID), >=100 expressed vocabulary genes, up to 2000 per person",
        training_cap=cap,
        seeds=seeds,
        projected_full_hours=hours,
        tier="full" if cap == 2000 else ("half" if len(seeds) > 1 else "single seed"),
        backbone="wanglab/scGPT-human a24c237737a40f3720f75abb555489e9fe753be6, post-norm, CLS after layer 12",
        inputs="51 bins over expressed matched genes with scGPT randomized ties, first 64 SHA256 bits of bin/ID and gene/ID for PCG64, sample <=600 plus CLS, PAD=-2, mask=-1",
        mask="floor(0.4*n) without replacement, first 64 SHA256 bits mask/seed/epoch/ID, epochs 0..4",
        mask_hash=hashes,
        training="AdamW lr 0.0001 x 0.9 per epoch, wd 0.01, clip 1, batch 64 drop tail after permutation, 5 epochs final only, bf16 autocast, frozen prefix eval, shared dropout 0.2, fixed validation reconstruction",
        arms={
            "A": "original once",
            "B": "per-cell masked MSE of residual/50",
            "C": "B + 0.2 mean(1-cosine(512-256 GELU LayerNorm-512 predictor, clean EMA CLS)), EMA 0.99 after step",
        },
        profile={k: v for k, v in profile.items() if k != "tiny_overfit"},
        evaluation="Test donors independently, clean L2 CLS, omit missing celltype.l1, scipy cdist exact Euclidean 15-NN stable ties, undirected binary union, deterministic graph seed 42, leidenalg RBConfiguration resolution 1 seed 42 iterations -1. Arithmetic NMI, ARI, (1+Euclidean ASW)/2 averaged. Equal donor weights then mean paired C-B. Report sign of mean, mixed signs and all seed gains separately, C-A secondary.",
        demo=dict(
            donor=audit["split"]["test"][0],
            seed=42,
            default="first stable cell hash",
            umap="independent Euclidean n_neighbors=15 min_dist=0.1 2D random_state=42, center RMS-scale and orthogonal alignment by ID",
        ),
        diagnostics="First 64 training rows, fixed seed 42 epoch 0. Matched vs one-position cyclic shift. Entropy rank of centered singular values. Validation seed 42 epoch 0.",
        cache="C only, deterministic FP32 frozen clean prefix. Updated EMA last block recomputed each step. Wall time includes validation, training_seconds includes cache and optimization.",
        precision="BF16 autocast training, FP32 clean inference. AdamW betas 0.9/0.999 eps 1e-8. Predictor CPU seed 1000+seed.",
        interpretation="Mean >0 supports directional hypothesis. Both signs indicate inconsistency. Every paired delta >0 indicates all-seed gain. A is a single reference.",
        files={},
    )
    p["files"] = {
        str(f): sha(f)
        for f in [
            *sorted(Path("data").glob("*")),
            *sorted(Path("raw").glob("*")),
            "requirements.txt",
            "common.py",
            "model.py",
            "train.py",
            "prepare.py",
            "lock.py",
            "evaluate.py",
            "logs/load.json",
        ]
    }
    save("protocol.yaml", p)
    save("protocol.json", p)


if __name__ == "__main__":
    lock()
