from common import np, sha, read, Path
from model import Online, PAD, torch
from sklearn.preprocessing import normalize
import copy

D = Path("kang/cache")
seeds = (17, 42, 73)


@torch.inference_mode()
def extract():
    assert (
        sha("raw/best_model.pt") == read("protocol.json")["files"]["raw/best_model.pt"]
    )
    net = Online().cuda().eval()
    heads = {"A": net.last}
    for label, root, arm in [
        ("original_B", "followup/original/runs", "B"),
        ("pilot_B", "runs", "B"),
        ("pilot_C", "runs", "C"),
    ]:
        for seed in seeds:
            folder = Path(root) / f"{arm}{seed}"
            assert (
                sha(folder / "last.pt") == read(folder / "run.json")["checkpoint_hash"]
            )
            layer = copy.deepcopy(net.last)
            layer.load_state_dict(
                torch.load(folder / "last.pt", weights_only=True, map_location="cuda")
            )
            heads[label + str(seed)] = layer.eval()
    with np.load(D / "tokens.npz") as t:
        g = torch.tensor(t["genes"], dtype=torch.long, device="cuda")
        v = torch.tensor(t["values"], dtype=torch.float, device="cuda")
        ids = t["ids"]
    rows = []
    for i in range(0, len(g), 16):
        a, b = g[i : i + 16], v[i : i + 16]
        mask = a.eq(PAD)
        prefix = net.prefix(a, b, mask)
        result = torch.stack(
            [
                torch.nn.functional.normalize(
                    layer(prefix, src_key_padding_mask=mask)[:, 0].float(), dim=1
                )
                for layer in heads.values()
            ],
            dim=1,
        )
        if i == 0:
            torch.testing.assert_close(result[:, 0], net.clean(a, b, mask))
        rows.append(result.cpu().numpy())
        if i % 1024 == 0:
            print(i, flush=True)
    x = np.concatenate(rows)
    np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1, atol=1.0e-5)
    np.savez(D / "cls.npz", ids=ids, **{name: x[:, i] for i, name in enumerate(heads)})


@torch.inference_mode()
def fuse():
    folder = Path("followup/development/denoise/encoders")
    verification = read(folder / "verification.json")
    pcs = np.load(D / "PCA_native.npy")
    with np.load(D / "cls.npz") as f:
        assert np.array_equal(f["ids"], np.load(D / "tokens.npz")["ids"])
        cls = f["A"].copy()
    centered = normalize(
        cls - np.load("followup/cache/fit_cls_clean.npz")["x"][:10000].mean(0)
    )

    def concat(z):
        return normalize(np.hstack([centered, normalize(z)]))

    output = {"untrained": concat(pcs)}
    for arm in "BC":
        for seed in seeds:
            key = f"{arm}{seed}"
            p = folder / (key + ".pt")
            assert sha(p) == verification[key]["artifact"]
            model = torch.jit.load(str(p), map_location="cpu").eval()
            z = model(torch.tensor(cls), torch.tensor(pcs, dtype=torch.float)).numpy()
            output["direct_" + key] = z
            output[key] = concat(z)
    np.savez(D / "fused.npz", **output)


if __name__ == "__main__":
    if not (D / "cls.npz").exists():
        extract()
    fuse()
