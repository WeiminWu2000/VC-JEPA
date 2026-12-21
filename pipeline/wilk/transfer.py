"""Apply the frozen Kang pipeline and the clean-penalty adapters to Wilk."""

from common import Path, read, sha, np
from kang import transfer
import torch

D = Path("wilk/cache")


@torch.inference_mode()
def main():
    transfer.D = D
    if not (D / "cls.npz").exists():
        transfer.extract()
    transfer.fuse()
    with np.load(D / "cls.npz") as a:
        cls = torch.tensor(a["A"])
    pcs = torch.tensor(np.load(D / "PCA_native.npy"), dtype=torch.float)
    folder = Path("followup/development/anchored/encoders")
    verification = read(folder / "verification.json")
    output = {}
    for key, record in verification.items():
        p = folder / (key + ".pt")
        assert sha(p) == record["artifact"]
        model = torch.jit.load(str(p), map_location="cpu").eval()
        z = model(cls, pcs)
        assert z.shape == (len(cls), 50)
        torch.testing.assert_close(
            z.norm(dim=1), torch.ones(len(cls)), atol=1.0e-6, rtol=0
        )
        output[key] = z.numpy()
    np.savez(D / "anchored.npz", **output)


if __name__ == "__main__":
    main()
