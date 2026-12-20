import ast, copy
from typing import Optional, Dict
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from common import read, sha, Path

# Use the released modules without importing training, flash-attn or torchtext.
src = Path("source/scGPT-main/scgpt/model/model.py")
assert sha(src) == "4ae77618cc6f12a7d1f6d946fee3f7bd5c56f3e9e103073394a590ceba5a35ed"


def released():
    tree = ast.parse(src.read_text())
    tree.body = [
        c
        for c in tree.body
        if isinstance(c, ast.ClassDef)
        and c.name in ("GeneEncoder", "ContinuousValueEncoder", "ExprDecoder")
    ]
    ns = dict(nn=nn, torch=torch, Tensor=Tensor, Optional=Optional, Dict=Dict)
    exec(compile(tree, str(src), "exec"), ns)
    return ns


modules = released()
cfg = read("raw/args.json")
vocab = read("raw/vocab.json")
PAD = vocab["<pad>"]
CLS = vocab["<cls>"]
assert (cfg["n_bins"], cfg["mask_value"], cfg["pad_value"], cfg["input_emb_style"]) == (
    51,
    -1,
    -2,
    "continuous",
)
torch.backends.mha.set_fastpath_enabled(False)


class Online(nn.Module):
    def __init__(self):
        super().__init__()
        d = cfg["embsize"]
        self.encoder = modules["GeneEncoder"](len(vocab), d, PAD)
        self.value_encoder = modules["ContinuousValueEncoder"](d, cfg["dropout"])
        layer = nn.TransformerEncoderLayer(
            d, cfg["nheads"], cfg["d_hid"], cfg["dropout"], batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, cfg["nlayers"], enable_nested_tensor=False
        )
        self.decoder = modules["ExprDecoder"](d)
        w = torch.load("raw/best_model.pt", map_location="cpu", weights_only=True)
        w = {k.replace("Wqkv.", "in_proj_"): v for k, v in w.items()}
        bad = self.load_state_dict(w, strict=False)
        self.audit = dict(
            missing=bad.missing_keys,
            unexpected=bad.unexpected_keys,
            loaded={k: list(v.shape) for k, v in self.state_dict().items()},
            final_norm=None,
        )
        assert not bad.missing_keys and all(
            k.startswith(("mvc_decoder.", "flag_encoder.", "cls_decoder."))
            for k in bad.unexpected_keys
        ), bad
        self.eval().requires_grad_(False)
        self.last.requires_grad_(True)
        self.decoder.requires_grad_(True)

    @property
    def last(self):
        return self.transformer_encoder.layers[-1]

    @torch.no_grad()
    def prefix(self, g, y, pad):
        h = self.encoder(g) + self.value_encoder(y.float())
        for layer in self.transformer_encoder.layers[:-1]:
            h = layer(h, src_key_padding_mask=pad)
        return h

    def clean(self, g, y, pad):
        return F.normalize(
            self.last(self.prefix(g, y, pad), src_key_padding_mask=pad)[:, 0].float(),
            dim=-1,
        )


def make_pair(arm, seed):
    torch.manual_seed(seed)
    model = Online().cuda()
    model.last.train()
    model.decoder.train()
    teacher = predictor = None
    if arm == "C":
        teacher = copy.deepcopy(model.last).requires_grad_(False).eval()
        with torch.random.fork_rng(devices=[0]):
            torch.random.default_generator.manual_seed(seed + 1000)
            predictor = nn.Sequential(
                nn.Linear(512, 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 512)
            ).cuda()
    return model, teacher, predictor


@torch.no_grad()
def ema(teacher, student):
    for t, s in zip(teacher.parameters(), student.parameters(), strict=True):
        t.mul_(0.99).add_(s, alpha=0.01)


def expression(pred, y, m):
    assert pred.shape == m.shape == y.shape
    return (((pred.float() - y) / 50).square() * m).sum(1).div(m.sum(1)).mean()


def auxiliary(p, z):
    return (1 - F.cosine_similarity(p.float(), z.detach().float(), dim=-1)).mean()
