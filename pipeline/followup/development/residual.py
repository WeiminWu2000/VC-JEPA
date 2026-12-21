"""Label-free development on P4. No evaluation donor data is loaded."""
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
import adapt
from common import read, save, sha

out = Path('followup/development/runs')
base = adapt.Adapter


class ResidualCell(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def __getitem__(self, index):
        return self.net[index]

    def forward(self, x):
        anchor = F.normalize(x[:, 512:544], dim=1)
        return anchor + 0.5 * F.normalize(self.net(x), dim=1)


class ResidualAdapter(base):
    def __init__(self):
        super().__init__()
        self.cell = ResidualCell(self.cell)


def nearest(q, reference):
    return (F.normalize(q, dim=1) @ F.normalize(reference, dim=1).T).topk(15).indices


def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(2).float().mean().item()


@torch.no_grad()
def diagnostics():
    with np.load(adapt.D / 'fit_teacher.npz') as f:
        centers = f['cls'], f['rna']
    clean, _ = adapt.load_view('fit', 'clean', centers)
    assert len(clean) == 11000
    truth = nearest(clean[10000:, 512:], clean[:10000, 512:])
    rows = {}
    for seed in adapt.SEEDS:
        view, _ = adapt.load_view('fit', f'{seed}_4', centers)
        masked = view[10000:]
        rows[f'PCA{seed}'] = dict(masked=overlap(truth, nearest(masked[:, 512:], clean[:10000, 512:])))
        for family, cls, dest in [('diffusion', base, Path('followup/runs')), ('residual', ResidualAdapter, out)]:
            for arm in 'BC':
                name = f'{arm}{seed}'
                model = cls().eval()
                path = dest / 'fit' / (name + '.pt')
                assert sha(path) == read(path.with_suffix('.json'))['sha']
                model.cell.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                ref = model(clean[:10000])
                rows[family + name] = dict(clean=overlap(truth, nearest(model(clean[10000:]), ref)),
                                            masked=overlap(truth, nearest(model(masked), ref)))
    save(out / 'diagnostics.json', rows)
    for method in ['PCA','diffusionB','diffusionC','residualB','residualC']:
        group = [rows[f'{method}{s}'] for s in adapt.SEEDS]
        print(method, {k:float(np.mean([v[k] for v in group])) for k in group[0]})


if __name__ == '__main__':
    torch.set_num_threads(3)
    adapt.Adapter = ResidualAdapter
    adapt.OUT = out
    adapt.train('fit')
    diagnostics()
