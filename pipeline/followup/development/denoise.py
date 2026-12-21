"""Predict all 50 clean RNA coordinates. Uses only P4 train and unlabeled dev rows."""
from residual import nearest, overlap
from common import save, np, Path, sha
from adapt import get_tokens, load_view, target_stats, signature, SEEDS, D
import torch
from torch import nn
from torch.nn import functional as F

out = Path("followup/development/denoise")
device = "cuda"


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(562, 256), nn.LayerNorm(256), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(256, 50))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.head = nn.Embedding(60697, 51)
        nn.init.normal_(self.head.weight, std=.01)

    def forward(self, x):
        return F.normalize(F.normalize(x[:, 512:], dim=1) + self.net(x), dim=1)


def run():
    out.mkdir(exist_ok=True, parents=True)
    g, y, _, n = get_tokens("fit")
    with np.load(D / "fit_teacher.npz") as data:
        centers = data["cls"], data["rna"]
    clean = load_view("fit", "clean", centers)[0].to(device)
    assert len(clean) == 11000
    target = F.normalize(clean[:10000, 512:], dim=1).detach()
    ref = nearest(clean[10000:,512:], target)
    bias = torch.tensor(target_stats(g[:10000], y[:10000]), device=device)
    genes = torch.tensor(g[:10000], dtype=torch.long, device=device)
    values = torch.tensor(y[:10000], dtype=torch.float, device=device)/50.
    results = {}
    for seed in SEEDS:
        views = []
        for epoch in range(5):
            x,m = load_view('fit', f'{seed}_{epoch}', centers)
            assert np.array_equal(m.sum(1).numpy(), n*2//5)
            with np.load(f"followup/original/data/plan_{seed}_{epoch}.npz") as plan:
                assert np.array_equal(np.packbits(m[:10000].numpy(),axis=1),plan['mask'])
                views.append((x.to(device),m[:10000].to(device),torch.tensor(plan['order'][:9984],device=device)))
        for arm in "BC":
            torch.manual_seed(seed)
            model = Student().to(device)
            model.head.weight.data[:,50].copy_(bias)
            init = signature(model)
            opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
            for epoch,(x,m,order) in enumerate(views):
                model.train()
                for step,ix in enumerate(order.split(64)):
                    h = model(x[ix])
                    mask = m[ix]
                    r,c = torch.where(mask)
                    w = model.head(genes[ix[r],c])
                    err = (w[:,:50]*h[r]).sum(1)+w[:,50]-values[ix[r],c]
                    rec = (err.square()/mask.sum(1)[r]).sum()/64
                    loss = rec
                    if arm == "C":
                        j = 1-(h*target[ix]).sum(1).mean()
                        if step == 0:
                            assert torch.autograd.grad(j,model.net[-1].weight,retain_graph=True)[0].norm()>0
                        loss = loss+.2*j
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    opt.step()
                opt.param_groups[0]['lr'] *= .9
            model.eval()
            key = arm+str(seed)
            path = out / (key+'.pt')
            torch.save(model.net.state_dict(),path)
            with torch.no_grad():
                bank = model(clean[:10000])
                query = model(x[10000:])
                scores = dict(clean=overlap(ref,nearest(model(clean[10000:]),bank)),
                              masked=overlap(ref,nearest(query,bank)),
                              cosine=float((query*F.normalize(clean[10000:,512:],dim=1)).sum(1).mean()),
                              initial=init,sha=sha(path),steps=780)
                results[key]=scores
                print(key,scores,flush=True)
        assert results['B'+str(seed)]['initial']==results['C'+str(seed)]['initial']
    save(out/'diagnostics.json',results)


if __name__=="__main__":
    run()
