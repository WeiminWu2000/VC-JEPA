"""Independent single-cell checks against the upstream gather and pooling path."""

import ast
import torch
from encode import cache, load_model, model_dir, counts, sparse, np, csv, sha, refs
from common import read


def main():
    for file, h in refs.items():
        assert sha(file) == h
    upstream = ast.parse((model_dir / "load.py").read_text())
    upstream.body = [
        fn
        for fn in upstream.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "gatherData"
    ]
    ns = dict(torch=torch)
    exec(compile(upstream, "load.py", "exec"), ns)
    gather = ns["gatherData"]
    m = load_model()
    genes = {g: i for i, g in enumerate(counts())}
    with open(model_dir / "OS_scRNA_gene_index.19264.tsv") as f:
        idx = np.array(
            [genes.get(r["gene_name"], -1) for r in csv.DictReader(f, delimiter="\t")]
        )
    for view in ["shared", "native"]:
        x = sparse.load_npz(cache / f"{view}.npz")[10000:]
        got = np.load(cache / f"scFoundation_{view}.npz")["x"]
        with torch.inference_mode():
            for i in [0, 1999, 2000, 3999]:
                row = x[i].toarray().ravel()[idx].astype(float)
                row[idx < 0] = 0
                full = torch.tensor(
                    np.r_[np.log1p(row / row.sum() * 10000), 4.0, np.log10(row.sum())],
                    device="cuda",
                )[None, :]
                selected = full > 0
                val, pad = gather(full, selected, 103)
                pos, _ = gather(
                    torch.arange(19266, device="cuda")[None, :], selected, 103
                )
                h = m.encoder(
                    m.token_emb(val.unsqueeze(-1).float()) + m.pos_emb(pos), pad
                )
                emb = torch.cat(
                    [h[:, -1], h[:, -2], h[:, :-2].max(1).values, h[:, :-2].mean(1)], 1
                )
                sim = float(
                    torch.nn.functional.cosine_similarity(
                        emb, torch.tensor(got[i], device="cuda")[None, :]
                    )
                )
                print(view, i, sim)
                assert sim > 0.999999
    r = read("comparison/results.json")
    for k, values in r["donors"].items():
        assert (
            abs(np.mean([v["AvgBIO"] for v in values]) - r["means"][k]["AvgBIO"])
            < 1e-12
        )
        assert (
            abs(
                r["means"]["C"]["AvgBIO"]
                - r["means"][k]["AvgBIO"]
                - r["delta_C_minus_reference"].get(k, [0])[-1]
            )
            < 1e-12
        )


if __name__ == "__main__":
    main()
