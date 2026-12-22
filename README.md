# VC-JEPA

**Can cells find their own kind?** We tested whether predicting a clean cell representation from partially masked RNA improves the cell embeddings learned by [scGPT whole-human](https://github.com/bowang-lab/scGPT).

[Read the blog](blog.md) · [Download the offline demo](https://raw.githubusercontent.com/WeiminWu2000/VC-JEPA/main/demo/index.html) · [Methods and results](REPORT.md) · [Reproduce the pilot](#reproduce-the-pilot)

## Cell-type clustering on Wilk PBMC

**VC-JEPA achieved higher adjusted Rand index (ARI) than both scFoundation and scGPT** on 25,020 cells from 13 donors in the [Wilk cohort](https://www.nature.com/articles/s41591-020-0944-y).

| Model | ARI ↑ |
|---|---:|
| **VC-JEPA** | 0.56755 |
| scFoundation | 0.50607 |
| scGPT | 0.49181 |

ARI measures how closely the clusters agree with annotated cell types, accounting for chance. We averaged three VC-JEPA seeds within each donor, then gave every donor equal weight. Both reference models used frozen checkpoints. This selected comparison uses native-input scFoundation and the original scGPT checkpoint.

[Full Wilk evaluation](results/wilk/README.md) · [Source scores](results/wilk/scores.csv) · [Training and export](results/followup/development/README.md)

## Explore the Hao pilot

Save [demo/index.html](demo/index.html) locally and open it in a browser. The page works offline. Select a point to highlight the same cell and its 15 nearest neighbors under each model. **Reveal cell types** shows how many neighbors share its annotation. Try both donors.

[![Offline comparison of the original, CPT and CPT + JEPA models](demo/figure.png)](demo/index.html)

The default view is the first test donor and seed 42. Cluster colors are local to each panel. Independent UMAPs are aligned by cell ID for display only. Scores and neighbors use the original embedding space.

## Hao pilot design

- **Inputs.** RNA counts from [Hao et al., GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378). We selected 2,000 cells per donor without using labels. All three visits stayed together. Five donors supplied training cells, one supplied validation cells and two supplied test cells.
- **Training.** B and C share the checkpoint, masks, batch order, dropout streams and 780 updates. Both reconstruct 40% masked expression values. C adds a cosine loss against clean teacher CLS with weight 0.2. We updated the last transformer block and expression decoder, plus a training-only predictor for C.
- **Evaluation.** Clean L2-normalized CLS, exact Euclidean 15-neighbor graph, Leiden resolution 1.0 and seed 42. We report ARI separately per donor against `celltype.l1`.
- **Scope.** C took 1.29× the training time of B on a shared A100. Pretraining overlap is unknown. This pilot tests clean representation quality after adaptation. It does not measure hidden-gene recovery or sequencing-depth robustness.

## Reproduce the pilot

After cloning, print the Wilk comparison and verify the pilot with Python 3.10+ and no additional downloads or GPU.

```bash
git clone https://github.com/WeiminWu2000/VC-JEPA.git vc-jepa
cd vc-jepa
python pipeline/ari.py
python check_results.py
```

For training, use Linux, Python 3.10, a BF16-capable NVIDIA GPU and a CUDA 11.8-compatible driver. The largest measured allocation was 12.16 GiB. The smoke and full commands download the RNA release, pretrained weights and pinned scGPT code. Playwright needs Chromium and its system libraries for the offline checks.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r pipeline/comparison/requirements.txt
.venv/bin/python -m playwright install --with-deps chromium
bash run.sh smoke
bash run.sh full
bash run.sh compare
```

Use `CUDA_VISIBLE_DEVICES` to select an assigned GPU. The optional `compare` stage downloads scFoundation. You can also run `data`, `train`, `eval` and `render` in order. Rerunning `full` resumes from completed epochs and reuses finished stages. Run one writer at a time.

| Path | Contents |
|---|---|
| [pipeline/](pipeline/) | Preprocessing, checkpoint loading, training, evaluation, rendering and tests |
| [results/protocol.json](results/protocol.json) | Local protocol lock, split, hashes and trainable parameters |
| [results/report_metrics.csv](results/report_metrics.csv) | Per-donor scores, timing, peak allocated bytes and checkpoint hashes |
| [results/training/](results/training/) | Epoch diagnostics and run metadata |
| [results/comparison/](results/comparison/) | External references and source digests |
| [REPORT.md](REPORT.md) | Full score tables, methods and limitations |

Published results stay separate from reruns. New files appear under `pipeline/`, including `data/`, `runs/`, `demo/` and `comparison/cache/`. The final block in each run overlays the frozen base for inference. Raw counts, original cell IDs, full embeddings and model weights stay out of Git.

## Credits

This independent adaptation draws on [Cell-JEPA](https://arxiv.org/abs/2602.02093) and the paired design in [Genome-JEPA](https://weiminwu2000.github.io/blog/genome-jepa.html). The cohort, optimization and clustering protocol differ from the original paper.

RNA data from Hao et al. via [Andrew J. Ashford’s UniVI release](https://doi.org/10.5281/zenodo.22883697), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered, sampled and projected the data. The demo includes pseudonymous display IDs, annotations, neighbors and coordinates. External [scGPT weights](https://huggingface.co/wanglab/scGPT-human), [scFoundation code](https://github.com/biomap-research/scFoundation) and [weights](https://huggingface.co/genbio-ai/scFoundation) retain their respective terms.
