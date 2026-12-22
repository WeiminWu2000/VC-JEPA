# VC-JEPA

**Can cells find their own kind?** We tested whether predicting a clean cell representation from partially masked RNA improves the cell embeddings learned by [scGPT whole-human](https://github.com/bowang-lab/scGPT).

[Read the blog](blog.md) · [Download the offline demo](https://raw.githubusercontent.com/WeiminWu2000/VC-JEPA/main/demo/index.html) · [Methods and results](REPORT.md) · [Reproduce the pilot](#reproduce-the-pilot)

**Wilk external validation.** On 25,020 cells from 13 donors, the clean-penalty adapter gained 0.00632 AvgBIO with JEPA (11/13 donor wins, one-sided p = 0.01123). VC-JEPA averaged 0.62594 versus 0.59652 for native scFoundation and 0.57908 for frozen scGPT. All three seeds beat both baselines on donor-averaged AvgBIO. Frozen scGPT plus PCA led at 0.63459. [See all 15 models and verify the results](results/wilk/README.md).

**Kang external validation.** On eight Kang PBMC donors, JEPA improved the matched model on 8/8 donors (0.52897 → 0.56042, one-sided p = 0.00391). Shared-input PCA led at 0.59665. [Compare all 13 models](results/kang/README.md).

**Five-donor follow-up.** A revised adapter gained 0.03749 AvgBIO from JEPA (5/5 donors, one-sided p = 0.03125). It trailed native PCA by 0.08383 and lost 0.00710 against its matched control on the original split. [See the separate analysis](results/followup/README.md).

## Does the JEPA objective help?

**Adding JEPA improved held-out AvgBIO by 0.01608 over ordinary continued pretraining.** The paired gain was positive for all three seeds after averaging the two donors equally. Donor 1 changed by −0.00071 on average and donor 2 improved by +0.03287.

| scGPT arm | Donor 1 | Donor 2 | AvgBIO ↑ |
|---|---:|---:|---:|
| A · Original checkpoint | 0.68214 | 0.52890 | 0.60552 |
| B · Continued pretraining (CPT) | 0.68172 | 0.51869 | 0.60021 |
| **C · CPT + JEPA** | **0.68101** | **0.55156** | **0.61628** |

A is one evaluation. B and C average seeds 17, 42 and 73. The paired C−B gains were +0.01811, +0.00759 and +0.02253. The mean C−A gain was +0.01076.

![Paired changes by seed and external reference scores on two donors](results/comparison/evidence.svg)

## How competitive is it?

In an **exploratory follow-up** on the same 4,000 test cells, the adapted model finished within 0.0021 AvgBIO of both native-input references. The ranking against scFoundation reversed between donors.

| Reference | Native input | Restricted to the sampled genes |
|---|---:|---:|
| Frozen scFoundation | 0.61816 | 0.57370 |
| PCA fitted on training donors | 0.61834 | 0.41740 |

The scGPT arms always use up to 600 sampled genes. Each reference applies its own preprocessing and vocabulary. These scores describe two donors and do not establish equivalence or a state-of-the-art ranking. [Comparison plan](pipeline/comparison/plan.md) · [Component scores](results/comparison/scores.csv)

## Explore the cells

Save [demo/index.html](demo/index.html) locally and open it in a browser. The page works offline. Select a point to highlight the same cell and its 15 nearest neighbors under each model. **Reveal cell types** shows how many neighbors share its annotation. Try both donors.

[![Offline comparison of the original, CPT and CPT + JEPA models](demo/figure.png)](demo/index.html)

The default view is the first test donor and seed 42. Cluster colors are local to each panel. Independent UMAPs are aligned by cell ID for display only. Scores and neighbors use the original embedding space.

## Experiment

- **Inputs.** RNA counts from [Hao et al., GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378). We selected 2,000 cells per donor without using labels. All three visits stayed together. Five donors supplied training cells, one supplied validation cells and two supplied test cells.
- **Training.** B and C share the checkpoint, masks, batch order, dropout streams and 780 updates. Both reconstruct 40% masked expression values. C adds a cosine loss against clean teacher CLS with weight 0.2. We updated the last transformer block and expression decoder, plus a training-only predictor for C.
- **Evaluation.** Clean L2-normalized CLS, exact Euclidean 15-neighbor graph, Leiden resolution 1.0 and seed 42. We compute `AvgBIO = (NMI + ARI + (ASW_raw + 1) / 2) / 3` separately per donor using `celltype.l1`.
- **Scope.** C took 1.29× the training time of B on a shared A100. Pretraining overlap is unknown. This pilot tests clean representation quality after adaptation. It does not measure hidden-gene recovery or sequencing-depth robustness.

## Reproduce the pilot

After cloning, check the published numbers with Python 3.10+ and no additional downloads or GPU.

```bash
git clone https://github.com/WeiminWu2000/VC-JEPA.git vc-jepa
cd vc-jepa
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
