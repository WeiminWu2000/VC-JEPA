# Does the JEPA gain transfer to another cohort?

**Yes for the matched comparison.** On 14,047 Kang PBMC profiles from eight donors, adding latent prediction improved AvgBIO from 0.52897 to 0.56042. Every donor improved after averaging the three seeds. The strongest reference, shared-input PCA, scored 0.59665. The test of superiority over every reference failed.

![All twelve paired comparisons across eight donors](donors.svg)

## What changed

We trained a residual adapter on 10,000 Hao P4 cells. Both arms reconstruct masked expression using frozen scGPT features and 50 training-fitted principal components. The JEPA arm also predicts the clean cell's normalized PC coordinates. At inference we concatenate the normalized adapter output with a unit-length frozen scGPT CLS vector centered using the P4 training mean. Both branches have equal weight in both arms. The [Hao development checks](../followup/development/README.md) motivated retaining the frozen branch. The standalone JEPA adapter scored 0.00110 higher than this fusion on Kang. We kept the planned fusion as primary.

The [local plan](../../pipeline/kang/PLAN.md) and code were committed at `a865b00` before calculating model scores. An inspection of the legacy H5AD schema printed records containing coded annotations. No annotation was used to fit, select or tune models. The analysis was not formally registered.

## External comparison

| Model | Mean AvgBIO ↑ | JEPA minus model | Wins | One-sided p |
|---|---:|---:|---:|---:|
| **Primary JEPA fusion** | **0.56042** | | | |
| Matched reconstruction fusion | 0.52897 | +0.03145 | 8/8 | 0.00391 |
| Last-block reconstruction, P4 | 0.54534 | +0.01508 | 5/8 | 0.36328 |
| Last-block reconstruction, pilot | 0.54194 | +0.01848 | 6/8 | 0.14453 |
| EMA JEPA, pilot | 0.55125 | +0.00917 | 5/8 | 0.36328 |
| Standalone reconstruction adapter | 0.47832 | +0.08210 | 8/8 | 0.00391 |
| Standalone JEPA adapter | 0.56152 | −0.00110 | 3/8 | 0.85547 |
| Frozen scGPT | 0.54830 | +0.01212 | 5/8 | 0.36328 |
| PCA, native | 0.59059 | −0.03017 | 3/8 | 0.85547 |
| PCA, shared | 0.59665 | −0.03623 | 2/8 | 0.96484 |
| scFoundation, native | 0.54185 | +0.01857 | 7/8 | 0.03516 |
| scFoundation, shared | 0.54040 | +0.02002 | 7/8 | 0.03516 |
| Untrained PCA and centered CLS fusion | 0.57951 | −0.01909 | 2/8 | 0.96484 |

For seeds 17, 42 and 73, the mean gains over the matched control were +0.02743, +0.04286 and +0.02405. The model improved on 22 of 24 individual pairs. Each donor counts once in the exact sign test. Eight wins yield a one-sided p of 1/256 and a two-sided p of 2/256. The all-reference test requires positive mean differences and one-sided p below 0.05 for every comparison. Its global p was 0.96484. Individual p values are unadjusted. The two scFoundation results are descriptive given the failure of the joint test.

| Model | NMI | Adjusted Rand index | Scaled silhouette |
|---|---:|---:|---:|
| Matched reconstruction fusion | 0.64002 | 0.39171 | 0.55519 |
| Primary JEPA fusion | 0.67153 | 0.43126 | 0.57847 |
| Shared PCA | 0.69929 | 0.54883 | 0.54183 |

JEPA improved all three components against its control. The largest deficit against shared PCA was the adjusted Rand index. JEPA yielded 11.21 Leiden clusters on average and shared PCA yielded 6.00. The resolution remained fixed at 1 for every model.

## Cohort and limits

The [Kang study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) provides control and stimulated PBMCs. We verified integer counts and all 24,673 library totals in the [processed H5AD](https://ndownloader.figshare.com/files/34464122). We excluded 97 cells with fewer than 100 expressed scGPT genes, then took up to 2,000 cells per donor in fixed hash order. Both conditions stayed together. All selected cells had a supplied cell_type code. We used the codes without merging. This annotation scheme differs from Hao, so the two studies remain separate.

No Kang cells contributed to fitting. We matched gene symbols exactly, zero-filled missing Hao columns, normalized mapped counts and applied the original P4 projection. Kang contained 1,541 of 2,000 native and 1,748 of 2,000 shared PCA genes. Shared inputs restrict each cell to its sampled scGPT genes. Native inputs use each pipeline's full available vocabulary. The pilot checkpoints used a different Hao training split. Public checkpoint pretraining overlap is unknown.

[Per-run scores](scores.csv) · [Paired effects](summary.json) · [Input audit](audit.json) · [File hashes](lock.json)

## Reproduce

From the repository root, verify all 216 metric rows and 12 comparisons with Python 3.10 or later.

```bash
python pipeline/kang/check.py results/kang
python results/kang/plot.py
```

For inference, first reproduce the [Hao follow-up](../followup/README.md) and run the [direct adapter training and export](../followup/development/README.md). Keep the downloaded scGPT and scFoundation sources and weights. Run the following from the repository root using the same environment.

```bash
bash pipeline/kang/run.sh
```

The runner downloads the pinned input, prepares the two gene views, encodes the cohort and checks the results. Use a fresh cache for a new experiment. Scoring resumes only when the locked hashes match. Outputs go under pipeline/kang/results.
