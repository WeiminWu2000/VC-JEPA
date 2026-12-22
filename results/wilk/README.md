# External test on 13 Wilk PBMC donors

**JEPA improved the matched adapter on 11 of 13 donors.** Average AvgBIO rose from 0.61963 to 0.62594, a gain of 0.00632 (one-sided exact sign p = 0.01123). The strongest reference, a combination of frozen scGPT and PCA with no adapter training, scored 0.63459. The joint superiority test failed (global p = 0.70947).

![AvgBIO differences for 13 donors against every comparison model](donors.svg)

## What the comparison isolates

Both arms trained on 10,000 Hao P4 cells. A residual network receives frozen scGPT features and 50 principal components. Both arms reconstruct masked expression and penalize the size of the correction on clean inputs. JEPA additionally predicts the clean normalized RNA coordinates from masked inputs. At inference the model receives complete RNA and returns a single 50-dimensional unit vector. The [development experiments](../followup/development/README.md) and exports preceded the Wilk download. We committed the [local plan](../../pipeline/wilk/PLAN.md) and scoring code at `41f34dc` before scoring.

| Method | Mean AvgBIO ↑ | JEPA minus method | Donor wins | One-sided p |
|---|---:|---:|---:|---:|
| **Clean penalty + JEPA** | **0.62594** | | | |
| Matched control | 0.61963 | +0.00632 | 11/13 | 0.01123 |
| P4 last-block reconstruction | 0.57542 | +0.05053 | 12/13 | 0.00171 |
| Pilot last-block reconstruction | 0.57651 | +0.04944 | 11/13 | 0.01123 |
| Pilot EMA JEPA | 0.58266 | +0.04329 | 10/13 | 0.04614 |
| Direct adapter control | 0.51838 | +0.10756 | 13/13 | 0.00012 |
| Direct adapter JEPA | 0.62645 | −0.00051 | 6/13 | 0.70947 |
| Kang fusion control | 0.57065 | +0.05530 | 12/13 | 0.00171 |
| Kang fusion JEPA | 0.61963 | +0.00632 | 8/13 | 0.29053 |
| Frozen scGPT | 0.57908 | +0.04687 | 11/13 | 0.01123 |
| PCA, native | 0.63069 | −0.00474 | 7/13 | 0.50000 |
| PCA, shared | 0.44250 | +0.18344 | 13/13 | 0.00012 |
| scFoundation, native | 0.59652 | +0.02942 | 10/13 | 0.04614 |
| scFoundation, shared | 0.57151 | +0.05443 | 13/13 | 0.00012 |
| Frozen scGPT + PCA | 0.63459 | −0.00864 | 6/13 | 0.70947 |

Seeds 17, 42 and 73 gave mean changes of +0.00645, −0.00236 and +0.01486 against the matched control. JEPA won 26 of 39 seed–donor pairs. We averaged the three seeds within each donor before testing. The one-sided test concerns the probability of a donor win. The two-sided p for the matched comparison is 0.02246. Individual p values are unadjusted. The joint test required a positive mean gain and at least 10 donor wins against each of 14 comparators. No secondary comparison was selected for a separate claim.

| Model | NMI | ARI | Scaled silhouette |
|---|---:|---:|---:|
| Matched control | 0.70694 | 0.56411 | 0.58783 |
| Clean penalty + JEPA | 0.70833 | 0.56755 | 0.60195 |
| Native PCA | 0.71430 | 0.59023 | 0.58753 |
| Frozen scGPT + PCA | 0.72403 | 0.59230 | 0.58744 |

Most of the gain over the matched control came from silhouette. Native PCA and the untrained combination achieved higher agreement between the Leiden partitions and annotated classes. A small gap in the observed mean does not demonstrate equivalence.

## Did VC-JEPA beat scFoundation and scGPT?

**Yes on mean Wilk AvgBIO in all three seeds.** Each difference below subtracts the reference score from VC-JEPA. Positive values favor VC-JEPA. These are descriptive diagnostics of the original comparison.

| Reference | Reference AvgBIO | Δ seed 17 | Δ seed 42 | Δ seed 73 | Mean Δ | Donors won |
|---|---:|---:|---:|---:|---:|---:|
| scFoundation, native | 0.59652 | +0.02956 | +0.02131 | +0.03739 | +0.02942 | 10/13 |
| Frozen scGPT | 0.57908 | +0.04700 | +0.03876 | +0.05484 | +0.04687 | 11/13 |

The largest contribution came from ARI. Relative to scFoundation, NMI rose by 0.02013, ARI by 0.06147 and scaled silhouette by 0.00666. Relative to scGPT, the gains were 0.03832, 0.07574 and 0.02654. These differences compare the full pipelines. The matched control isolates the JEPA loss and gives a smaller gain of 0.00632.

After seed averaging, VC-JEPA trailed scFoundation on donors 4, 8 and 10 and scGPT on donors 4 and 6. Removing any one donor left a mean gain of at least 0.02506 over scFoundation and 0.04232 over scGPT. The comparisons reuse the original Wilk evaluation. No checkpoint or threshold was changed.

## Input audit and limits

The [Wilk paper](https://www.nature.com/articles/s41591-020-0944-y) describes 44,721 cells from seven patients and six healthy donors. The [CELLxGENE release used here](https://asap.epfl.ch/external_catalog_candidates/1299) contains 41,305 cells across 14 samples. We kept both samples of C1 together, yielding 13 donor units. The study and this processed release have different row counts. We do not infer the reason for that difference.

The normalized X matrix and the metadata field n_counts do not give raw library totals. We used nonnegative integer raw/X values, combined the two GOLGA8M columns and checked that all row sums were preserved. We excluded 82 cells with fewer than 100 expressed scGPT genes. The same deterministic cap of 2,000 cells per donor left 25,020 cells with no missing cell_type_coarse annotations. We used the supplied broad annotations unchanged. This differs from the reference labels in Hao and Kang. Public checkpoint overlap is unknown.

The native projection matched 1,713 of 2,000 Hao PCA genes and the sampled-gene projection matched 1,922. The latter uses only the genes sampled for scGPT in each cell. Neither projection was refitted on Wilk. The primary model and all comparators used identical donor subsets. We scored each donor separately with the original normalized 15-neighbor graph and Leiden resolution 1.0, seed 42. We did not combine p values or rankings across cohorts.

[All 429 scores](scores.csv) · [Per-donor contrasts](summary.json) · [Selection audit](audit.json) · [Annotation coverage](eligibility.json) · [Frozen inputs](lock.json)

## Reproduce

Verify the result from the repository root with Python 3.10 or later.

```bash
python pipeline/wilk/check.py results/wilk
python results/wilk/plot.py
python results/wilk/diagnose.py
```

To recompute the embeddings, reproduce the [Hao follow-up](../followup/README.md), then run the [direct adapter and clean-penalty training and exports](../followup/development/README.md). Keep the pinned scGPT and scFoundation dependencies. Run `bash pipeline/wilk/run.sh` from the repository root. The runner downloads the [pinned H5AD](https://datasets.cellxgene.cziscience.com/b99d7006-3c5f-4c80-bbd9-3bd4b842b782.h5ad), computes all comparisons, locks the inputs before evaluation and checks the score tables. Fresh results go under pipeline/wilk/results.


### Replay the two foundation model comparisons

The default diagnostic checks the archived contrasts and displays the selected ARI comparison. A replay of all 65 model–donor scores matched the published metrics within 0.000001. For a cache-independent check of the scoring step, use the original frozen input files and the project Python environment. Set the argument to the pipeline directory containing the original Wilk cache and exported adapters. The command checks file hashes, donor assignment, cell order and scFoundation input lengths. It reloads all three VC-JEPA adapters, reuses the frozen backbone embeddings, rebuilds 65 graphs and checks each score within 0.000001. It never reads cached per-donor metric files. The original binary artifacts are not included in Git.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python results/wilk/diagnose.py --replay pipeline
```
