# Does predicting a clean neighborhood improve clustering?

**Adding JEPA improved the matched adapter on all five held-out donors. Native PCA and scFoundation still scored higher on every donor.** The two comparisons answer different questions. One isolates the additional loss. The other compares whole pipelines.

We trained on 10,000 RNA profiles from P4 and evaluated 2,000 new cells each from P5, P3, P8, P7 and P2. We excluded all 16,000 pilot cells from evaluation. The pilot used other cells from some of these donors during development. Both studies use Hao PBMC, so this is a within-cohort follow-up.

The [revised model](../../pipeline/followup/method.md) uses a frozen scGPT encoder and RNA principal components. Both arms reconstruct masked expression. JEPA also predicts the cell's position in a diffusion map built from clean training cells. All preprocessing, training and checkpoint selection were label-free. We fixed the [analysis plan](../../pipeline/followup/analysis_plan.md) and [file hashes](fixed.json) locally before joining evaluation labels.

## Five held-out donors

![Each donor gained against the matched control and lost against native PCA and native scFoundation](donors.svg)

| Method | AvgBIO ↑ | JEPA minus method | JEPA wins | One-sided p |
|---|---:|---:|---:|---:|
| **Adapter + JEPA** | **0.54533** | | | |
| Matched adapter | 0.50784 | +0.03749 | 5/5 | 0.03125 |
| Original reconstruction training | 0.59274 | −0.04740 | 0/5 | 1 |
| Frozen scGPT | 0.59696 | −0.05163 | 1/5 | 0.96875 |
| PCA, native | 0.62916 | −0.08383 | 0/5 | 1 |
| PCA, shared | 0.42127 | +0.12406 | 5/5 | 0.03125 |
| scFoundation, native | 0.62503 | −0.07970 | 0/5 | 1 |
| scFoundation, shared | 0.58313 | −0.03780 | 0/5 | 1 |

The paired gains over the matched adapter were +0.03227, +0.02590, +0.06680, +0.02513 and +0.03737 in donor order. We averaged seeds 17, 42 and 73 within each donor before the exact sign test. Fourteen of 15 individual pairs improved. With five donors, the smallest possible one-sided p is 0.03125 and the two-sided value for five wins is 0.0625. The prespecified test of superiority over every comparator failed (global p = 1).

The largest deficit against native PCA was in adjusted Rand index (0.35907 vs 0.54844). JEPA scored higher on scaled silhouette (0.64435 vs 0.62353). Tighter class groupings on this measure did not guarantee that Leiden clusters matched the annotated classes.

## Original two-donor split

Retraining the adapter on the pilot split gave 0.52121 with JEPA and 0.52832 without it. The donor differences were +0.00904 and −0.02325. The pilot's original last-block JEPA model scored 0.61628 on that split. We keep the two-donor results descriptive and separate from the five-donor test.

[Five-donor scores](fit/scores.csv) · [Full contrasts](fit/summary.json) · [Two-donor scores](train/scores.csv) · [Two-donor contrasts](train/summary.json)

## Verify and reproduce

From the repository root, run the standalone check with Python 3.10 or later.

```bash
python pipeline/followup/reporting/check.py results/followup
```

For full training, first reproduce the pilot and comparison using the [repository instructions](../../README.md). Use the same environment for both stages. From the repository root in a fresh checkout, run the following commands.

```bash
set -e
cd pipeline
ln -s ../.venv .venv
export PYTHONPATH="$PWD:$PWD/followup"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for stage in prepare original external features train verify
do
  bash followup/run.sh "$stage"
done
.venv/bin/python followup/reporting/resume.py
.venv/bin/python followup/reporting/check.py
```

The original evaluator wrote the donor scores and then failed to serialize a NumPy boolean. The reporting wrapper converts that value to a Python boolean and runs the locked evaluator. It verifies the existing file hashes on resume. Reproductions write to pipeline/followup/results, separate from the published score tables.

[Subsequent label-free development on P4](development/README.md)
