# Can a masked cell recover the neighbors of its clean RNA profile?

These exploratory runs took place after the five-donor analysis. They use only P4. For each of 1,000 development cells, the reference set contains the 15 nearest of 10,000 training cells in clean, normalized 50-dimensional PCA space. Each model retrieves 15 clean training cells using its own representation of the masked query. We report the mean fraction shared with the reference set, averaging the final epoch masks for seeds 17, 42 and 73.

| Model | Reconstruction alone | Reconstruction + JEPA |
|---|---:|---:|
| Diffusion target, original adapter | 3.92% | 5.74% |
| Diffusion target, 32-PC residual | 14.35% | 10.96% |
| Direct 50-PC prediction, full residual | 7.53% | 18.36% |

Masked PCA recovered 18.22%. The direct model gained 0.14 percentage points over that reference. This diagnostic explicitly favors recovery of PCA geometry. It supplies no new cell-type scores, independent donors or significance test.

The 32-PC variant adds a normalized shortcut from the first 32 PCs to half the normalized adapter output. The direct model adds a zero-initialized learned correction to all 50 unit-normalized PCs. A 256-unit hidden layer receives the same scGPT and RNA features. Both direct arms use AdamW at 0.0005, 0.9 decay per epoch, dropout 0.1, clipping at 1 and 780 updates. The JEPA arm adds 0.2 times the cosine distance to the clean training PCA representation using an identity predictor. Architecture and learning rate change across rows, so only within-row comparisons isolate the loss.

[Diffusion and residual diagnostics](residual.json) · [Direct prediction diagnostics](denoise.json)

Run from pipeline after the [follow-up](../README.md) with the same environment variables.

```bash
.venv/bin/python followup/development/residual.py
.venv/bin/python followup/development/denoise.py
```

## Does weighting the most repeatable coordinates help?

We estimated each principal component's correlation across two training masks (17 and 42, epoch zero) on 10,000 fitting cells. The weighted model multiplies the clean target by these [50 correlations](weights.json), clips the weights to [0, 1] and normalizes the result. The student, update schedule and matched reconstruction control stay fixed. The [weighted runs](repeatable.json) recovered 14.68% of the clean PCA neighbors, below the direct model's 18.36%.

We also compared two measurements that do not define success by agreement with PCA. Each seed uses its last epoch mask on the same 1,000 P4 development cells. Stability measures the adjusted Rand index between clean and masked Leiden partitions. The two graphs are built independently. The expression probe uses the 15 closest clean training cells to estimate each masked bin divided by 50. It averages available observations with one extra observation at the training gene prior. MSE averages masked positions within a cell, then cells and seeds. The prior alone achieved 0.056058 MSE, better than every neighbor estimate.

| Representation | Stability ↑ | Masked MSE ↓ |
|---|---:|---:|
| Centered PCA | 0.5311 | 0.062330 |
| Correlation-weighted PCA | 0.5902 | 0.062390 |
| Centered frozen scGPT | 0.7224 | 0.065981 |
| Reconstruction | 0.5935 | 0.061523 |
| Direct JEPA | 0.6887 | 0.062003 |
| Weighted JEPA | 0.6549 | 0.062202 |

Direct JEPA was more stable than reconstruction in each seed. It had higher prediction error. Stability can reward persistent mistakes, so this check cannot establish better agreement with cell types. These are development measurements from one donor. The [per-seed records](probe.json) include the number of clusters under each mask.

## Export and verification

After direct training, run the following commands in the same environment.

```bash
.venv/bin/python followup/development/denoise.py --weighted
.venv/bin/python followup/development/probe.py
.venv/bin/python followup/development/export.py
```

The export writes six TorchScript adapters to followup/development/denoise/encoders. Each expects frozen 512-dimensional normalized scGPT CLS and 50 unnormalized PCA scores projected using the original P4 training transform. It returns 50 unit-normalized coordinates. The upstream scGPT and PCA transforms are separate dependencies. No decoder or teacher is needed. [Reload checks](verification.json) cover all 1,000 development cells per adapter and a single-cell call. Maximum absolute deviation from the training implementation was below 0.0000002.
