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
