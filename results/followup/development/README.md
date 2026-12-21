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

## Can the adapter preserve clean neighborhoods while correcting masked inputs?

After the Kang analysis, we trained two further matched variants on the same 10,000 Hao P4 cells. Neither run reads Kang inputs, test donors or annotations. We kept the same masks, seed pairs, optimizer, 780 updates and reconstruction loss. Each pair shares an initial parameter hash and finishes with matching CUDA random states.

* **Bounded correction** removes the component of the learned residual parallel to the unit PC vector. The remaining vector $u$ becomes $u/\sqrt{1+25\|u\|^2}$. This caps the correction norm at 0.2. We checked the cosine bound on all clean inputs and all masked development views.
* **Clean input penalty** uses the original unrestricted residual. Both arms add 0.2 times the mean squared norm of the correction on the corresponding clean training input, with dropout active. This encourages the model to keep complete inputs close to PCA. Only the JEPA arm also predicts the clean unit PC vector from the masked view.

Here the same 1,000 development cells are masked five ways per seed. Recovery is the fraction of the clean PCA reference's 15 nearest training cells retrieved by each representation. Clean–masked ARI compares Leiden partitions before and after masking. Mask–mask ARI averages all ten pairs of masked partitions per seed. No column uses annotated cell types.

| Representation | Clean recovery | Masked recovery | Clean–masked ARI | Mask–mask ARI |
|---|---:|---:|---:|---:|
| PCA | 100.00% | 18.47% | 0.5391 | 0.9110 |
| Centered scGPT | 5.47% | 1.92% | 0.6885 | 0.6441 |
| Direct control | 12.39% | 7.47% | 0.6201 | 0.6186 |
| Direct JEPA | 36.88% | 18.47% | 0.7113 | 0.6802 |
| Bounded control | 77.07% | 19.87% | 0.5683 | 0.7111 |
| Bounded JEPA | 58.96% | 18.09% | 0.6333 | 0.6276 |
| Clean penalty control | 97.54% | 10.96% | 0.6725 | 0.7044 |
| Clean penalty JEPA | 92.36% | 30.44% | 0.6860 | 0.7093 |

The clean penalty gave JEPA the best masked recovery in all 15 views. The smallest paired gains were 11.10 percentage points over PCA and 18.15 over the matched control. It retained fewer clean neighbors than the matched control. Its clean–masked partition agreement remained below direct JEPA. Matching PCA neighborhoods does not establish better cell-type clustering. All measurements reuse one development donor. A new cohort is needed to test the primary biological endpoint independently.

[Per-mask measurements](robustness.json) · [Bounded training](bounded.json) · [Clean penalty training](anchored.json) · [Encoder reload checks](anchored_export.json)

After the direct model run, use the same pipeline environment.

```bash
.venv/bin/python followup/development/denoise.py --bounded
.venv/bin/python followup/development/denoise.py --anchored
.venv/bin/python followup/development/robustness.py
.venv/bin/python followup/development/export.py --anchored
```

## What changes when the input is complete?

The primary evaluation uses complete inputs. We therefore built the same 15-neighbor graph and Leiden partition within the 1,000 P4 development cells, excluding self. The earlier recovery analysis retrieves neighbors from 10,000 fitting cells, which explains the different overlap figures.

| Model | Neighbor overlap with PCA | Partition ARI vs PCA | Relative prediction error ↓ |
|---|---:|---:|---:|
| PCA | 100.00% | 1.0000 | 1.04394 |
| Direct control | 29.60% | 0.5656 | 1.04458 |
| Direct JEPA | 54.99% | 0.6840 | 1.04440 |
| Clean penalty control | 98.44% | 0.9905 | 1.04379 |
| Clean penalty JEPA | 94.94% | 0.8822 | 1.04383 |

We also predicted expression of 588 genes absent from both the scGPT vocabulary and the native PCA feature set. Each gene was detected in at least 100 fitting cells. Counts were normalized to 10,000 per cell, log-transformed with log1p and standardized using fitting-cell statistics. The expression measurements still contribute to the library size denominator. We divided the summed squared error of the 15-neighbor mean by that of the training mean. Values above one favor the training mean. No representation beat that simple reference.

The clean penalty preserved the PCA graph. The two matched arms differed on only about 5% of neighbor positions by set overlap, yet their partition ARI ranged from 0.832 to 0.973. This leaves the direction of any change in cell-type accuracy unresolved. We did not reuse the Kang labels for model selection or another significance test.

Run `.venv/bin/python followup/development/clean_check.py` from the pipeline environment after both exports. [Full clean-input measurements](clean_check.json)
