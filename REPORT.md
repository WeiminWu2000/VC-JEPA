# Can cells find their own kind?

Adding JEPA improved AvgBIO by **0.016078** over ordinary continued pretraining across three paired seeds. The original scGPT checkpoint (A) scored 0.605519, reconstruction alone (B) averaged 0.600205 and reconstruction plus JEPA (C) averaged 0.616283. C exceeded A by 0.010764.

Donor 1 showed a mean change of -0.00071, with gains in 1 of 3 seeds. Donor 2 showed a mean change of +0.03287, with gains in 3 of 3 seeds.

## Question across four chapters

| Chapter | What does the added objective predict? | Independent endpoint | Favorable difference |
|---|---|---|---|
| DNA | Full sequence from partial context | Predicted enhancer activity | C−B |
| RNA | Hidden nucleotide embeddings | Exact base-pair F1 | C−B |
| Protein | Future structural state | Future Cα RMSD in Å | B−C |
| Cell | Clean cell embedding from masked expression | Held-out donor AvgBIO | C−B |

Only Cell was run here. Each chapter uses its own units and adaptation stage. This chapter examines label-free continued pretraining with no supervised downstream tuning.

## Cohort and objective

The RNA matrix from [Hao et al.](https://doi.org/10.5281/zenodo.22883697) contained 161,764 unique cells, 20,729 unique symbols and 16,545 vocabulary matches. Three cells failed the 100-gene cutoff. We permuted sorted donors with NumPy seed 42, kept visits together, and selected 2,000 eligible cells per person by stable hash. Five donors supplied training cells, one supplied validation data and two supplied test data. We used the full training budget of 2,000 cells per donor.

We binned positive matched counts by per-cell quantiles with randomized ties, sampled up to 600 genes once and prepended CLS. For B and C, we masked 40% of gene values each epoch before encoding, excluding CLS and padding. The teacher saw all sampled values. The checkpoint supplied all 12 transformer layers, continuous value encoder, gene embeddings and expression decoder. The last post-norm block and decoder were trainable. There was no extra final norm. We used dropout 0.2 in the last block with paired RNG streams and disabled frozen dropout.

B minimized the mean over cells of masked squared residuals divided by 50². C added 0.2 times the mean cosine distance across cells. A 512→256→512 predictor with hidden GELU and LayerNorm mapped student CLS to a detached clean target. After each optimizer step the teacher retained 99% of its previous last block and took 1% from the student. Only deterministic clean frozen-prefix states were cached. The exposed parameters, shuffles and masks are recorded in the local protocol and plan files.

AdamW used learning rate 0.0001, weight decay 0.01, four microbatches of 16, norm clipping at 1 and a 0.9 epoch decay. Each run used 780 successful updates across five epochs, dropping the incomplete tail of each permutation. Validation monitored reconstruction only. We used the final epoch for every fit.

## Clean evaluation

A is one original-checkpoint extraction. B and C use online encoders. We removed the decoder, omitted teacher and predictor, and L2-normalized clean last-layer CLS. Missing annotations were excluded identically (0 cells). Within each donor we used the undirected union of exact Euclidean 15-neighbor sets and Leiden RBConfiguration at resolution 1, seed 42. Arithmetic NMI and adjusted Rand index compare clusters with celltype.l1. Euclidean silhouette uses the annotated types. AvgBIO averages NMI, ARI and (1 + raw silhouette)/2.

[Cell-JEPA, sections 3.2–3.3 and appendices D–E](https://arxiv.org/html/2602.02093v1) motivated the endpoint and masked-to-clean target. Appendix D selects Louvain resolution by maximum NMI and discusses raw silhouette. We fix Leiden in advance and explicitly rescale silhouette. The public backbone, cohort, donor split, prediction loss and tuning budget differ from the kidney and PBMC-10K experiments. Scores cannot be compared directly.

| Run | Donor | Cells | NMI | ARI | Raw ASW | Scaled ASW | AvgBIO |
|---|---|---:|---:|---:|---:|---:|---:|
| A | D1 | 2000 | 0.758526 | 0.655583 | 0.264626 | 0.632313 | 0.682141 |
| A | D2 | 2000 | 0.605950 | 0.396999 | 0.167487 | 0.583744 | 0.528897 |
| A | Equal mean | — | 0.682238 | 0.526291 | 0.216057 | 0.608028 | 0.605519 |
| B17 | D1 | 2000 | 0.758246 | 0.662435 | 0.258633 | 0.629316 | 0.683333 |
| B17 | D2 | 2000 | 0.580725 | 0.356732 | 0.158754 | 0.579377 | 0.505611 |
| B17 | Equal mean | — | 0.669486 | 0.509584 | 0.208693 | 0.604347 | 0.594472 |
| C17 | D1 | 2000 | 0.757173 | 0.662864 | 0.286382 | 0.643191 | 0.687743 |
| C17 | D2 | 2000 | 0.611201 | 0.413356 | 0.175380 | 0.587690 | 0.537415 |
| C17 | Equal mean | — | 0.684187 | 0.538110 | 0.230881 | 0.615440 | 0.612579 |
| B42 | D1 | 2000 | 0.754520 | 0.659442 | 0.258257 | 0.629128 | 0.681030 |
| B42 | D2 | 2000 | 0.607472 | 0.446656 | 0.159085 | 0.579542 | 0.544557 |
| B42 | Equal mean | — | 0.680996 | 0.553049 | 0.208671 | 0.604335 | 0.612794 |
| C42 | D1 | 2000 | 0.751953 | 0.639124 | 0.284122 | 0.642061 | 0.677713 |
| C42 | D2 | 2000 | 0.629775 | 0.470152 | 0.178493 | 0.589247 | 0.563058 |
| C42 | Equal mean | — | 0.690864 | 0.554638 | 0.231308 | 0.615654 | 0.620385 |
| B73 | D1 | 2000 | 0.755677 | 0.658412 | 0.256606 | 0.628303 | 0.680797 |
| B73 | D2 | 2000 | 0.580985 | 0.358174 | 0.157101 | 0.578550 | 0.505903 |
| B73 | Equal mean | — | 0.668331 | 0.508293 | 0.206853 | 0.603427 | 0.593350 |
| C73 | D1 | 2000 | 0.751118 | 0.639928 | 0.283334 | 0.641667 | 0.677571 |
| C73 | D2 | 2000 | 0.620578 | 0.454917 | 0.174191 | 0.587096 | 0.554197 |
| C73 | Equal mean | — | 0.685848 | 0.547423 | 0.228762 | 0.614381 | 0.615884 |

| Seed | D1 C−B | D2 C−B | Mean C−B | Mean C−A |
|---|---:|---:|---:|---:|
| 17 | +0.004410 | +0.031804 | +0.018107 | +0.007060 |
| 42 | -0.003317 | +0.018501 | +0.007592 | +0.014866 |
| 73 | -0.003226 | +0.048294 | +0.022534 | +0.010365 |

## Compute and diagnostics

| Run | Training s | Wall s | Cache s | Peak GiB | Parameters | Final expression | Final J | CLS variance | Rank | Matched / shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B17 | 256.41 | 302.92 | 0.00 | 0.538 | 2,103,809 | 0.05396 | — | 0.033703 | 39.51 | 0.95904 / 0.92284 |
| C17 | 332.08 | 371.68 | 32.40 | 12.108 | 2,367,233 | 0.05413 | 0.01458 | 0.036968 | 38.00 | 0.98880 / 0.94223 |
| B42 | 259.11 | 297.04 | 0.00 | 0.594 | 2,103,809 | 0.05393 | — | 0.032926 | 39.60 | 0.95986 / 0.92456 |
| C42 | 333.42 | 373.51 | 31.38 | 12.140 | 2,367,233 | 0.05417 | 0.01206 | 0.033277 | 38.24 | 0.99055 / 0.94987 |
| B73 | 256.24 | 295.40 | 0.00 | 0.594 | 2,103,809 | 0.05393 | — | 0.033760 | 39.70 | 0.95949 / 0.92343 |
| C73 | 332.35 | 370.94 | 32.45 | 12.164 | 2,367,233 | 0.05410 | 0.01281 | 0.034555 | 38.15 | 0.99004 / 0.94674 |

The pooled training-time ratio C/B was 1.293 on a shared NVIDIA A100 80GB PCIe. Training time includes prefix caching. Wall time also includes setup, monitoring and checkpoint work. The diagnostic uses 64 fixed training cells with one-position cyclic shuffling. B compares masked and clean online CLS. C compares predictions and teacher targets. Rank uses the entropy of centered singular values. See each history for direct CLS cosines and per-epoch losses.

## Limits

Matched inputs and update counts control masking exposure. The extra teacher pass and predictor change compute, and shared GPU contention affects timing. No iso-FLOP conclusion follows. Two downstream test donors cannot establish population significance, and cells do not supply independent donor replication. Pretraining overlap is unknown. The endpoint assesses clean clustering after adaptation, without testing hidden-gene recovery or sequencing-depth robustness. UMAPs were independently fitted and aligned by cell ID only for display. Cross-layout distances and movements have no biological interpretation.

## External references

![Paired effects and external references](results/comparison/evidence.svg)

### Does JEPA help?

| C−B | D1 | D2 | Mean | Positive donor-seed pairs |
|---|---:|---:|---:|---:|
| NMI | -0.00273 | +0.03079 | +0.01403 | 3/6 |
| ARI | -0.01279 | +0.05895 | +0.02308 | 4/6 |
| ASW_scaled | +0.01339 | +0.00885 | +0.01112 | 6/6 |
| AvgBIO | -0.00071 | +0.03287 | +0.01608 | 4/6 |

The three seeds repeat optimization on the same people. The six contrasts do not constitute six independent biological replicates. The silhouette component describes annotated cell separation independently of Leiden assignments.

### How competitive is the adapted encoder?

| Method | Input | D1 | D2 | Equal mean | C minus method |
|---|---|---:|---:|---:|---:|
| CPT + JEPA | sampled | 0.68101 | 0.55156 | 0.61628 | — |
| CPT | sampled | 0.68172 | 0.51869 | 0.60021 | +0.01608 |
| Original | sampled | 0.68214 | 0.52890 | 0.60552 | +0.01076 |
| scFoundation | native | 0.63578 | 0.60055 | 0.61816 | -0.00188 |
| PCA | native | 0.67756 | 0.55912 | 0.61834 | -0.00206 |
| scFoundation | shared | 0.63074 | 0.51666 | 0.57370 | +0.04259 |
| PCA | shared | 0.44111 | 0.39369 | 0.41740 | +0.19889 |

Relative to frozen scFoundation with native input, C changed AvgBIO by +0.04523 on D1 and -0.04899 on D2, averaging -0.00188. The similar averages conceal a reversal between donors. When scFoundation was restricted to available genes in the same per-cell sample, the differences were +0.05027 and +0.03490. That comparison also reflects different adaptation histories and tokenization. See [all components](results/comparison/scores.csv). A is one extraction and B and C are averages over all three seeds. Each external method contributes one run per input condition.

The [exploratory plan](pipeline/comparison/plan.md) followed the primary results. We selected scFoundation and PCA because they were strong unsupervised references in [scFoundry’s multi-tissue comparison](https://svvord.github.io/scFoundry-docs/results/index.html). That benchmark uses a different cohort and metric aggregate. Its top zero-shot model, [SCimilarity](https://www.nature.com/articles/s41586-024-08411-y), uses cell-type supervision during pretraining and falls outside our label-free constraint.

We used the [released scFoundation encoder](https://github.com/biomap-research/scFoundation/tree/397631c495eddf9ad6644fc00c6ea8139e651245/model) with [cell weights](https://huggingface.co/genbio-ai/scFoundation), target depth t4, log-normalized counts and concatenated depth-token, maximum and mean features. PCA uses 2,000 high-dispersion genes selected in 20 mean bins and 50 centered components fitted on training cells. Both use normalized, log-transformed RNA. Native uses all available genes before each method’s vocabulary or feature selection. Shared limits raw counts to the pilot’s per-cell sample before those steps. The original scGPT arms always use that sample with binned values. Shared genes do not guarantee identical preprocessing.

The scoring code and cell IDs are identical across methods. The training histories and compute differ. These results compare complete pipelines on two donors. They cannot demonstrate field-wide leadership, causal effects across backbones or statistical equivalence. No equivalence margin was set.
