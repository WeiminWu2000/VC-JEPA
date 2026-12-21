# Can cells find their own kind?

**Cell-JEPA · Research notes · Weimin Wu**

*Adding a second prediction task to scGPT improved cell-type clustering in all three training seeds. Why does the first map look like a loss?*

[Explore the cells offline](demo/index.html) · [See the numbers](#what-changed-across-three-seeds) · [Read the methods](REPORT.md)

Open the demo and click **Reveal cell types**. The selected cell is a monocyte. All 15 of its nearest neighbors are monocytes too. All three panels give the same answer.

That first cell makes the task look easy. Now look at the scores above the maps. The original model leads, and the model we hoped would improve cell identity comes last. We chose this donor and training seed before seeing the results. Keep that example in mind.

![Three independent maps of the same 2,000 cells, with the selected monocyte and its neighbors marked](demo/figure.png)

*Figure 1. The first held-out donor, seed 42. Colors show clusters local to each panel. We aligned the maps by cell ID for display. Distances and apparent movement between maps have no biological interpretation.*

## What should a cell model predict?

In [Genome-JEPA](https://weiminwu2000.github.io/blog/genome-jepa.html), we asked a model to infer a representation of a complete DNA sequence from part of it. A cell presents a related question. If you hide some gene expression measurements, can the model still recognize what kind of cell it sees?

We started from [scGPT](https://github.com/bowang-lab/scGPT) and sampled up to 600 expressed genes per cell. We kept their names visible and hid 40% of their values during training.

Ordinary continued pretraining (CPT) asks the model to estimate each missing value. Inspired by [Cell-JEPA](https://arxiv.org/abs/2602.02093), we added a second task. A slowly updated teacher sees every value in the sampled set. The student tries to predict the teacher’s summary of the cell from the partial view. Both students see the same cells, in the same order, with the same values hidden.

## What changed across three seeds?

The [Hao study](https://doi.org/10.5281/zenodo.22883697) sampled eight people at three visits. We trained on five people, monitored reconstruction on one and held out two. We kept every visit from each person together. At test time we used clean inputs and compared the resulting groups with cell-type annotations.

Our score, AvgBIO, combines two measures of agreement between clusters and annotations with a measure of how well the annotated types separate in embedding space. Each donor gets equal weight.

| Training seed | Donor 1 gain | Donor 2 gain | Mean gain |
|---|---:|---:|---:|
| 17 | +0.00441 | +0.03180 | +0.01811 |
| 42 | −0.00332 | +0.01850 | +0.00759 |
| 73 | −0.00323 | +0.04829 | +0.02253 |

**JEPA raised AvgBIO from 0.60021 to 0.61628**, above the original checkpoint’s 0.60552. The opening map captured a real decline. For that seed, the gain on the second donor more than offset it. Across seeds, almost the entire average improvement came from that second person.

![Paired effects for each seed and scores for the original, adapted and external models](results/comparison/evidence.svg)

*Figure 2. Diamonds show donor means. The dashed line marks zero improvement. The external comparisons were added after the paired experiment.*

## How close are the alternatives?

Frozen scFoundation scored 0.61816 and PCA scored 0.61834 using their native inputs. Restricting scFoundation to the sampled genes lowered its score to 0.57370. Different preprocessing and training histories matter here.

JEPA took 1.29 times as long to train as CPT. Three seeds show that the average gain survived changes in training randomness. The next question is how often it survives a change of donor.

## What happened when we changed the prediction target?

In a second experiment we asked the model to predict where a cell sits among its neighbors. We built a map from clean training cells, hid some of each cell's RNA, and asked a small network to recover its position. We gave the same network the same inputs and training budget in a control run that only reconstructed expression.

JEPA helped on all five held-out donors. The average gain was 0.03749 AvgBIO. Yet even the improved model scored 0.08383 below native PCA. On the original two-donor split, the gain disappeared.

That leaves a narrower finding. Predicting a clean neighborhood helped this particular adapter on the five-donor split. For the original pilot, the simpler approach of updating the last scGPT block still gave us the strongest JEPA result.

[Inspect each comparison and the exact donor test](results/followup/README.md)

## Does the gain travel to another cohort?

We took a model trained on one Hao donor and applied it to eight people from the Kang study. This time the model predicted 50 clean RNA coordinates. We combined its output with the original scGPT representation and gave the reconstruction control the same combination.

All eight donors improved with JEPA. The smallest gain was 0.00401 AvgBIO and the largest was 0.04562. Averaged across donors, the score rose from 0.52897 to 0.56042.

The harder question was whether we needed a trained adapter at all. Combining PCA and frozen scGPT directly scored 0.57951. PCA on the sampled genes alone reached 0.59665. The loss clearly helped the adapter, yet a simpler representation still recovered the annotated groups more accurately.

[See the external results for all eight donors](results/kang/README.md)

## How much should the model change a complete cell?

Our training task hides RNA, but the final clustering task gives the model the complete profile. We wanted the network to correct missing information without rewriting a good representation when the information was already there. So we added a penalty whenever the adapter made a large correction to a clean cell. Both the control and JEPA model received that penalty.

We froze the models and tested them on 25,020 cells from 13 people in the Wilk cohort. JEPA improved the score for 11 people. Most of the average gain came from tighter grouping of cells with the same annotation. The result varied across training runs. One of the three seeds gave a small average loss.

The strongest reference combined two features we already had, frozen scGPT and PCA. It scored 0.63459, compared with 0.62594 for the new JEPA model. We have evidence that the prediction task helps a matched adapter. We still have no evidence that the trained system beats every simpler option.

[Explore all 14 paired comparisons on Wilk](results/wilk/README.md)
