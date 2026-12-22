# Can cells find their own kind?

**VC-JEPA · Research notes · Weimin Wu**

When a model sees only part of a cell’s RNA profile, can it still recognize which cells belong together? We trained VC-JEPA to predict a representation of the complete cell, then tested it on people from a different study.

## How well did the clusters match known cell types?

On the [Wilk PBMC cohort](https://www.nature.com/articles/s41591-020-0944-y), **VC-JEPA scored higher than both scFoundation and scGPT**. We compared the three models on the same 25,020 cells from 13 donors.

| Model | ARI ↑ |
|---|---:|
| **VC-JEPA** | 0.56755 |
| scFoundation | 0.50607 |
| scGPT | 0.49181 |

The adjusted Rand index (ARI) asks whether pairs of cells grouped together by the model also share a cell-type annotation. It accounts for agreement expected by chance. A higher value means the clusters agree more closely with the annotations.

We clustered each donor’s cells separately. For VC-JEPA, we averaged the results of three training seeds within each donor. Each person then contributed equally to the table. The two references were frozen scGPT and scFoundation with its native input.

## Learning from a partial view

In [Genome-JEPA](https://weiminwu2000.github.io/blog/genome-jepa.html), we asked a model to infer a representation of a complete DNA sequence from part of it. Here, we hid some RNA measurements and asked the model to recover a summary of the cell.

There’s a tension in that task. Training gives the model incomplete profiles, while clustering gives it complete ones. A correction that helps when measurements are missing can move an intact cell away from its neighbors.

We trained a small network on [Hao PBMC](https://doi.org/10.5281/zenodo.22883697) profiles using frozen scGPT features and RNA expression coordinates. It learned to predict clean coordinates from a masked view. When it received the complete profile, we penalized large corrections. We then froze the network before evaluating it on Wilk.

## Explore a cell

The [offline demo](demo/index.html) shows our earlier Hao pilot. Select a cell and click **Reveal cell types** to see which of its nearest neighbors share its annotation. Switch donors to see how the same approach behaves in another person.

[![Three views of the same Hao cells with ARI shown above each map](demo/figure.png)](demo/index.html)

The maps show the pilot’s original checkpoint and two training variants. The Wilk table above uses the later adapter. Each map has its own layout, so compare neighbors within a panel.

[Full Wilk results and methods](results/wilk/README.md) · [Per-donor data](results/wilk/scores.csv) · [Project code](README.md)
