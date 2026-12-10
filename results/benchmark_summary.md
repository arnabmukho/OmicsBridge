# Benchmark summary (TCGA-HNSC test set, n = 94)

All models trained on the same 400 development patients (340 train + 60 validation), every hyper-parameter chosen on validation, test scored once. Medians over tasks of per-task medians (native space).


## Tier 1 (14 tasks)

| model                             |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV balanced accuracy (5-class) |   CNV per-gene ρ |   GEN per-gene AUROC |   EXPR per-patient r |
|:----------------------------------|------------------:|---------------------------:|-----------------------:|----------------------------------:|-----------------:|---------------------:|---------------------:|
| OmicsBridge                       |             0.576 |                      0.684 |                  0.646 |                             0.381 |            0.597 |                0.620 |                0.861 |
| Ridge                             |             0.563 |                      0.672 |                  0.636 |                             0.370 |            0.566 |                0.597 |                0.880 |
| kNN                               |             0.379 |                      0.506 |                  0.471 |                             0.306 |            0.297 |                0.568 |                0.834 |
| Vanilla AE                        |             0.396 |                      0.584 |                  0.542 |                             0.323 |            0.320 |                0.644 |                0.843 |
| TMO-Net                           |             0.502 |                      0.641 |                  0.594 |                             0.317 |            0.496 |                0.500 |                0.871 |
| GNN (patient graph)               |             0.433 |                      0.562 |                  0.526 |                             0.372 |            0.490 |                0.595 |                0.820 |
| Cohort mean (floor)               |           nan     |                    nan     |                nan     |                             0.250 |          nan     |                0.500 |                0.768 |
| OmicsBridge — published (89f6b8b) |             0.576 |                      0.683 |                  0.644 |                             0.397 |            0.602 |                0.619 |                0.861 |

## Tier 2 (36 tasks)

| model                             |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV balanced accuracy (5-class) |   CNV per-gene ρ |   GEN per-gene AUROC |   EXPR per-patient r |
|:----------------------------------|------------------:|---------------------------:|-----------------------:|----------------------------------:|-----------------:|---------------------:|---------------------:|
| OmicsBridge                       |             0.282 |                      0.407 |                  0.360 |                             0.374 |            0.571 |                0.624 |                0.804 |
| Ridge                             |             0.238 |                      0.358 |                  0.321 |                             0.368 |            0.563 |                0.607 |                0.785 |
| kNN                               |             0.209 |                      0.349 |                  0.300 |                             0.290 |            0.292 |                0.571 |                0.786 |
| TMO-Net                           |             0.203 |                      0.353 |                  0.304 |                             0.317 |            0.462 |                0.500 |                0.797 |
| GNN (patient graph)               |             0.211 |                      0.341 |                  0.299 |                             0.370 |            0.461 |                0.599 |                0.783 |
| Cohort mean (floor)               |           nan     |                    nan     |                nan     |                             0.250 |          nan     |                0.500 |                0.768 |
| OmicsBridge — published (89f6b8b) |             0.283 |                      0.415 |                  0.368 |                             0.378 |            0.571 |                0.622 |                0.804 |

## Per-task wins of OmicsBridge over each baseline (all tasks where both were evaluated)

| baseline            |   CNV balanced accuracy (5-class) | CNV per-gene ρ   | EXPR per-gene r   |   GEN per-gene AUROC | METH body per-gene r   | METH promoter per-gene r   |
|:--------------------|----------------------------------:|:-----------------|:------------------|---------------------:|:-----------------------|:---------------------------|
| Cohort mean (floor) |                                16 | <NA>             | <NA>              |                   19 | <NA>                   | <NA>                       |
| GNN (patient graph) |                                12 | 15               | 19                |                   17 | 19                     | 19                         |
| Ridge               |                                16 | 16               | 19                |                   17 | 15                     | 18                         |
| TMO-Net             |                                16 | 19               | 19                |                   19 | 19                     | 19                         |
| Vanilla AE          |                                 6 | 6                | 7                 |                    2 | 6                      | 7                          |
| kNN                 |                                16 | 19               | 19                |                   19 | 19                     | 19                         |

(number of tasks in which OmicsBridge scores higher, out of the 19 tasks that target that modality (7 Tier-1 + 12 Tier-2); the vanilla AE was trained for Tier-1 only, so its denominator is 7)


## Clinical endpoints (test AUROC; MOGONET is a classifier, so it is compared here)

| endpoint        |   OmicsBridge embedding |   PCA-50 raw omics |   MOGONET (4-omics GCN + VCDN) |
|:----------------|------------------------:|-------------------:|-------------------------------:|
| death_2y        |                   0.697 |              0.707 |                          0.388 |
| hpv_p16         |                   0.948 |              1.000 |                          0.935 |
| new_tumor_event |                   0.510 |              0.465 |                          0.499 |
| nodal_N+        |                   0.602 |              0.603 |                          0.695 |
