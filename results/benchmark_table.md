# Benchmark (TCGA-HNSC test set, n = 94; hyper-parameters chosen on validation only; all models trained on 400 (train+val) patients)

Median over tasks of each task's headline metric. Continuous metrics are per-gene medians in native space (TPM, beta); CNV = 5-class balanced accuracy and per-gene Spearman of the expected state; GEN = median per-gene AUROC.

## Tier 1 (14 tasks; vanilla AE trained only for these)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.576 |                 0.861 |                        0.684 |                    0.646 |       0.381 |          0.597 |       0.620 |
| GNN (patient graph) |              0.433 |                 0.820 |                        0.562 |                    0.526 |       0.372 |          0.490 |       0.595 |
| kNN                 |              0.379 |                 0.834 |                        0.506 |                    0.471 |       0.306 |          0.297 |       0.568 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.563 |                 0.880 |                        0.672 |                    0.636 |       0.370 |          0.566 |       0.597 |
| TMO-Net             |              0.502 |                 0.871 |                        0.641 |                    0.594 |       0.317 |          0.496 |       0.500 |
| Vanilla AE          |              0.396 |                 0.843 |                        0.584 |                    0.542 |       0.323 |          0.320 |       0.644 |

## Tier 2 (36 tasks)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.282 |                 0.804 |                        0.407 |                    0.360 |       0.374 |          0.571 |       0.624 |
| GNN (patient graph) |              0.211 |                 0.783 |                        0.341 |                    0.299 |       0.370 |          0.461 |       0.599 |
| kNN                 |              0.209 |                 0.786 |                        0.349 |                    0.300 |       0.290 |          0.292 |       0.571 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.238 |                 0.785 |                        0.358 |                    0.321 |       0.368 |          0.563 |       0.607 |
| TMO-Net             |              0.203 |                 0.797 |                        0.353 |                    0.304 |       0.317 |          0.462 |       0.500 |

## GEN+CNV+METH->EXPR

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |
|:--------------------|-------------------:|----------------------:|
| Cohort mean (floor) |            nan     |                 0.768 |
| Ridge               |              0.565 |                 0.883 |
| kNN                 |              0.384 |                 0.834 |
| Vanilla AE          |              0.503 |                 0.886 |
| TMO-Net             |              0.502 |                 0.873 |
| GNN (patient graph) |              0.435 |                 0.820 |
| OmicsBridge         |              0.580 |                 0.862 |

## GEN+CNV+EXPR->METH

| model               |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |
|:--------------------|-----------------------------:|-------------------------:|
| Cohort mean (floor) |                      nan     |                  nan     |
| Ridge               |                        0.672 |                    0.636 |
| kNN                 |                        0.524 |                    0.486 |
| Vanilla AE          |                        0.635 |                    0.595 |
| TMO-Net             |                        0.643 |                    0.594 |
| GNN (patient graph) |                        0.598 |                    0.558 |
| OmicsBridge         |                        0.684 |                    0.646 |

## GEN+METH+EXPR->CNV

| model               |   CNV_bacc5 |   CNV_gene_rho |
|:--------------------|------------:|---------------:|
| Cohort mean (floor) |       0.250 |        nan     |
| Ridge               |       0.386 |          0.597 |
| kNN                 |       0.310 |          0.344 |
| Vanilla AE          |       0.323 |          0.381 |
| TMO-Net             |       0.318 |          0.520 |
| GNN (patient graph) |       0.387 |          0.497 |
| OmicsBridge         |       0.401 |          0.616 |

## CNV+METH+EXPR->GEN

| model               |   GEN_auroc |
|:--------------------|------------:|
| Cohort mean (floor) |       0.500 |
| Ridge               |       0.616 |
| kNN                 |       0.604 |
| Vanilla AE          |       0.606 |
| TMO-Net             |       0.500 |
| GNN (patient graph) |       0.602 |
| OmicsBridge         |       0.619 |

## Native vs model space (OmicsBridge)

|                                                        |   per_gene_pearson_median |   per_gene_spearman_median |   per_patient_pearson_median |   per_gene_rmse_median |   per_gene_r2_median |
|:-------------------------------------------------------|--------------------------:|---------------------------:|-----------------------------:|-----------------------:|---------------------:|
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_log2tpm')       |                     0.666 |                      0.653 |                        0.906 |                  0.902 |                0.415 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'model_z')              |                     0.666 |                      0.653 |                        0.650 |                  0.768 |                0.415 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_tpm')           |                     0.580 |                      0.653 |                        0.862 |                 10.676 |                0.239 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'native_beta') |                     0.684 |                      0.669 |                        0.946 |                  0.087 |                0.441 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'model_z')     |                     0.686 |                      0.669 |                        0.595 |                  0.768 |                0.445 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'native_beta')     |                     0.646 |                      0.624 |                        0.939 |                  0.087 |                0.385 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'model_z')         |                     0.643 |                      0.624 |                        0.575 |                  0.796 |                0.383 |