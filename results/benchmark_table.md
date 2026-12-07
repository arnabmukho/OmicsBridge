# Benchmark (TCGA-HNSC test set, n = 94; hyper-parameters chosen on validation only; all models trained on 400 (train+val) patients)

Median over tasks of each task's headline metric. Continuous metrics are per-gene medians in native space (TPM, beta); CNV = 5-class balanced accuracy and per-gene Spearman of the expected state; GEN = median per-gene AUROC.

## Tier 1 (14 tasks; vanilla AE trained only for these)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.576 |                 0.861 |                        0.683 |                    0.644 |       0.397 |          0.602 |       0.619 |
| kNN                 |              0.379 |                 0.834 |                        0.506 |                    0.471 |       0.306 |          0.297 |       0.568 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.563 |                 0.880 |                        0.672 |                    0.636 |       0.370 |          0.565 |       0.597 |
| TMO-Net             |              0.504 |                 0.856 |                        0.634 |                    0.594 |       0.319 |          0.513 |       0.500 |
| Vanilla AE          |              0.395 |                 0.837 |                        0.561 |                    0.518 |       0.323 |          0.321 |       0.641 |

## Tier 2 (36 tasks)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.283 |                 0.804 |                        0.415 |                    0.368 |       0.378 |          0.571 |       0.622 |
| kNN                 |              0.207 |                 0.786 |                        0.349 |                    0.298 |       0.290 |          0.292 |       0.571 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.238 |                 0.785 |                        0.358 |                    0.320 |       0.368 |          0.563 |       0.607 |
| TMO-Net             |              0.195 |                 0.769 |                        0.349 |                    0.299 |       0.322 |          0.496 |       0.500 |

## GEN+CNV+METH->EXPR

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |
|:--------------------|-------------------:|----------------------:|
| Cohort mean (floor) |            nan     |                 0.768 |
| Ridge               |              0.565 |                 0.883 |
| kNN                 |              0.385 |                 0.834 |
| Vanilla AE          |              0.491 |                 0.856 |
| TMO-Net             |              0.504 |                 0.856 |
| OmicsBridge         |              0.581 |                 0.861 |

## GEN+CNV+EXPR->METH

| model               |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |
|:--------------------|-----------------------------:|-------------------------:|
| Cohort mean (floor) |                      nan     |                  nan     |
| Ridge               |                        0.672 |                    0.636 |
| kNN                 |                        0.524 |                    0.487 |
| Vanilla AE          |                        0.632 |                    0.595 |
| TMO-Net             |                        0.638 |                    0.594 |
| OmicsBridge         |                        0.683 |                    0.644 |

## GEN+METH+EXPR->CNV

| model               |   CNV_bacc5 |   CNV_gene_rho |
|:--------------------|------------:|---------------:|
| Cohort mean (floor) |       0.250 |        nan     |
| Ridge               |       0.386 |          0.597 |
| kNN                 |       0.310 |          0.344 |
| Vanilla AE          |       0.345 |          0.403 |
| TMO-Net             |       0.319 |          0.535 |
| OmicsBridge         |       0.412 |          0.613 |

## CNV+METH+EXPR->GEN

| model               |   GEN_auroc |
|:--------------------|------------:|
| Cohort mean (floor) |       0.500 |
| Ridge               |       0.616 |
| kNN                 |       0.604 |
| Vanilla AE          |       0.634 |
| TMO-Net             |       0.500 |
| OmicsBridge         |       0.619 |

## Native vs model space (OmicsBridge)

|                                                        |   per_gene_pearson_median |   per_gene_spearman_median |   per_patient_pearson_median |   per_gene_rmse_median |   per_gene_r2_median |
|:-------------------------------------------------------|--------------------------:|---------------------------:|-----------------------------:|-----------------------:|---------------------:|
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_log2tpm')       |                     0.667 |                      0.654 |                        0.906 |                  0.902 |                0.415 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'model_z')              |                     0.667 |                      0.654 |                        0.652 |                  0.768 |                0.415 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_tpm')           |                     0.581 |                      0.654 |                        0.861 |                 10.638 |                0.238 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'native_beta') |                     0.683 |                      0.667 |                        0.946 |                  0.087 |                0.441 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'model_z')     |                     0.684 |                      0.667 |                        0.595 |                  0.769 |                0.445 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'native_beta')     |                     0.644 |                      0.623 |                        0.939 |                  0.087 |                0.384 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'model_z')         |                     0.641 |                      0.623 |                        0.571 |                  0.797 |                0.382 |