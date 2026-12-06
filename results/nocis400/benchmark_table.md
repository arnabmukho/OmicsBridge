# Benchmark (TCGA-HNSC test set, n = 94; hyper-parameters chosen on validation only; all models trained on 400 (train+val) patients)

Median over tasks of each task's headline metric. Continuous metrics are per-gene medians in native space (TPM, beta); CNV = 5-class balanced accuracy and per-gene Spearman of the expected state; GEN = median per-gene AUROC.

## Tier 1 (14 tasks; vanilla AE trained only for these)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.534 |                 0.827 |                        0.648 |                    0.609 |       0.406 |          0.556 |       0.622 |
| kNN                 |              0.379 |                 0.834 |                        0.506 |                    0.471 |       0.306 |          0.297 |       0.568 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.563 |                 0.880 |                        0.672 |                    0.636 |       0.370 |          0.565 |       0.597 |
| Vanilla AE          |              0.395 |                 0.837 |                        0.561 |                    0.518 |       0.323 |          0.321 |       0.641 |

## Tier 2 (36 tasks)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.266 |                 0.792 |                        0.399 |                    0.349 |       0.392 |          0.549 |       0.626 |
| kNN                 |              0.207 |                 0.786 |                        0.349 |                    0.298 |       0.290 |          0.292 |       0.571 |
| Cohort mean (floor) |            nan     |                 0.768 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.238 |                 0.785 |                        0.358 |                    0.320 |       0.368 |          0.563 |       0.607 |

## GEN+CNV+METH->EXPR

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |
|:--------------------|-------------------:|----------------------:|
| Cohort mean (floor) |            nan     |                 0.768 |
| Ridge               |              0.565 |                 0.883 |
| kNN                 |              0.385 |                 0.834 |
| Vanilla AE          |              0.491 |                 0.856 |
| OmicsBridge         |              0.539 |                 0.827 |

## GEN+CNV+EXPR->METH

| model               |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |
|:--------------------|-----------------------------:|-------------------------:|
| Cohort mean (floor) |                      nan     |                  nan     |
| Ridge               |                        0.672 |                    0.636 |
| kNN                 |                        0.524 |                    0.487 |
| Vanilla AE          |                        0.632 |                    0.595 |
| OmicsBridge         |                        0.648 |                    0.609 |

## GEN+METH+EXPR->CNV

| model               |   CNV_bacc5 |   CNV_gene_rho |
|:--------------------|------------:|---------------:|
| Cohort mean (floor) |       0.250 |        nan     |
| Ridge               |       0.386 |          0.597 |
| kNN                 |       0.310 |          0.344 |
| Vanilla AE          |       0.345 |          0.403 |
| OmicsBridge         |       0.429 |          0.567 |

## CNV+METH+EXPR->GEN

| model               |   GEN_auroc |
|:--------------------|------------:|
| Cohort mean (floor) |       0.500 |
| Ridge               |       0.616 |
| kNN                 |       0.604 |
| Vanilla AE          |       0.634 |
| OmicsBridge         |       0.611 |

## Native vs model space (OmicsBridge)

|                                                        |   per_gene_pearson_median |   per_gene_spearman_median |   per_patient_pearson_median |   per_gene_rmse_median |   per_gene_r2_median |
|:-------------------------------------------------------|--------------------------:|---------------------------:|-----------------------------:|-----------------------:|---------------------:|
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_log2tpm')       |                     0.631 |                      0.619 |                        0.894 |                  0.963 |                0.323 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'model_z')              |                     0.631 |                      0.619 |                        0.610 |                  0.828 |                0.323 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_tpm')           |                     0.539 |                      0.619 |                        0.827 |                 11.253 |                0.145 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'native_beta') |                     0.648 |                      0.630 |                        0.938 |                  0.093 |                0.361 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'model_z')     |                     0.649 |                      0.630 |                        0.560 |                  0.822 |                0.362 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'native_beta')     |                     0.609 |                      0.587 |                        0.930 |                  0.092 |                0.306 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'model_z')         |                     0.606 |                      0.587 |                        0.547 |                  0.848 |                0.301 |