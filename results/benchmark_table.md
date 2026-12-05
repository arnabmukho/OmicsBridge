# Benchmark (TCGA-HNSC test set, n = 94; hyper-parameters chosen on validation only)

Median over tasks of each task's headline metric. Continuous metrics are per-gene medians in native space (TPM, beta); CNV = 5-class balanced accuracy and per-gene Spearman of the expected state; GEN = median per-gene AUROC.

## Tier 1 (14 tasks; vanilla AE trained only for these)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.526 |                 0.822 |                        0.637 |                    0.598 |       0.399 |          0.549 |       0.623 |
| kNN                 |              0.367 |                 0.823 |                        0.493 |                    0.461 |       0.300 |          0.295 |       0.576 |
| Cohort mean (floor) |            nan     |                 0.767 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.556 |                 0.871 |                        0.661 |                    0.626 |       0.370 |          0.559 |       0.586 |
| Vanilla AE          |              0.384 |                 0.826 |                        0.538 |                    0.492 |       0.315 |          0.294 |       0.644 |

## Tier 2 (36 tasks)

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_bacc5 |   CNV_gene_rho |   GEN_auroc |
|:--------------------|-------------------:|----------------------:|-----------------------------:|-------------------------:|------------:|---------------:|------------:|
| OmicsBridge         |              0.264 |                 0.789 |                        0.373 |                    0.325 |       0.393 |          0.537 |       0.625 |
| kNN                 |              0.200 |                 0.776 |                        0.336 |                    0.287 |       0.286 |          0.294 |       0.585 |
| Cohort mean (floor) |            nan     |                 0.767 |                      nan     |                  nan     |       0.250 |        nan     |       0.500 |
| Ridge               |              0.236 |                 0.779 |                        0.345 |                    0.308 |       0.370 |          0.556 |       0.604 |

## GEN+CNV+METH->EXPR

| model               |   EXPR_gene_r(TPM) |   EXPR_patient_r(TPM) |
|:--------------------|-------------------:|----------------------:|
| Cohort mean (floor) |            nan     |                 0.767 |
| Ridge               |              0.556 |                 0.880 |
| kNN                 |              0.373 |                 0.826 |
| Vanilla AE          |              0.495 |                 0.873 |
| OmicsBridge         |              0.530 |                 0.822 |

## GEN+CNV+EXPR->METH

| model               |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |
|:--------------------|-----------------------------:|-------------------------:|
| Cohort mean (floor) |                      nan     |                  nan     |
| Ridge               |                        0.661 |                    0.626 |
| kNN                 |                        0.512 |                    0.476 |
| Vanilla AE          |                        0.620 |                    0.584 |
| OmicsBridge         |                        0.637 |                    0.598 |

## GEN+METH+EXPR->CNV

| model               |   CNV_bacc5 |   CNV_gene_rho |
|:--------------------|------------:|---------------:|
| Cohort mean (floor) |       0.250 |        nan     |
| Ridge               |       0.389 |          0.592 |
| kNN                 |       0.310 |          0.316 |
| Vanilla AE          |       0.336 |          0.398 |
| OmicsBridge         |       0.418 |          0.566 |

## CNV+METH+EXPR->GEN

| model               |   GEN_auroc |
|:--------------------|------------:|
| Cohort mean (floor) |       0.500 |
| Ridge               |       0.611 |
| kNN                 |       0.596 |
| Vanilla AE          |       0.616 |
| OmicsBridge         |       0.623 |

## Native vs model space (OmicsBridge)

|                                                        |   per_gene_pearson_median |   per_gene_spearman_median |   per_patient_pearson_median |   per_gene_rmse_median |   per_gene_r2_median |
|:-------------------------------------------------------|--------------------------:|---------------------------:|-----------------------------:|-----------------------:|---------------------:|
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_log2tpm')       |                     0.623 |                      0.608 |                        0.891 |                  0.979 |                0.300 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'model_z')              |                     0.623 |                      0.608 |                        0.603 |                  0.844 |                0.300 |
| ('GEN+CNV+METH->EXPR', 'EXPR', 'native_tpm')           |                     0.530 |                      0.608 |                        0.822 |                 11.533 |                0.120 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'native_beta') |                     0.637 |                      0.617 |                        0.936 |                  0.095 |                0.339 |
| ('GEN+CNV+EXPR->METH', 'METH_promoter', 'model_z')     |                     0.637 |                      0.617 |                        0.553 |                  0.837 |                0.339 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'native_beta')     |                     0.598 |                      0.572 |                        0.926 |                  0.094 |                0.283 |
| ('GEN+CNV+EXPR->METH', 'METH_body', 'model_z')         |                     0.595 |                      0.572 |                        0.529 |                  0.863 |                0.279 |