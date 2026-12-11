# External check: CPTAC-HNSC zero-shot vs TCGA test (Tier-1 medians)

All models trained on the 400 TCGA development patients; CPTAC (108 patients) was never used for any decision.

## CPTAC zero-shot (n = 108)

| model               |   EXPR_gene_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_gene_rho |   CNV_bacc5 |   GEN_auroc |
|:--------------------|-------------------:|-----------------------------:|-------------------------:|---------------:|------------:|------------:|
| OmicsBridge (final) |              0.404 |                        0.476 |                    0.442 |          0.436 |       0.351 |       0.565 |
| RidgeCis only       |              0.402 |                        0.474 |                    0.445 |          0.431 |       0.348 |       0.556 |
| Ridge               |              0.396 |                        0.467 |                    0.439 |          0.432 |       0.346 |       0.556 |
| kNN                 |              0.263 |                        0.361 |                    0.355 |          0.188 |       0.314 |       0.514 |
| TMO-Net             |              0.359 |                        0.446 |                    0.428 |          0.354 |       0.302 |       0.5   |

## TCGA test (n = 94)

| model               |   EXPR_gene_r(TPM) |   METH_promoter_gene_r(beta) |   METH_body_gene_r(beta) |   CNV_gene_rho |   CNV_bacc5 |   GEN_auroc |
|:--------------------|-------------------:|-----------------------------:|-------------------------:|---------------:|------------:|------------:|
| OmicsBridge (final) |              0.576 |                        0.684 |                    0.646 |          0.597 |       0.381 |       0.62  |
| RidgeCis only       |              0.574 |                        0.684 |                    0.646 |          0.591 |       0.37  |       0.592 |
| Ridge               |              0.563 |                        0.672 |                    0.636 |          0.563 |       0.367 |       0.597 |
| kNN                 |              0.379 |                        0.506 |                    0.471 |          0.296 |       0.306 |       0.568 |
| TMO-Net             |              0.504 |                        0.642 |                    0.596 |          0.497 |       0.316 |       0.5   |

## Gene-level paired Wilcoxon on CPTAC (OmicsBridge vs each model; all 50 tasks; BH-FDR 5%)

| model         |   OB better |   OB worse |   n.s. |
|:--------------|------------:|-----------:|-------:|
| Ridge         |          67 |         15 |     13 |
| RidgeCis only |          66 |         14 |     15 |
| TMO-Net       |          84 |          8 |      3 |
| kNN           |          95 |          0 |      0 |
