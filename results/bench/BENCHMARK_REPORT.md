# OmicsBridge benchmark: TCGA-HNSC test set (n = 94), 50 cross-omics tasks

Every model was trained on the same 400 development patients, with hyper-parameters chosen on validation (340 / 60), and scored once on the 94 test patients by the same evaluation code (native data space). Medians over tasks of per-task medians over genes.

## Tier 1 (14 tasks; all four omics used)

| model               |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV per-gene ρ |   CNV balanced acc. (5-class) |   GEN per-gene AUROC |   EXPR per-patient r |
|:--------------------|------------------:|---------------------------:|-----------------------:|-----------------:|------------------------------:|---------------------:|---------------------:|
| OmicsBridge         |             0.576 |                      0.684 |                  0.646 |            0.597 |                         0.381 |                0.62  |                0.861 |
| TMO-Net             |             0.504 |                      0.642 |                  0.596 |            0.497 |                         0.316 |                0.5   |                0.869 |
| GNN (patient graph) |             0.414 |                      0.57  |                  0.533 |            0.484 |                         0.38  |                0.596 |                0.822 |
| VAE                 |             0.46  |                      0.625 |                  0.588 |            0.494 |                         0.39  |                0.619 |                0.853 |
| Autoencoder         |             0.454 |                      0.602 |                  0.56  |            0.412 |                         0.347 |                0.612 |                0.841 |
| Denoising AE        |             0.452 |                      0.622 |                  0.582 |            0.413 |                         0.343 |                0.614 |                0.808 |
| MLP                 |             0.484 |                      0.616 |                  0.579 |            0.483 |                         0.385 |                0.627 |                0.858 |
| Ridge               |             0.563 |                      0.672 |                  0.636 |            0.563 |                         0.367 |                0.597 |                0.88  |
| PLS regression      |             0.551 |                      0.67  |                  0.633 |            0.565 |                         0.374 |                0.592 |                0.882 |
| Random forest       |             0.419 |                      0.543 |                  0.497 |            0.345 |                         0.259 |                0.609 |                0.827 |
| kNN                 |             0.379 |                      0.506 |                  0.471 |            0.296 |                         0.306 |                0.568 |                0.834 |
| Cohort mean (floor) |           nan     |                    nan     |                nan     |          nan     |                         0.25  |                0.5   |                0.768 |

## Tier 2 (36 tasks)

| model               |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV per-gene ρ |   CNV balanced acc. (5-class) |   GEN per-gene AUROC |   EXPR per-patient r |
|:--------------------|------------------:|---------------------------:|-----------------------:|-----------------:|------------------------------:|---------------------:|---------------------:|
| OmicsBridge         |             0.282 |                      0.407 |                  0.36  |            0.571 |                         0.374 |                0.624 |                0.804 |
| TMO-Net             |             0.207 |                      0.349 |                  0.3   |            0.461 |                         0.316 |                0.5   |                0.798 |
| GNN (patient graph) |             0.215 |                      0.338 |                  0.298 |            0.46  |                         0.369 |                0.599 |                0.781 |
| VAE                 |             0.2   |                      0.368 |                  0.329 |            0.472 |                         0.381 |                0.641 |                0.787 |
| Autoencoder         |             0.237 |                      0.388 |                  0.345 |            0.43  |                         0.358 |                0.621 |                0.807 |
| Denoising AE        |             0.224 |                      0.391 |                  0.349 |            0.424 |                         0.342 |                0.623 |                0.781 |
| MLP                 |             0.216 |                      0.377 |                  0.337 |            0.463 |                         0.374 |                0.613 |                0.782 |
| Ridge               |             0.238 |                      0.358 |                  0.321 |            0.563 |                         0.367 |                0.607 |                0.785 |
| PLS regression      |             0.213 |                      0.363 |                  0.324 |            0.546 |                         0.372 |                0.607 |                0.779 |
| Random forest       |             0.203 |                      0.331 |                  0.298 |            0.341 |                         0.258 |                0.609 |                0.792 |
| kNN                 |             0.209 |                      0.349 |                  0.3   |            0.295 |                         0.29  |                0.571 |                0.786 |
| Cohort mean (floor) |           nan     |                    nan     |                nan     |          nan     |                         0.25  |                0.5   |                0.768 |

## Average rank over 95 (task, metric) blocks

Friedman χ² = 398.6, p = 1.84e-79; Nemenyi critical difference at α = 0.05: 1.55. Models whose average ranks differ by more than the CD differ significantly.

| model               |   average rank |
|:--------------------|---------------:|
| OmicsBridge         |           2.26 |
| PLS regression      |           4.11 |
| Ridge               |           4.39 |
| MLP                 |           4.91 |
| VAE                 |           5.36 |
| Autoencoder         |           5.81 |
| Denoising AE        |           6.05 |
| GNN (patient graph) |           7.39 |
| TMO-Net             |           7.68 |
| Random forest       |           8.19 |
| kNN                 |           9.85 |

## Gene-level paired tests (OmicsBridge vs each model, per task and target block)

Wilcoxon signed-rank on the per-gene metric, BH-FDR over all comparisons (5%).

| model               |   comparisons |   ob_better |   ob_worse |   median_frac_genes_ob_better |
|:--------------------|--------------:|------------:|-----------:|------------------------------:|
| PLS regression      |            95 |          74 |         19 |                         0.63  |
| Ridge               |            95 |          81 |          9 |                         0.633 |
| MLP                 |            95 |          68 |         10 |                         0.716 |
| VAE                 |            95 |          76 |          8 |                         0.712 |
| Autoencoder         |            95 |          73 |          5 |                         0.688 |
| Denoising AE        |            95 |          70 |          9 |                         0.71  |
| GNN (patient graph) |            95 |          85 |          4 |                         0.794 |
| TMO-Net             |            95 |          95 |          0 |                         0.75  |
| Random forest       |            95 |          71 |         10 |                         0.789 |
| kNN                 |            95 |          94 |          0 |                         0.776 |

## Task-level paired tests

| model               | metric                      |   n_tasks |   median_delta |   ob_wins |   p_wilcoxon |    q_bh |
|:--------------------|:----------------------------|----------:|---------------:|----------:|-------------:|--------:|
| TMO-Net             | EXPR per-gene r             |        19 |         0.0651 |        19 |      3.8e-06 | 1.4e-05 |
| TMO-Net             | METH promoter per-gene r    |        19 |         0.0421 |        19 |      3.8e-06 | 1.4e-05 |
| TMO-Net             | METH body per-gene r        |        19 |         0.0467 |        19 |      3.8e-06 | 1.4e-05 |
| TMO-Net             | CNV per-gene ρ              |        19 |         0.0995 |        19 |      3.8e-06 | 1.4e-05 |
| TMO-Net             | CNV balanced acc. (5-class) |        19 |         0.0582 |        16 |      0.00054 | 0.00073 |
| TMO-Net             | GEN per-gene AUROC          |        19 |         0.1202 |        19 |      0.00013 | 0.00027 |
| TMO-Net             | EXPR per-patient r          |        19 |         0.0051 |        16 |      0.032   | 0.037   |
| GNN (patient graph) | EXPR per-gene r             |        19 |         0.0796 |        19 |      3.8e-06 | 1.4e-05 |
| GNN (patient graph) | METH promoter per-gene r    |        19 |         0.066  |        19 |      3.8e-06 | 1.4e-05 |
| GNN (patient graph) | METH body per-gene r        |        19 |         0.0666 |        19 |      3.8e-06 | 1.4e-05 |
| GNN (patient graph) | CNV per-gene ρ              |        19 |         0.1086 |        15 |      0.00016 | 0.00027 |
| GNN (patient graph) | CNV balanced acc. (5-class) |        19 |         0.0078 |        13 |      0.28    | 0.31    |
| GNN (patient graph) | GEN per-gene AUROC          |        19 |         0.019  |        18 |      2.7e-05 | 6.7e-05 |
| GNN (patient graph) | EXPR per-patient r          |        19 |         0.0264 |        18 |      7.6e-06 | 2.3e-05 |
| VAE                 | EXPR per-gene r             |        19 |         0.0565 |        19 |      3.8e-06 | 1.4e-05 |
| VAE                 | METH promoter per-gene r    |        19 |         0.0362 |        18 |      7.6e-06 | 2.3e-05 |
| VAE                 | METH body per-gene r        |        19 |         0.036  |        18 |      1.1e-05 | 3.2e-05 |
| VAE                 | CNV per-gene ρ              |        19 |         0.0966 |        15 |      0.00016 | 0.00027 |
| VAE                 | CNV balanced acc. (5-class) |        19 |        -0.0111 |         3 |      0.0033  | 0.0041  |
| VAE                 | GEN per-gene AUROC          |        19 |        -0.0075 |         6 |      0.014   | 0.017   |
| VAE                 | EXPR per-patient r          |        19 |         0.0088 |        16 |      0.00034 | 0.00052 |
| Autoencoder         | EXPR per-gene r             |        19 |         0.0529 |        19 |      3.8e-06 | 1.4e-05 |
| Autoencoder         | METH promoter per-gene r    |        19 |         0.0424 |        18 |      7.6e-06 | 2.3e-05 |
| Autoencoder         | METH body per-gene r        |        19 |         0.0425 |        18 |      3.8e-05 | 9e-05   |
| Autoencoder         | CNV per-gene ρ              |        19 |         0.1368 |        15 |      0.00016 | 0.00027 |
| Autoencoder         | CNV balanced acc. (5-class) |        19 |         0.0181 |        16 |      0.0033  | 0.0041  |
| Autoencoder         | GEN per-gene AUROC          |        19 |        -0.0006 |         9 |      0.98    | 0.98    |
| Autoencoder         | EXPR per-patient r          |        19 |         0.0067 |        14 |      0.0095  | 0.011   |
| Denoising AE        | EXPR per-gene r             |        19 |         0.0712 |        19 |      3.8e-06 | 1.4e-05 |
| Denoising AE        | METH promoter per-gene r    |        19 |         0.0489 |        17 |      0.00016 | 0.00027 |
| Denoising AE        | METH body per-gene r        |        19 |         0.0479 |        15 |      0.0017  | 0.0022  |
| Denoising AE        | CNV per-gene ρ              |        19 |         0.15   |        17 |      1.9e-05 | 5.2e-05 |
| Denoising AE        | CNV balanced acc. (5-class) |        19 |         0.0236 |        16 |      0.00035 | 0.00053 |
| Denoising AE        | GEN per-gene AUROC          |        19 |        -0.0017 |         8 |      0.65    | 0.67    |
| Denoising AE        | EXPR per-patient r          |        19 |         0.0274 |        18 |      1.1e-05 | 3.2e-05 |
| MLP                 | EXPR per-gene r             |        19 |         0.0598 |        19 |      3.8e-06 | 1.4e-05 |
| MLP                 | METH promoter per-gene r    |        19 |         0.0302 |        17 |      9.5e-05 | 0.00021 |
| MLP                 | METH body per-gene r        |        19 |         0.0321 |        16 |      0.00027 | 0.00043 |
| MLP                 | CNV per-gene ρ              |        19 |         0.1031 |        15 |      0.00016 | 0.00027 |
| MLP                 | CNV balanced acc. (5-class) |        19 |        -0.0065 |         8 |      0.4     | 0.43    |
| MLP                 | GEN per-gene AUROC          |        19 |         0.0008 |        10 |      0.65    | 0.67    |
| MLP                 | EXPR per-patient r          |        19 |         0.014  |        18 |      3.8e-05 | 9e-05   |
| Ridge               | EXPR per-gene r             |        19 |         0.0295 |        19 |      3.8e-06 | 1.4e-05 |
| Ridge               | METH promoter per-gene r    |        19 |         0.0146 |        18 |      2.7e-05 | 6.7e-05 |
| Ridge               | METH body per-gene r        |        19 |         0.0146 |        15 |      0.0012  | 0.0016  |
| Ridge               | CNV per-gene ρ              |        19 |         0.0105 |        15 |      0.00016 | 0.00027 |
| Ridge               | CNV balanced acc. (5-class) |        19 |         0.0076 |        16 |      0.00044 | 0.00063 |
| Ridge               | GEN per-gene AUROC          |        19 |         0.0194 |        17 |      0.00029 | 0.00046 |
| Ridge               | EXPR per-patient r          |        19 |         0.0043 |        10 |      0.44    | 0.47    |
| PLS regression      | EXPR per-gene r             |        19 |         0.0261 |        19 |      3.8e-06 | 1.4e-05 |
| PLS regression      | METH promoter per-gene r    |        19 |         0.0156 |        16 |      0.00052 | 0.00073 |
| PLS regression      | METH body per-gene r        |        19 |         0.0161 |        16 |      0.002   | 0.0026  |
| PLS regression      | CNV per-gene ρ              |        19 |         0.0214 |        14 |      0.29    | 0.32    |
| PLS regression      | CNV balanced acc. (5-class) |        19 |        -0.0001 |         9 |      0.92    | 0.93    |
| PLS regression      | GEN per-gene AUROC          |        19 |         0.0203 |        13 |      0.49    | 0.52    |
| PLS regression      | EXPR per-patient r          |        19 |         0.006  |        10 |      0.29    | 0.32    |
| Random forest       | EXPR per-gene r             |        19 |         0.0814 |        15 |      0.00016 | 0.00027 |
| Random forest       | METH promoter per-gene r    |        19 |         0.0882 |        19 |      3.8e-06 | 1.4e-05 |
| Random forest       | METH body per-gene r        |        19 |         0.0765 |        16 |      9.5e-05 | 0.00021 |
| Random forest       | CNV per-gene ρ              |        19 |         0.2357 |        15 |      0.00016 | 0.00027 |
| Random forest       | CNV balanced acc. (5-class) |        19 |         0.1107 |        16 |      0.00044 | 0.00063 |
| Random forest       | GEN per-gene AUROC          |        19 |         0.0104 |        15 |      0.0082  | 0.01    |
| Random forest       | EXPR per-patient r          |        19 |         0.0128 |        19 |      3.8e-06 | 1.4e-05 |
| kNN                 | EXPR per-gene r             |        19 |         0.0852 |        19 |      3.8e-06 | 1.4e-05 |
| kNN                 | METH promoter per-gene r    |        19 |         0.1036 |        19 |      3.8e-06 | 1.4e-05 |
| kNN                 | METH body per-gene r        |        19 |         0.0999 |        19 |      3.8e-06 | 1.4e-05 |
| kNN                 | CNV per-gene ρ              |        19 |         0.2744 |        19 |      3.8e-06 | 1.4e-05 |
| kNN                 | CNV balanced acc. (5-class) |        19 |         0.0777 |        16 |      0.00054 | 0.00073 |
| kNN                 | GEN per-gene AUROC          |        19 |         0.0462 |        19 |      0.00013 | 0.00027 |
| kNN                 | EXPR per-patient r          |        19 |         0.0251 |        18 |      7.6e-06 | 2.3e-05 |
| Cohort mean (floor) | CNV balanced acc. (5-class) |        19 |         0.1241 |        16 |      0.00044 | 0.00063 |
| Cohort mean (floor) | GEN per-gene AUROC          |        19 |         0.1202 |        19 |      0.00013 | 0.00027 |
| Cohort mean (floor) | EXPR per-patient r          |        19 |         0.0357 |        19 |      3.8e-06 | 1.4e-05 |

## Paired patient bootstrap, Tier-1 medians (model space, B = 500)

delta = OmicsBridge minus model; p_boot_one_sided = share of bootstrap samples in which OmicsBridge is not better.

| model               | block         |   median |   ci_low |   ci_high |   delta_ob_minus_model |   delta_ci_low |   delta_ci_high | p_boot_one_sided   |
|:--------------------|:--------------|---------:|---------:|----------:|-----------------------:|---------------:|----------------:|:-------------------|
| TMO-Net             | EXPR          |   0.5849 |   0.554  |    0.61   |                 0.0836 |         0.0677 |          0.0985 | < 0.002            |
| TMO-Net             | METH_promoter |   0.6506 |   0.6049 |    0.6867 |                 0.0388 |         0.0256 |          0.0531 | < 0.002            |
| TMO-Net             | METH_body     |   0.5993 |   0.557  |    0.6312 |                 0.0482 |         0.0338 |          0.0643 | < 0.002            |
| TMO-Net             | CNV           |   0.4856 |   0.434  |    0.5312 |                 0.1122 |         0.0787 |          0.1455 | < 0.002            |
| GNN (patient graph) | EXPR          |   0.5222 |   0.4892 |    0.5504 |                 0.1447 |         0.1263 |          0.1678 | < 0.002            |
| GNN (patient graph) | METH_promoter |   0.5781 |   0.5412 |    0.6093 |                 0.1105 |         0.0977 |          0.1246 | < 0.002            |
| GNN (patient graph) | METH_body     |   0.5327 |   0.4966 |    0.5615 |                 0.1149 |         0.1036 |          0.1285 | < 0.002            |
| GNN (patient graph) | CNV           |   0.4749 |   0.4295 |    0.5123 |                 0.1235 |         0.0986 |          0.152  | < 0.002            |
| VAE                 | EXPR          |   0.5697 |   0.5258 |    0.5998 |                 0.099  |         0.0823 |          0.1209 | < 0.002            |
| VAE                 | METH_promoter |   0.6357 |   0.5952 |    0.6696 |                 0.0539 |         0.0396 |          0.0679 | < 0.002            |
| VAE                 | METH_body     |   0.5923 |   0.5556 |    0.6244 |                 0.0554 |         0.0428 |          0.0689 | < 0.002            |
| VAE                 | CNV           |   0.4833 |   0.439  |    0.5191 |                 0.1139 |         0.092  |          0.1438 | < 0.002            |
| Autoencoder         | EXPR          |   0.5511 |   0.5173 |    0.58   |                 0.1176 |         0.0988 |          0.1382 | < 0.002            |
| Autoencoder         | METH_promoter |   0.6115 |   0.5732 |    0.6454 |                 0.0775 |         0.0629 |          0.0932 | < 0.002            |
| Autoencoder         | METH_body     |   0.5652 |   0.5288 |    0.5964 |                 0.0827 |         0.0681 |          0.0994 | < 0.002            |
| Autoencoder         | CNV           |   0.4146 |   0.3678 |    0.4618 |                 0.1853 |         0.1443 |          0.222  | < 0.002            |
| Denoising AE        | EXPR          |   0.5607 |   0.5273 |    0.588  |                 0.1081 |         0.0898 |          0.1266 | < 0.002            |
| Denoising AE        | METH_promoter |   0.6308 |   0.589  |    0.6629 |                 0.0584 |         0.0445 |          0.0761 | < 0.002            |
| Denoising AE        | METH_body     |   0.5836 |   0.5448 |    0.6146 |                 0.064  |         0.0505 |          0.0794 | < 0.002            |
| Denoising AE        | CNV           |   0.4147 |   0.3678 |    0.4626 |                 0.1848 |         0.1442 |          0.2186 | < 0.002            |
| MLP                 | EXPR          |   0.5763 |   0.5439 |    0.6031 |                 0.0924 |         0.077  |          0.1112 | < 0.002            |
| MLP                 | METH_promoter |   0.6263 |   0.5871 |    0.6605 |                 0.0636 |         0.0491 |          0.0775 | < 0.002            |
| MLP                 | METH_body     |   0.5838 |   0.5484 |    0.6143 |                 0.0638 |         0.0518 |          0.0755 | < 0.002            |
| MLP                 | CNV           |   0.4745 |   0.428  |    0.512  |                 0.1244 |         0.0944 |          0.1563 | < 0.002            |
| Ridge               | EXPR          |   0.6527 |   0.6292 |    0.6733 |                 0.0155 |         0.0116 |          0.0194 | < 0.002            |
| Ridge               | METH_promoter |   0.6779 |   0.6436 |    0.7082 |                 0.0111 |         0.0058 |          0.0165 | < 0.002            |
| Ridge               | METH_body     |   0.6381 |   0.6065 |    0.6632 |                 0.0101 |         0.0049 |          0.0153 | < 0.002            |
| Ridge               | CNV           |   0.57   |   0.5252 |    0.6057 |                 0.0286 |         0.0105 |          0.0458 | < 0.002            |
| PLS regression      | EXPR          |   0.6478 |   0.6217 |    0.6699 |                 0.0205 |         0.0144 |          0.0259 | < 0.002            |
| PLS regression      | METH_promoter |   0.6778 |   0.6406 |    0.7085 |                 0.0116 |         0.0047 |          0.0182 | < 0.002            |
| PLS regression      | METH_body     |   0.6357 |   0.6037 |    0.6636 |                 0.0123 |         0.0057 |          0.0186 | < 0.002            |
| PLS regression      | CNV           |   0.5621 |   0.5223 |    0.5986 |                 0.0357 |         0.0155 |          0.0566 | < 0.002            |
| Random forest       | EXPR          |   0.5104 |   0.4695 |    0.5419 |                 0.1582 |         0.136  |          0.1847 | < 0.002            |
| Random forest       | METH_promoter |   0.5525 |   0.4951 |    0.6007 |                 0.1369 |         0.1059 |          0.1747 | < 0.002            |
| Random forest       | METH_body     |   0.5013 |   0.4477 |    0.544  |                 0.1461 |         0.1159 |          0.1816 | < 0.002            |
| Random forest       | CNV           |   0.3324 |   0.2849 |    0.3844 |                 0.2636 |         0.2198 |          0.3045 | < 0.002            |
| kNN                 | EXPR          |   0.4503 |   0.4095 |    0.4889 |                 0.2179 |         0.188  |          0.2472 | < 0.002            |
| kNN                 | METH_promoter |   0.5187 |   0.47   |    0.5688 |                 0.1703 |         0.1325 |          0.2078 | < 0.002            |
| kNN                 | METH_body     |   0.4795 |   0.4309 |    0.526  |                 0.1681 |         0.1335 |          0.2066 | < 0.002            |
| kNN                 | CNV           |   0.3048 |   0.2512 |    0.3575 |                 0.2939 |         0.2482 |          0.3419 | < 0.002            |

## OmicsBridge ablations (test; the final model was chosen on validation, scripts/21)

Tier 1

| model                                   |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV per-gene ρ |   CNV balanced acc. (5-class) |   GEN per-gene AUROC |   EXPR per-patient r |
|:----------------------------------------|------------------:|---------------------------:|-----------------------:|-----------------:|------------------------------:|---------------------:|---------------------:|
| OmicsBridge                             |             0.576 |                      0.684 |                  0.646 |            0.597 |                         0.381 |                0.62  |                0.861 |
| Network ensemble ×10 only (no RidgeCis) |             0.55  |                      0.666 |                  0.627 |            0.572 |                         0.409 |                0.62  |                0.83  |
| Transformer ×5 only                     |             0.546 |                      0.662 |                  0.623 |            0.567 |                         0.405 |                0.625 |                0.838 |
| Multi-omics VAE ×5 only                 |             0.546 |                      0.664 |                  0.623 |            0.554 |                         0.405 |                0.617 |                0.818 |
| RidgeCis only                           |             0.574 |                      0.684 |                  0.646 |            0.591 |                         0.37  |                0.592 |                0.879 |

Tier 2

| model                                   |   EXPR per-gene r |   METH promoter per-gene r |   METH body per-gene r |   CNV per-gene ρ |   CNV balanced acc. (5-class) |   GEN per-gene AUROC |   EXPR per-patient r |
|:----------------------------------------|------------------:|---------------------------:|-----------------------:|-----------------:|------------------------------:|---------------------:|---------------------:|
| OmicsBridge                             |             0.282 |                      0.407 |                  0.36  |            0.571 |                         0.374 |                0.624 |                0.804 |
| Network ensemble ×10 only (no RidgeCis) |             0.276 |                      0.399 |                  0.353 |            0.555 |                         0.387 |                0.624 |                0.797 |
| Transformer ×5 only                     |             0.267 |                      0.378 |                  0.334 |            0.552 |                         0.384 |                0.63  |                0.794 |
| Multi-omics VAE ×5 only                 |             0.277 |                      0.401 |                  0.354 |            0.544 |                         0.387 |                0.612 |                0.792 |
| RidgeCis only                           |             0.258 |                      0.361 |                  0.323 |            0.571 |                         0.37  |                0.601 |                0.781 |
