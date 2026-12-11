# Clinical endpoints: test AUROC (n_test per endpoint in clinical_benchmark.csv)

All methods trained on the 400 development patients with a known endpoint; 95% CIs and paired p-values (share of 1000 patient bootstraps in which the OmicsBridge embedding is not better) are in clinical_benchmark.csv.

| method                     |   death_2y |   hpv_p16 |   new_tumor_event |   nodal_N+ |   mean AUROC |
|:---------------------------|-----------:|----------:|------------------:|-----------:|-------------:|
| VAE embedding + LR         |      0.738 |     1     |             0.57  |      0.573 |        0.72  |
| OmicsBridge embedding + LR |      0.697 |     0.987 |             0.51  |      0.597 |        0.698 |
| TMO-Net embedding + LR     |      0.639 |     0.961 |             0.554 |      0.579 |        0.683 |
| PCA-50 + LR                |      0.673 |     0.987 |             0.465 |      0.591 |        0.679 |
| PCA-50 + random forest     |      0.68  |     0.948 |             0.544 |      0.488 |        0.665 |
| PCA-50 + RBF-SVM           |      0.677 |     0.987 |             0.465 |      0.505 |        0.659 |
| MOGONET                    |      0.52  |     0.935 |             0.499 |      0.669 |        0.656 |
