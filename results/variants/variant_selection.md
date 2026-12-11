# Which OmicsBridge approach is best? (validation only, n = 60; trained on 340)

Criterion: median per-gene Spearman (model space), mean over tasks per modality, then over modalities; overall = mean of Tier 1 and Tier 2. Scores are repeated 2-fold cross-fitted inside validation (10 random halvings; blend weights chosen on one half, scored on the other). Test set not used.

## Ranking

| variant                                    |   overall_crossfit |   overall_crossfit_sd |   tier1_crossfit |   tier2_crossfit |   overall_full_val |
|:-------------------------------------------|-------------------:|----------------------:|-----------------:|-----------------:|-------------------:|
| Blend: Ensemble+cis x10 + RidgeCis (final) |             0.3772 |                0.0131 |           0.3985 |           0.3559 |             0.3755 |
| Blend: Ensemble x10 + RidgeCis             |             0.3756 |                0.0132 |           0.3966 |           0.3546 |             0.3746 |
| Ensemble+cis x10                           |             0.3709 |                0.0132 |           0.391  |           0.3508 |             0.3664 |
| Multi-AE+cis x5                            |             0.3677 |                0.0132 |           0.388  |           0.3474 |             0.3627 |
| Transformer+cis x5                         |             0.3659 |                0.0128 |           0.3862 |           0.3455 |             0.3616 |
| Ensemble x10                               |             0.3648 |                0.0136 |           0.3845 |           0.3452 |             0.3601 |
| RidgeCis                                   |             0.3618 |                0.0116 |           0.3832 |           0.3404 |             0.3608 |
| Multi-AE x5                                |             0.3614 |                0.0136 |           0.3812 |           0.3417 |             0.3567 |
| Transformer x5                             |             0.3597 |                0.0133 |           0.3796 |           0.3397 |             0.3558 |
| Ridge                                      |             0.3555 |                0.0124 |           0.3753 |           0.3357 |             0.3546 |
| Transformer+cis x1                         |             0.3546 |                0.0115 |           0.3763 |           0.3329 |             0.351  |
| Multi-AE+cis x1                            |             0.3534 |                0.0129 |           0.3749 |           0.3319 |             0.3489 |
| Transformer x1                             |             0.3505 |                0.0134 |           0.37   |           0.3309 |             0.348  |
| Multi-AE x1                                |             0.3466 |                0.0133 |           0.3677 |           0.3254 |             0.3428 |

## Per tier and target modality (cross-fitted)

| variant                                    |   (1, 'CNV') |   (1, 'EXPR') |   (1, 'GEN') |   (1, 'METH') |   (2, 'CNV') |   (2, 'EXPR') |   (2, 'GEN') |   (2, 'METH') |
|:-------------------------------------------|-------------:|--------------:|-------------:|--------------:|-------------:|--------------:|-------------:|--------------:|
| Blend: Ensemble+cis x10 + RidgeCis (final) |       0.5111 |        0.5048 |       0.0877 |        0.4903 |       0.4601 |        0.4393 |       0.0836 |        0.4406 |
| Blend: Ensemble x10 + RidgeCis             |       0.5088 |        0.5036 |       0.084  |        0.49   |       0.4569 |        0.4382 |       0.0829 |        0.4405 |
| Ensemble+cis x10                           |       0.4941 |        0.4957 |       0.0883 |        0.4859 |       0.4485 |        0.4335 |       0.0839 |        0.4372 |
| Multi-AE+cis x5                            |       0.4848 |        0.4913 |       0.0903 |        0.4855 |       0.4381 |        0.4292 |       0.0859 |        0.4363 |
| Transformer+cis x5                         |       0.4935 |        0.4917 |       0.0848 |        0.4748 |       0.4494 |        0.4277 |       0.08   |        0.4252 |
| Ensemble x10                               |       0.485  |        0.4851 |       0.0877 |        0.48   |       0.4394 |        0.4246 |       0.0834 |        0.4334 |
| RidgeCis                                   |       0.5053 |        0.4953 |       0.0649 |        0.4674 |       0.4539 |        0.4267 |       0.07   |        0.4112 |
| Multi-AE x5                                |       0.4733 |        0.4821 |       0.0893 |        0.48   |       0.4269 |        0.4218 |       0.0844 |        0.4337 |
| Transformer x5                             |       0.4868 |        0.4779 |       0.0855 |        0.4683 |       0.4427 |        0.415  |       0.0812 |        0.4199 |
| Ridge                                      |       0.4921 |        0.4854 |       0.0625 |        0.4613 |       0.4442 |        0.4193 |       0.0689 |        0.4103 |
| Transformer+cis x1                         |       0.4848 |        0.4838 |       0.076  |        0.4607 |       0.4393 |        0.4193 |       0.0707 |        0.4022 |
| Multi-AE+cis x1                            |       0.4699 |        0.4712 |       0.0887 |        0.4697 |       0.4219 |        0.4026 |       0.0831 |        0.4199 |
| Transformer x1                             |       0.4784 |        0.4695 |       0.0839 |        0.448  |       0.4343 |        0.4061 |       0.0795 |        0.4037 |
| Multi-AE x1                                |       0.4602 |        0.4616 |       0.0849 |        0.4642 |       0.4122 |        0.3949 |       0.0792 |        0.4155 |

## Paired comparison: **Blend: Ensemble+cis x10 + RidgeCis (final)** vs every other variant

halves_best_wins: of the 2R validation halves, how many score higher for the best variant. task_targets_best_wins: of the 76 (task, target) pairs, how many score higher (Wilcoxon signed-rank p over those pairs).

| vs                             |   delta_overall |   halves_best_wins |   halves |   task_targets_best_wins |   task_targets |   wilcoxon_p_tasks |
|:-------------------------------|----------------:|-------------------:|---------:|-------------------------:|---------------:|-------------------:|
| Transformer x1                 |          0.0267 |                 20 |       20 |                       72 |             76 |            1.8e-13 |
| Transformer x5                 |          0.0175 |                 20 |       20 |                       63 |             76 |            1.8e-11 |
| Multi-AE x1                    |          0.0306 |                 20 |       20 |                       66 |             76 |            1.3e-12 |
| Multi-AE x5                    |          0.0158 |                 20 |       20 |                       60 |             76 |            1.4e-09 |
| Ensemble x10                   |          0.0124 |                 20 |       20 |                       62 |             76 |            3.4e-10 |
| Transformer+cis x1             |          0.0226 |                 20 |       20 |                       74 |             76 |            4.4e-14 |
| Transformer+cis x5             |          0.0113 |                 20 |       20 |                       68 |             76 |            3.7e-12 |
| Multi-AE+cis x1                |          0.0238 |                 20 |       20 |                       62 |             76 |            7.7e-12 |
| Multi-AE+cis x5                |          0.0095 |                 20 |       20 |                       56 |             76 |            1.1e-07 |
| Ensemble+cis x10               |          0.0063 |                 20 |       20 |                       56 |             76 |            3.5e-07 |
| RidgeCis                       |          0.0154 |                 20 |       20 |                       71 |             76 |            8.1e-13 |
| Ridge                          |          0.0217 |                 20 |       20 |                       74 |             76 |            4.1e-14 |
| Blend: Ensemble x10 + RidgeCis |          0.0016 |                 19 |       20 |                       55 |             76 |            6.8e-06 |

**Selected approach: Blend: Ensemble+cis x10 + RidgeCis (final).**
