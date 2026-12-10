# Architecture benchmark (train 340 / select on val 60 / test 94)

## GEN+CNV+METH->EXPR

| model | val score | EXPR_gene_r(TPM) |
|---|---|---|
| blend ridge_cis+mlp | 0.652 | 0.580 |
| blend ridge_cis+cis_resmlp | 0.652 | 0.588 |
| blend ridge_cis+snn | 0.651 | 0.577 |
| blend ridge_cis+dual_ae | 0.650 | 0.573 |
| blend ridge_cis+tabm | 0.649 | 0.579 |
| blend ridge_cis+resmlp | 0.649 | 0.580 |
| blend ridge_cis+moe | 0.648 | 0.574 |
| blend ridge_cis+cis_dual | 0.648 | 0.574 |
| cis_dual | 0.647 | 0.569 |
| cis_ridge | 0.646 | 0.576 |
| blend ridge_cis+cis_ridge | 0.646 | 0.576 |
| blend ridge_cis+stack_dual | 0.646 | 0.572 |
| blend ridge_cis+stack_tabm | 0.645 | 0.574 |
| ridge_cis (closed form) | 0.645 | 0.575 |
| blend ridge_cis+cis_stack | 0.645 | 0.575 |
| blend ridge_cis+stack_resmlp | 0.645 | 0.575 |
| cis_resmlp | 0.639 | 0.571 |
| stack_dual | 0.631 | 0.544 |
| stack_tabm | 0.630 | 0.550 |
| cis_stack | 0.628 | 0.564 |
| ridge | 0.628 | 0.556 |
| krr_rbf | 0.623 | 0.532 |
| resmlp | 0.623 | 0.543 |
| stack_resmlp | 0.620 | 0.554 |
| snn | 0.599 | 0.478 |
| mlp | 0.588 | 0.490 |
| moe | 0.565 | 0.458 |
| tabm | 0.541 | 0.433 |
| dual_ae | 0.534 | 0.399 |

## GEN+CNV+EXPR->METH

| model | val score | METH_promoter_gene_r(beta) | METH_body_gene_r(beta) |
|---|---|---|---|
| blend ridge_cis+cis_resmlp | 0.634 | 0.686 | 0.650 |
| blend ridge_cis+snn | 0.629 | 0.681 | 0.644 |
| blend ridge_cis+resmlp | 0.628 | 0.680 | 0.643 |
| blend ridge_cis+mlp | 0.628 | 0.682 | 0.646 |
| blend ridge_cis+tabm | 0.626 | 0.680 | 0.644 |
| blend ridge_cis+dual_ae | 0.626 | 0.677 | 0.640 |
| blend ridge_cis+moe | 0.625 | 0.680 | 0.643 |
| blend ridge_cis+cis_dual | 0.622 | 0.671 | 0.633 |
| blend ridge_cis+stack_tabm | 0.622 | 0.677 | 0.640 |
| cis_dual | 0.621 | 0.662 | 0.623 |
| cis_ridge | 0.621 | 0.675 | 0.637 |
| blend ridge_cis+cis_ridge | 0.621 | 0.675 | 0.637 |
| ridge_cis (closed form) | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+cis_stack | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+stack_resmlp | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+stack_dual | 0.620 | 0.675 | 0.638 |
| cis_resmlp | 0.614 | 0.662 | 0.627 |
| stack_tabm | 0.612 | 0.668 | 0.631 |
| stack_dual | 0.607 | 0.662 | 0.626 |
| ridge | 0.607 | 0.661 | 0.626 |
| resmlp | 0.606 | 0.645 | 0.611 |
| cis_stack | 0.605 | 0.657 | 0.622 |
| stack_resmlp | 0.602 | 0.657 | 0.621 |
| krr_rbf | 0.597 | 0.645 | 0.613 |
| snn | 0.583 | 0.620 | 0.580 |
| mlp | 0.572 | 0.619 | 0.585 |
| tabm | 0.548 | 0.592 | 0.553 |
| moe | 0.547 | 0.580 | 0.545 |
| dual_ae | 0.533 | 0.557 | 0.519 |

## GEN+METH+EXPR->CNV

| model | val score | CNV_bacc5 | CNV_gene_rho |
|---|---|---|---|
| blend ridge_cis+cis_resmlp | 0.297 | 0.375 | 0.582 |
| blend ridge_cis+dual_ae | 0.296 | 0.376 | 0.605 |
| blend ridge_cis+cis_dual | 0.294 | 0.398 | 0.612 |
| blend ridge_cis+resmlp | 0.293 | 0.391 | 0.610 |
| blend ridge_cis+tabm | 0.292 | 0.394 | 0.606 |
| blend ridge_cis+mlp | 0.292 | 0.390 | 0.610 |
| cis_ridge | 0.292 | 0.391 | 0.608 |
| blend ridge_cis+cis_ridge | 0.292 | 0.391 | 0.608 |
| blend ridge_cis+moe | 0.291 | 0.379 | 0.602 |
| blend ridge_cis+cis_stack | 0.289 | 0.390 | 0.609 |
| blend ridge_cis+snn | 0.288 | 0.394 | 0.597 |
| cis_dual | 0.288 | 0.394 | 0.589 |
| blend ridge_cis+stack_resmlp | 0.287 | 0.390 | 0.612 |
| blend ridge_cis+stack_tabm | 0.285 | 0.387 | 0.615 |
| blend ridge_cis+stack_dual | 0.285 | 0.393 | 0.616 |
| ridge_cis (closed form) | 0.284 | 0.392 | 0.615 |
| cis_stack | 0.284 | 0.386 | 0.584 |
| stack_resmlp | 0.278 | 0.382 | 0.570 |
| stack_tabm | 0.276 | 0.375 | 0.584 |
| cis_resmlp | 0.275 | 0.362 | 0.487 |
| stack_dual | 0.274 | 0.384 | 0.595 |
| ridge | 0.273 | 0.389 | 0.592 |
| resmlp | 0.265 | 0.379 | 0.525 |
| krr_rbf | 0.258 | 0.360 | 0.527 |
| dual_ae | 0.254 | 0.333 | 0.370 |
| mlp | 0.252 | 0.366 | 0.466 |
| tabm | 0.244 | 0.366 | 0.403 |
| snn | 0.237 | 0.382 | 0.468 |
| moe | 0.216 | 0.315 | 0.305 |

## CNV+METH+EXPR->GEN

| model | val score | GEN_auroc |
|---|---|---|
| blend ridge_cis+stack_dual | 0.072 | 0.600 |
| stack_dual | 0.071 | 0.597 |
| blend ridge_cis+dual_ae | 0.070 | 0.636 |
| blend ridge_cis+tabm | 0.070 | 0.654 |
| blend ridge_cis+cis_stack | 0.069 | 0.656 |
| cis_stack | 0.068 | 0.653 |
| blend ridge_cis+mlp | 0.068 | 0.644 |
| blend ridge_cis+stack_resmlp | 0.067 | 0.659 |
| blend ridge_cis+cis_dual | 0.066 | 0.640 |
| cis_dual | 0.066 | 0.641 |
| stack_resmlp | 0.066 | 0.655 |
| tabm | 0.066 | 0.658 |
| blend ridge_cis+stack_tabm | 0.065 | 0.624 |
| mlp | 0.065 | 0.627 |
| blend ridge_cis+moe | 0.064 | 0.608 |
| stack_tabm | 0.062 | 0.628 |
| dual_ae | 0.059 | 0.607 |
| krr_rbf | 0.058 | 0.608 |
| moe | 0.057 | 0.571 |
| blend ridge_cis+cis_ridge | 0.057 | 0.619 |
| blend ridge_cis+cis_resmlp | 0.057 | 0.637 |
| blend ridge_cis+snn | 0.056 | 0.628 |
| cis_ridge | 0.056 | 0.619 |
| ridge_cis (closed form) | 0.055 | 0.597 |
| blend ridge_cis+resmlp | 0.055 | 0.597 |
| ridge | 0.053 | 0.611 |
| cis_resmlp | 0.052 | 0.636 |
| snn | 0.050 | 0.631 |
| resmlp | 0.048 | 0.634 |
