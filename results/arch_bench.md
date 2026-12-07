# Architecture benchmark (train 340 / select on val 60 / test 94)

## GEN+CNV+METH->EXPR

| model | val score | EXPR_gene_r(TPM) |
|---|---|---|
| blend ridge_cis+cis_resmlp | 0.650 | 0.584 |
| blend ridge_cis+dual_ae | 0.650 | 0.573 |
| blend ridge_cis+cis_dual | 0.648 | 0.574 |
| cis_dual | 0.647 | 0.569 |
| blend ridge_cis+resmlp | 0.646 | 0.578 |
| cis_ridge | 0.646 | 0.576 |
| blend ridge_cis+cis_ridge | 0.646 | 0.576 |
| blend ridge_cis+stack_dual | 0.646 | 0.572 |
| ridge_cis (closed form) | 0.645 | 0.575 |
| blend ridge_cis+cis_stack | 0.645 | 0.575 |
| blend ridge_cis+stack_resmlp | 0.645 | 0.575 |
| cis_resmlp | 0.637 | 0.563 |
| stack_dual | 0.631 | 0.544 |
| cis_stack | 0.630 | 0.559 |
| stack_tabm | 0.628 | 0.556 |
| ridge | 0.628 | 0.556 |
| krr_rbf | 0.623 | 0.532 |
| stack_resmlp | 0.622 | 0.550 |
| resmlp | 0.620 | 0.539 |
| snn | 0.596 | 0.479 |
| mlp | 0.589 | 0.484 |
| moe | 0.559 | 0.446 |
| tabm | 0.548 | 0.416 |
| dual_ae | 0.534 | 0.399 |

## GEN+CNV+EXPR->METH

| model | val score | METH_promoter_gene_r(beta) | METH_body_gene_r(beta) |
|---|---|---|---|
| blend ridge_cis+cis_resmlp | 0.628 | 0.680 | 0.645 |
| blend ridge_cis+resmlp | 0.626 | 0.679 | 0.643 |
| blend ridge_cis+dual_ae | 0.626 | 0.677 | 0.640 |
| blend ridge_cis+cis_dual | 0.622 | 0.671 | 0.633 |
| cis_dual | 0.621 | 0.662 | 0.623 |
| cis_ridge | 0.621 | 0.675 | 0.638 |
| blend ridge_cis+cis_ridge | 0.621 | 0.675 | 0.638 |
| ridge_cis (closed form) | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+stack_dual | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+cis_stack | 0.620 | 0.675 | 0.638 |
| blend ridge_cis+stack_resmlp | 0.620 | 0.675 | 0.638 |
| stack_tabm | 0.612 | 0.664 | 0.627 |
| cis_resmlp | 0.611 | 0.657 | 0.626 |
| cis_stack | 0.609 | 0.660 | 0.622 |
| stack_dual | 0.607 | 0.662 | 0.626 |
| ridge | 0.607 | 0.661 | 0.626 |
| stack_resmlp | 0.605 | 0.655 | 0.619 |
| resmlp | 0.601 | 0.642 | 0.611 |
| krr_rbf | 0.597 | 0.645 | 0.613 |
| snn | 0.581 | 0.622 | 0.579 |
| mlp | 0.574 | 0.615 | 0.582 |
| moe | 0.544 | 0.582 | 0.552 |
| tabm | 0.537 | 0.581 | 0.540 |
| dual_ae | 0.533 | 0.557 | 0.519 |

## GEN+METH+EXPR->CNV

| model | val score | CNV_bacc5 | CNV_gene_rho |
|---|---|---|---|
| blend ridge_cis+cis_resmlp | 0.299 | 0.372 | 0.595 |
| blend ridge_cis+resmlp | 0.297 | 0.370 | 0.586 |
| blend ridge_cis+dual_ae | 0.296 | 0.376 | 0.605 |
| blend ridge_cis+cis_dual | 0.294 | 0.398 | 0.612 |
| cis_ridge | 0.292 | 0.391 | 0.608 |
| blend ridge_cis+cis_ridge | 0.292 | 0.391 | 0.608 |
| blend ridge_cis+cis_stack | 0.290 | 0.391 | 0.612 |
| blend ridge_cis+stack_resmlp | 0.288 | 0.387 | 0.609 |
| cis_dual | 0.288 | 0.394 | 0.589 |
| cis_stack | 0.287 | 0.389 | 0.589 |
| blend ridge_cis+stack_dual | 0.285 | 0.393 | 0.616 |
| ridge_cis (closed form) | 0.284 | 0.392 | 0.615 |
| stack_resmlp | 0.281 | 0.384 | 0.575 |
| stack_tabm | 0.278 | 0.381 | 0.588 |
| cis_resmlp | 0.274 | 0.357 | 0.507 |
| stack_dual | 0.274 | 0.384 | 0.595 |
| ridge | 0.273 | 0.389 | 0.592 |
| resmlp | 0.268 | 0.353 | 0.472 |
| krr_rbf | 0.258 | 0.360 | 0.527 |
| mlp | 0.255 | 0.388 | 0.451 |
| dual_ae | 0.254 | 0.333 | 0.370 |
| tabm | 0.253 | 0.370 | 0.418 |
| snn | 0.241 | 0.385 | 0.478 |
| moe | 0.209 | 0.329 | 0.307 |

## CNV+METH+EXPR->GEN

| model | val score | GEN_auroc |
|---|---|---|
| blend ridge_cis+stack_dual | 0.072 | 0.600 |
| stack_dual | 0.071 | 0.597 |
| blend ridge_cis+dual_ae | 0.070 | 0.636 |
| blend ridge_cis+stack_resmlp | 0.070 | 0.661 |
| stack_resmlp | 0.069 | 0.661 |
| mlp | 0.068 | 0.626 |
| blend ridge_cis+cis_stack | 0.067 | 0.658 |
| blend ridge_cis+cis_dual | 0.066 | 0.640 |
| cis_dual | 0.066 | 0.641 |
| cis_stack | 0.065 | 0.660 |
| tabm | 0.062 | 0.629 |
| blend ridge_cis+cis_resmlp | 0.061 | 0.611 |
| blend ridge_cis+resmlp | 0.060 | 0.607 |
| stack_tabm | 0.060 | 0.590 |
| dual_ae | 0.059 | 0.607 |
| moe | 0.058 | 0.654 |
| krr_rbf | 0.058 | 0.608 |
| blend ridge_cis+cis_ridge | 0.057 | 0.619 |
| cis_ridge | 0.056 | 0.619 |
| ridge_cis (closed form) | 0.055 | 0.597 |
| cis_resmlp | 0.053 | 0.627 |
| ridge | 0.053 | 0.611 |
| resmlp | 0.051 | 0.616 |
| snn | 0.050 | 0.620 |
