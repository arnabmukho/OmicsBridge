# Architecture benchmark (train 340 / select on val 60 / test 94)

## GEN+CNV+METH->EXPR

| model | val score | EXPR_gene_r(TPM) |
|---|---|---|
| cis_ridge | 0.646 | 0.576 |
| cis_resmlp | 0.637 | 0.564 |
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

## GEN+CNV+EXPR->METH

| model | val score | METH_promoter_gene_r(beta) | METH_body_gene_r(beta) |
|---|---|---|---|
| cis_ridge | 0.620 | 0.675 | 0.638 |
| stack_tabm | 0.612 | 0.664 | 0.627 |
| cis_resmlp | 0.612 | 0.659 | 0.627 |
| cis_stack | 0.609 | 0.659 | 0.622 |
| ridge | 0.607 | 0.661 | 0.626 |
| stack_resmlp | 0.605 | 0.655 | 0.619 |
| resmlp | 0.601 | 0.642 | 0.611 |
| krr_rbf | 0.597 | 0.645 | 0.613 |
| snn | 0.581 | 0.622 | 0.579 |
| mlp | 0.574 | 0.615 | 0.582 |
| moe | 0.544 | 0.582 | 0.552 |
| tabm | 0.537 | 0.581 | 0.540 |

## GEN+METH+EXPR->CNV

| model | val score | CNV_bacc5 | CNV_gene_rho |
|---|---|---|---|
| cis_ridge | 0.292 | 0.392 | 0.609 |
| cis_stack | 0.287 | 0.389 | 0.588 |
| stack_resmlp | 0.281 | 0.384 | 0.575 |
| stack_tabm | 0.278 | 0.381 | 0.588 |
| cis_resmlp | 0.274 | 0.357 | 0.507 |
| ridge | 0.273 | 0.389 | 0.592 |
| resmlp | 0.268 | 0.353 | 0.472 |
| krr_rbf | 0.258 | 0.360 | 0.527 |
| mlp | 0.255 | 0.388 | 0.451 |
| tabm | 0.253 | 0.370 | 0.418 |
| snn | 0.241 | 0.385 | 0.478 |
| moe | 0.209 | 0.329 | 0.307 |

## CNV+METH+EXPR->GEN

| model | val score | GEN_auroc |
|---|---|---|
| stack_resmlp | 0.069 | 0.661 |
| mlp | 0.068 | 0.626 |
| cis_stack | 0.065 | 0.661 |
| tabm | 0.062 | 0.629 |
| stack_tabm | 0.060 | 0.590 |
| moe | 0.058 | 0.654 |
| krr_rbf | 0.058 | 0.608 |
| cis_resmlp | 0.053 | 0.625 |
| cis_ridge | 0.053 | 0.614 |
| ridge | 0.053 | 0.611 |
| resmlp | 0.051 | 0.616 |
| snn | 0.050 | 0.620 |
