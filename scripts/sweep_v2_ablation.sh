#!/usr/bin/env bash
# Mean-collapse mitigation ablation on the selected s4 config (selection on VALIDATION only).
PY=../.venv/Scripts/python
C="--d 64 --head_hidden 256 --layers 2 --p_head 0.3 --label_smooth 0.1 --pw_cap 5"
$PY -I scripts/06_train.py --run a0_mse_only   $C --corr 0   --var 0
$PY -I scripts/06_train.py --run a1_corr_only  $C --corr 0.5 --var 0
$PY -I scripts/06_train.py --run a2_genew      $C --corr 0.5 --var 0.1 --gene_alpha 0.5
$PY -I scripts/06_train.py --run a3_corr1      $C --corr 1.0 --var 0.2
$PY -I scripts/06_train.py --run a4_nomask     $C --mask_prob 0
