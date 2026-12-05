#!/usr/bin/env bash
# Skip path: input dropout / masking strength (selection on VALIDATION only).
PY=../.venv/Scripts/python
C="--d 64 --head_hidden 256 --layers 2 --p_head 0.3 --label_smooth 0.1 --pw_cap 5 --corr 0.5 --var 0 --skip_rank 128"
$PY -I scripts/06_train.py --run k5_pin0      $C --p_in 0.0
$PY -I scripts/06_train.py --run k6_pin0_m25  $C --p_in 0.0 --mask_prob 0.25
$PY -I scripts/06_train.py --run k7_pin01_pat40 $C --p_in 0.1 --patience 40
