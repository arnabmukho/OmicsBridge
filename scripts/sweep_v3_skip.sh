#!/usr/bin/env bash
# Linear skip-path sweep on the a1 config (selection on VALIDATION only).
PY=../.venv/Scripts/python
C="--d 64 --head_hidden 256 --layers 2 --p_head 0.3 --label_smooth 0.1 --pw_cap 5 --corr 0.5 --var 0"
$PY -I scripts/06_train.py --run k1_skip64   $C --skip_rank 64
$PY -I scripts/06_train.py --run k2_skip128  $C --skip_rank 128
$PY -I scripts/06_train.py --run k3_skip256  $C --skip_rank 256
$PY -I scripts/06_train.py --run k4_skip128_wd02 $C --skip_rank 128 --wd 0.2
