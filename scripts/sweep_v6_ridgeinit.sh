#!/usr/bin/env bash
# v6: ridge-initialised skip path (both architectures), metric stopping (VALIDATION only).
PY=../.venv/Scripts/python
COM="--label_smooth 0.1 --pw_cap 5 --corr 0.5 --var 0 --p_in 0 --patience 30 --ridge_init 1000"
T="--arch transformer --d 64 --head_hidden 256 --layers 2 --p_head 0.3 --skip_rank 128"
$PY -I scripts/06_train.py --run r0_tf_ridge      $T $COM
$PY -I scripts/06_train.py --run r1_tf_ridge_lr1e4 $T $COM --lr 1e-4
$PY -I scripts/06_train.py --run r2_mae_ridge     --arch mae --skip_rank 128 $COM
$PY -I scripts/06_train.py --run r3_mae_ridge_lr1e4 --arch mae --skip_rank 128 $COM --lr 1e-4
