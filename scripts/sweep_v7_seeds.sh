#!/usr/bin/env bash
# v7: seeds for the two best configs (r1 transformer, r3 MAE), for ensembling (VALIDATION only).
PY=../.venv/Scripts/python
COM="--label_smooth 0.1 --pw_cap 5 --corr 0.5 --var 0 --p_in 0 --patience 30 --ridge_init 1000 --lr 1e-4"
T="--arch transformer --d 64 --head_hidden 256 --layers 2 --p_head 0.3 --skip_rank 128"
for s in 1 2 3 4; do
  $PY -I scripts/06_train.py --run r1_s$s $T $COM --seed $s
  $PY -I scripts/06_train.py --run r3_s$s --arch mae --skip_rank 128 $COM --seed $s
done
