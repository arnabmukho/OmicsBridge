#!/usr/bin/env bash
# Hyper-parameter sweep v1 (selection on VALIDATION only). Run from repo root.
PY=../.venv/Scripts/python
COMMON="--p_head 0.3 --label_smooth 0.1 --pw_cap 5"
$PY -I scripts/06_train.py --run s1_d64  --d 64  --head_hidden 256 $COMMON
$PY -I scripts/06_train.py --run s2_d128 --d 128 --head_hidden 512 $COMMON
$PY -I scripts/06_train.py --run s3_d64_reg --d 64 --head_hidden 256 --wd 0.1 --p_in 0.3 $COMMON
$PY -I scripts/06_train.py --run s4_d64_L2 --d 64 --head_hidden 256 --layers 2 $COMMON
