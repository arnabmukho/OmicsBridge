#!/usr/bin/env bash
# v5: metric-based stopping + per-modality checkpoints; transformer vs multi-autoencoder (VALIDATION only).
PY=../.venv/Scripts/python
COM="--label_smooth 0.1 --pw_cap 5 --corr 0.5 --var 0 --p_in 0 --patience 30"
T="--arch transformer --d 64 --head_hidden 256 --layers 2 --p_head 0.3 --skip_rank 128"
$PY -I scripts/06_train.py --run m0_tf_metric   $T $COM
$PY -I scripts/06_train.py --run m1_mae_skip    --arch mae --skip_rank 128 $COM
$PY -I scripts/06_train.py --run m2_mae_noskip  --arch mae --skip_rank 0 $COM
$PY -I scripts/06_train.py --run m3_mae_l256_al05 --arch mae --skip_rank 128 --latent 256 --align_w 0.5 $COM
$PY -I scripts/06_train.py --run m4_mae_small   --arch mae --skip_rank 128 --hidden 512 --p_drop 0.3 $COM
