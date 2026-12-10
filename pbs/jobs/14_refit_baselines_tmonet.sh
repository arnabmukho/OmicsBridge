python -I scripts/12_refit_400.py > logs/refit400.out 2>&1; tail -n 2 logs/refit400.out
python -I scripts/07_baselines.py test --refit400 > logs/baselines_refit400.out 2>&1; tail -n 1 logs/baselines_refit400.out
python -I scripts/16_tmonet_baseline.py > logs/tmonet.out 2>&1; grep chosen logs/tmonet.out
