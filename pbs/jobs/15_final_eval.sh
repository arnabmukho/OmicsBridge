# final model (artifacts/final_spec_400.json) -> test evaluation, figures, benchmark table, CPTAC, embeddings demo, MOGONET
SPEC=artifacts/final_spec_400.json
cp $SPEC artifacts/final_spec.json
python -I scripts/write_specs.py link r1_tf_ridge_lr1e4_cis_refit400
python -I scripts/08_evaluate.py --run final > logs/eval_final.out 2>&1; tail -n 3 logs/eval_final.out
python -I scripts/11_benchmark_table.py final --refit400 > logs/bench.out 2>&1; head -n 14 logs/bench.out
python -I scripts/10_external_and_export.py final > logs/cptac_eval.out 2>&1; tail -n 12 logs/cptac_eval.out
if true; then
  python -I scripts/09_embeddings_demo.py final > logs/demo.out 2>&1; cat logs/demo.out
  python -I scripts/17_mogonet_baseline.py > logs/mogonet.out 2>&1; tail -n 5 logs/mogonet.out
fi
