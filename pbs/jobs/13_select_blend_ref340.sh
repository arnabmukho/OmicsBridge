# ---- VALIDATION-only selection reports (340 fits, 60 val)
SEL_OUT=sel_ens_seeds.csv python -I scripts/select_run.py "r1_tf_ridge_lr1e4+r1_s1+r1_s2+r1_s3+r1_s4+r3_mae_ridge_lr1e4+r3_s1+r3_s2+r3_s3+r3_s4:permod" r1_tf_ridge_lr1e4:permod r3_mae_ridge_lr1e4:permod > logs/sel_ens_seeds.out 2>&1; cat logs/sel_ens_seeds.out | tail -n 5
SEL_OUT=sel_cis_val.csv python -I scripts/select_run.py "r1_tf_ridge_lr1e4_cis+r1_s1_cis+r1_s2_cis+r1_s3_cis+r1_s4_cis+r3_mae_ridge_lr1e4_cis+r3_s1_cis+r3_s2_cis+r3_s3_cis+r3_s4_cis:permod" "r1_tf_ridge_lr1e4+r1_s1+r1_s2+r1_s3+r1_s4+r3_mae_ridge_lr1e4+r3_s1+r3_s2+r3_s3+r3_s4:permod" > logs/sel_cis_val.out 2>&1; tail -n 4 logs/sel_cis_val.out
python -I scripts/ridge_val_reference.py > logs/ridge_val_reference.out 2>&1 || true
python -I scripts/write_specs.py 340
# ---- RidgeCis blend weights on VALIDATION
python -I scripts/15_select_blend.py > logs/blend_v1.out 2>&1; cat logs/blend_v1.out
# ---- 340-patient reference evaluation (gives the out-of-sample GEN thresholds; not used for any decision)
cp artifacts/final_spec_340.json artifacts/final_spec.json
python -I scripts/write_specs.py link r1_tf_ridge_lr1e4_cis
python -I scripts/08_evaluate.py --run final > logs/eval_ref340.out 2>&1; tail -n 3 logs/eval_ref340.out
cp artifacts/gen_thresholds.json artifacts/gen_thresholds_340val.json
mkdir -p results/ref340 && for f in eval_final_test.csv eval_final_test.json eval_final_val.json diagnostics_final.json modality_importance_final.csv modality_gain_final.csv saturation_final.json; do mv results/$f results/ref340/; done
rm -rf figures/final_340ref && mv figures/final figures/final_340ref
