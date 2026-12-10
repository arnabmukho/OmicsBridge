"""Step 10: benchmark comparison table (TEST set, identical splits, native-space headline metrics).
Inputs: results/eval_<run>_test.csv (OmicsBridge), results/baselines_test.json (mean/ridge/kNN/AE).
Also writes model-space vs native-space comparison for OmicsBridge's 4 "3->1" tasks.
Outputs: results/benchmark_long.csv, results/benchmark_table.md
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = next((x for x in sys.argv[1:] if not x.startswith("--")), "final")
bf = ROOT / "results/baselines_test_refit400.json"
REFIT = "--refit400" in sys.argv
b = json.loads((bf if REFIT else ROOT / "results/baselines_test.json").read_text())
gf = ROOT / "results/gnn_test_refit400.json"          # graph baseline (scripts/20_gnn_baseline.py), refit protocol
if REFIT and gf.exists():
    for task, v in json.loads(gf.read_text()).items():
        b[task]["gnn"] = v
t = pd.read_csv(ROOT / f"results/eval_{run}_test.csv").set_index("task")
COLS = ["EXPR_gene_r(TPM)", "EXPR_patient_r(TPM)", "METH_promoter_gene_r(beta)", "METH_body_gene_r(beta)",
        "CNV_bacc5", "CNV_gene_rho", "GEN_auroc"]
NAMES = {"mean": "Cohort mean (floor)", "ridge": "Ridge", "knn": "kNN", "vanilla_ae": "Vanilla AE", "tmonet": "TMO-Net", "gnn": "GNN (patient graph)", "OmicsBridge": "OmicsBridge"}
rows = []
for task, r in b.items():
    for m, v in r.items():
        rows.append({"task": task, "model": m, **{k: x for k, x in v.items() if k in COLS}})
    rows.append({"task": task, "model": "OmicsBridge", **{k: t.loc[task, k] for k in COLS if k in t.columns}})
d = pd.DataFrame(rows); d["tier"] = d.task.map(t.tier)
d.to_csv(ROOT / "results/benchmark_long.csv", index=False)


def fmt(df):
    df = df.rename(index=NAMES).round(3)
    return df.to_markdown(floatfmt=".3f")


out = ["# Benchmark (TCGA-HNSC test set, n = 94; hyper-parameters chosen on validation only; all models trained on " + ("400 (train+val)" if REFIT else "340 (train)") + " patients)\n",
       "Median over tasks of each task's headline metric. Continuous metrics are per-gene medians in native space "
       "(TPM, beta); CNV = 5-class balanced accuracy and per-gene Spearman of the expected state; GEN = median per-gene AUROC.\n",
       "## Tier 1 (14 tasks; vanilla AE trained only for these)\n", fmt(d[d.tier == 1].groupby("model")[COLS].median()),
       "\n## Tier 2 (36 tasks)\n", fmt(d[(d.tier == 2) & (d.model != "vanilla_ae")].groupby("model")[COLS].median())]
for task in ["GEN+CNV+METH->EXPR", "GEN+CNV+EXPR->METH", "GEN+METH+EXPR->CNV", "CNV+METH+EXPR->GEN"]:
    x = d[d.task == task].set_index("model")[COLS].dropna(axis=1, how="all")
    out += [f"\n## {task}\n", fmt(x)]
ev = json.loads((ROOT / f"results/eval_{run}_test.json").read_text())
ms = []
for task, blk, nat in [("GEN+CNV+METH->EXPR", "EXPR", "native_log2tpm"), ("GEN+CNV+METH->EXPR", "EXPR", "native_tpm"),
                       ("GEN+CNV+EXPR->METH", "METH_promoter", "native_beta"), ("GEN+CNV+EXPR->METH", "METH_body", "native_beta")]:
    for space in (nat, "model_z"):
        r = ev[task][blk][space]
        ms.append({"task": task, "block": blk, "space": space, **{k: r[k] for k in ("per_gene_pearson_median", "per_gene_spearman_median",
                                                                                     "per_patient_pearson_median", "per_gene_rmse_median", "per_gene_r2_median")}})
out += ["\n## Native vs model space (OmicsBridge)\n", pd.DataFrame(ms).drop_duplicates(["task", "block", "space"]).set_index(["task", "block", "space"]).round(3).to_markdown(floatfmt=".3f")]
(ROOT / "results/benchmark_table.md").write_text("\n".join(out))
print("\n".join(out))
