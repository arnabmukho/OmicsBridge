"""Step 26: per-patient expression correlation for every benchmarked model (TCGA test, n = 94).

Reads the saved scores in results/bench/benchmark_full_long.csv (metric EXPR_patient_r(TPM): the Pearson r between
predicted and observed log TPM across the 5,000 genes of one patient, median over patients, one value per task).
No predictions are needed. Outputs:
  results/bench/per_patient_expr.csv   per model and tier: median over tasks, plus the primary task
  results/bench/per_patient_expr.md    the same as a Markdown table
  figures/bench/13_per_patient_vs_per_gene.png
Note: the uncentred per-patient r rewards the cohort-mean profile (the mean predictor scores 0.77). New runs of
08_evaluate.py / 23_benchmark_stats.py also report the centred version (cohort mean removed), which measures only the
patient-specific signal.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.plotstyle import plt, label as _label, style_ax  # noqa: E402

NAMES = {"mean": "Cohort mean", "ob_ridgecis": "RidgeCis only (OB ablation)", "ob_net": "OB network ensemble (OB ablation)",
         "ob_tf": "OB transformer x5 (OB ablation)", "ob_mae": "OB multi-omics VAE x5 (OB ablation)"}
label = lambda m: NAMES.get(m, _label(m))  # noqa: E731

d = pd.read_csv(ROOT / "results/bench/benchmark_full_long.csv")
PRIMARY = "GEN+CNV+METH->EXPR"
pp = d[d.metric == "EXPR_patient_r(TPM)"]; pg = d[d.metric == "EXPR_gene_r(TPM)"]
t = pp.pivot_table(index="model", columns="tier", values="value", aggfunc="median")
t.columns = [f"tier{c}_patient_r" for c in t.columns]
t["primary_patient_r"] = pp[pp.task == PRIMARY].set_index("model").value
t["tier1_gene_r"] = pg[pg.tier == 1].groupby("model").value.median()
t = t.sort_values("tier1_patient_r", ascending=False).round(3)
out = ROOT / "results/bench"; t.to_csv(out / "per_patient_expr.csv")
with open(out / "per_patient_expr.md", "w") as f:
    f.write("| Model | Tier-1 patient r | Tier-2 patient r | Primary task patient r | Tier-1 gene r |\n|---|---|---|---|---|\n")
    for m, r in t.iterrows():
        gr = '-' if pd.isna(r.tier1_gene_r) else f'{r.tier1_gene_r:.3f}'
        f.write(f"| {label(m)} | {r.tier1_patient_r:.3f} | {r.tier2_patient_r:.3f} | "
                f"{r.primary_patient_r:.3f} | {gr} |\n")

fig, ax = plt.subplots(figsize=(6.5, 5))
for m, r in t.iterrows():
    c = "#C44E52" if m == "omicsbridge" else ("#4C72B0" if m in ("ridge", "pls", "ob_ridgecis") else "grey")
    ax.scatter(r.tier1_gene_r, r.tier1_patient_r, color=c, s=40, zorder=3)
    ax.annotate(label(m), (r.tier1_gene_r, r.tier1_patient_r),
                fontsize=8, xytext=(4, -10 if m == "ridge" else 3), textcoords="offset points")
ax.set_xlabel("Tier-1 per-gene r (median over tasks)"); ax.set_ylabel("Tier-1 per-patient r (median over tasks)")
ax.set_title("Expression: per-gene vs per-patient correlation (TCGA test)")
style_ax(ax); fig.tight_layout(); fig.savefig(ROOT / "figures/bench/13_per_patient_vs_per_gene.png", dpi=200)
print(t.to_string())
