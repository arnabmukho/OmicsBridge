"""Benchmark summary tables + figures for the final OmicsBridge (TEST set, n = 94; all models trained on the same 400
patients, hyper-parameters chosen on validation only), and comparison with the published GitHub run.

Inputs : results/benchmark_long.csv (scripts/11_benchmark_table.py --refit400; incl. TMO-Net and the GNN),
         results/mogonet_clinical.csv, results/clinical_demo_final.csv, results/arch_bench.json,
         published numbers from git commit 89f6b8b (Windows / RTX 4060 run).
Outputs: results/benchmark_summary.md
         figures/benchmark/cross_omics_benchmark.png   Tier-1 / Tier-2 medians per metric, every model
         figures/benchmark/per_task_vs_baselines.png   per-task OmicsBridge vs each baseline (Tier-1 + Tier-2)
         figures/benchmark/clinical_endpoints.png      MOGONET vs OmicsBridge embedding vs PCA-50 (AUROC, 95% CI)
         figures/benchmark/architecture_benchmark.png  25-model architecture benchmark (3->1 tasks)
"""
import io, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures/benchmark"; FIG.mkdir(parents=True, exist_ok=True)
PUB = "89f6b8b"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
# reference categorical palette (dataviz skill references/palette.md), slots in fixed order, one per model
MODELS = [("OmicsBridge", "OmicsBridge", "#257de0"), ("ridge", "Ridge", "#f47230"), ("knn", "kNN", "#00b894"),
          ("vanilla_ae", "Vanilla AE", "#f2a600"), ("tmonet", "TMO-Net", "#ee7fac"), ("gnn", "GNN (patient graph)", "#008a17"),
          ("mean", "Cohort mean (floor)", "#6a4ce2")]
COLS = [("EXPR_gene_r(TPM)", "EXPR per-gene r"), ("METH_promoter_gene_r(beta)", "METH promoter per-gene r"),
        ("METH_body_gene_r(beta)", "METH body per-gene r"), ("CNV_bacc5", "CNV balanced accuracy (5-class)"),
        ("CNV_gene_rho", "CNV per-gene ρ"), ("GEN_auroc", "GEN per-gene AUROC"), ("EXPR_patient_r(TPM)", "EXPR per-patient r")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

d = pd.read_csv(ROOT / "results/benchmark_long.csv")
pub = pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"{PUB}:results/benchmark_long.csv"], cwd=ROOT).decode()))
med = {t: d[d.tier == t].groupby("model")[[c for c, _ in COLS]].median() for t in (1, 2)}
pmed = {t: pub[pub.tier == t].groupby("model")[[c for c, _ in COLS]].median() for t in (1, 2)}
present = [m for m in MODELS if m[0] in med[1].index]

# ---------------- tables
out = ["# Benchmark summary (TCGA-HNSC test set, n = 94)\n",
       "All models trained on the same 400 development patients (340 train + 60 validation), every hyper-parameter "
       "chosen on validation, test scored once. Medians over tasks of per-task medians (native space).\n"]
for t in (1, 2):
    tab = med[t].reindex([m for m, _, _ in present]).rename(index={m: n for m, n, _ in MODELS})
    if t == 2:
        tab = tab.drop(index="Vanilla AE", errors="ignore")
    tab.loc[f"OmicsBridge — published ({PUB})"] = pmed[t].loc["OmicsBridge"]
    out += [f"\n## Tier {t} ({14 if t == 1 else 36} tasks)\n", tab.rename(columns=dict(COLS)).round(3).to_markdown(floatfmt=".3f")]
# win counts per task vs each baseline
wl = []
for m, name, _ in present[1:]:
    for c, cn in COLS[:6]:
        x = d.pivot_table(index="task", columns="model", values=c)
        if m not in x or "OmicsBridge" not in x: continue
        ok = x[["OmicsBridge", m]].dropna()
        if len(ok): wl.append({"baseline": name, "metric": cn, "tasks": len(ok), "OmicsBridge better": int((ok.OmicsBridge > ok[m]).sum())})
wl = pd.DataFrame(wl)
out += ["\n## Per-task wins of OmicsBridge over each baseline (all tasks where both were evaluated)\n",
        wl.pivot(index="baseline", columns="metric", values="OmicsBridge better").astype("Int64").to_markdown(),
        "\n(number of tasks in which OmicsBridge scores higher, out of the 19 tasks that target that modality (7 Tier-1 + 12 Tier-2); the vanilla AE was trained for Tier-1 only, so its denominator is 7)\n"]

# ---------------- figure 1: cross-omics benchmark, dot plot per metric and tier
fig, axs = plt.subplots(2, 6, figsize=(18, 7.6))
for r, t in enumerate((1, 2)):
    rows = [(m, n, col) for m, n, col in present if m in med[t].index and not (t == 2 and m == "vanilla_ae")]
    y = np.arange(len(rows))[::-1]                      # fixed rows per tier; undefined metric -> empty row
    for j, (ax, (c, cn)) in enumerate(zip(axs[r], COLS[:6])):
        vals = []
        for yi, (m, n, col) in zip(y, rows):
            v = med[t].loc[m, c]
            if not np.isfinite(v):
                continue
            vals.append(v)
            ax.plot([0, v], [yi, yi], color=GRID, lw=2, zorder=1, solid_capstyle="round")
            ax.scatter(v, yi, s=60, color=col, edgecolors="white", linewidths=2, zorder=3)
        pv = pmed[t].loc["OmicsBridge", c]
        if np.isfinite(pv):
            ax.scatter(pv, y[0], s=80, facecolors="none", edgecolors="#257de0", linewidths=1.2, zorder=4)
        lo = min(min(vals) - 0.04, 0.45 if "AUROC" in cn else 0.2); hi = max(vals + [pv]) ; span = hi - max(0, lo)
        ax.set_xlim(max(0, lo), hi + 0.22 * span)
        for yi, (m, n, col) in zip(y, rows):
            v = med[t].loc[m, c]
            if np.isfinite(v):
                ax.text(max(v, pv if m == "OmicsBridge" and np.isfinite(pv) else v) + 0.03 * span, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([n for _, n, _ in rows] if j == 0 else [])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"Tier {t}: {cn}", fontsize=8)
fig.suptitle("Cross-omics translation on the frozen TCGA-HNSC test set (n = 94), median over tasks "
             "(Tier 1: 14 tasks, Tier 2: 36). Hollow blue ring = published OmicsBridge (GitHub 89f6b8b).", fontsize=9)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(FIG / "cross_omics_benchmark.png", dpi=150); plt.close()

# ---------------- figure 2: per-task OmicsBridge vs each baseline (EXPR / METH / CNV ρ / GEN)
pairs = [("EXPR_gene_r(TPM)", "EXPR per-gene r"), ("METH_promoter_gene_r(beta)", "METH promoter per-gene r"),
         ("CNV_gene_rho", "CNV per-gene ρ"), ("GEN_auroc", "GEN AUROC")]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
for ax, (c, cn) in zip(axs, pairs):
    x = d.pivot_table(index="task", columns="model", values=c)
    lims = [np.inf, -np.inf]
    for m, n, col in present[1:]:
        if m == "mean" or m not in x: continue
        ok = x[["OmicsBridge", m]].dropna()
        if not len(ok): continue
        ax.scatter(ok[m], ok.OmicsBridge, s=16, color=col, edgecolors="white", linewidths=0.6, label=n, zorder=3)
        lims = [min(lims[0], ok.min().min()), max(lims[1], ok.max().max())]
    if np.isfinite(lims[0]):
        ax.plot(lims, lims, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("baseline (per task)"); ax.set_ylabel("OmicsBridge (per task)"); ax.set_title(cn + "  — above the line: OmicsBridge better", fontsize=8)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "per_task_vs_baselines.png", dpi=150); plt.close()

# ---------------- figure 3: clinical endpoints (MOGONET)
mf, ef = ROOT / "results/mogonet_clinical.csv", ROOT / "results/clinical_demo_final.csv"
if mf.exists() and ef.exists():
    c = pd.concat([pd.read_csv(ef)[["endpoint", "features", "test_auroc", "ci_low", "ci_high"]],
                   pd.read_csv(mf)[["endpoint", "features", "test_auroc", "ci_low", "ci_high"]]])
    feats = ["OmicsBridge embedding", "PCA-50 raw omics", "MOGONET (4-omics GCN + VCDN)"]
    fcol = {"OmicsBridge embedding": "#257de0", "PCA-50 raw omics": "#f47230", "MOGONET (4-omics GCN + VCDN)": "#ee7fac"}
    eps = list(dict.fromkeys(c.endpoint))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, f in enumerate(feats):
        s = c[c.features == f].set_index("endpoint").reindex(eps)
        y = np.arange(len(eps)) * 4 + (2 - i)
        ax.errorbar(s.test_auroc, y, xerr=[s.test_auroc - s.ci_low, s.ci_high - s.test_auroc], fmt="none", ecolor=fcol[f], elinewidth=1.5, capsize=0)
        ax.scatter(s.test_auroc, y, s=50, color=fcol[f], edgecolors="white", linewidths=1.5, zorder=3, label=f)
        for yy, v in zip(y, s.test_auroc):
            if np.isfinite(v): ax.text(1.02, yy, f"{v:.2f}", va="center", fontsize=6.5, color=INK, transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(np.arange(len(eps)) * 4 + 1); ax.set_yticklabels(eps); ax.set_xlabel("test AUROC (95% bootstrap CI)")
    ax.set_xlim(0.2, 1.03); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    plt.tight_layout(); plt.savefig(FIG / "clinical_endpoints.png", dpi=150); plt.close()
    tab = c.pivot(index="endpoint", columns="features", values="test_auroc")[feats]
    out += ["\n## Clinical endpoints (test AUROC; MOGONET is a classifier, so it is compared here)\n", tab.round(3).to_markdown(floatfmt=".3f")]

# ---------------- figure 4: architecture benchmark
af = ROOT / "results/arch_bench.json"
if af.exists():
    ab = json.loads(af.read_text())
    key = {"GEN+CNV+METH->EXPR": "EXPR_gene_r(TPM)", "GEN+CNV+EXPR->METH": "METH_promoter_gene_r(beta)", "GEN+METH+EXPR->CNV": "CNV_gene_rho",
           "CNV+METH+EXPR->GEN": "GEN_auroc"}
    tasks = [t for t in key if t in ab]
    fig, axs = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 6.5))
    axs = np.atleast_1d(axs)
    for ax, t in zip(axs, tasks):
        r = sorted([(m, v.get(key[t])) for m, v in ab[t].items() if isinstance(v, dict) and v.get(key[t]) is not None], key=lambda z: z[1])
        y = np.arange(len(r))
        cols = ["#257de0" if ("cis" in m or "blend" in m) else "#f47230" if m in ("ridge", "krr_rbf") else "#9c9c9c" for m, _ in r]
        ax.scatter([v for _, v in r], y, s=28, c=cols, edgecolors="white", linewidths=1, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([m for m, _ in r], fontsize=6.5)
        ax.set_title(f"{t}\n{key[t]} (test)", fontsize=8); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=cc, label=l) for cc, l in
               (("#257de0", "cis-aware / RidgeCis blends"), ("#f47230", "closed-form references"), ("#9c9c9c", "other deep families"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle("Architecture benchmark: 25 models, same split (340 train / 60 val / 94 test), no per-model tuning", fontsize=9)
    plt.tight_layout(rect=(0, 0.04, 1, 0.95)); plt.savefig(FIG / "architecture_benchmark.png", dpi=150); plt.close()

(ROOT / "results/benchmark_summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
