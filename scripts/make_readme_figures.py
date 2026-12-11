"""README headline benchmark figure (from results/bench/*.csv). The architecture diagram is scripts/architecture_figure.py.

usage: python scripts/make_readme_figures.py   ->  figures/benchmark_headline.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.plotstyle import plt, MODELS, INK, INK2, GRID, SLOTS, label, style_ax  # noqa: E402

FIG = ROOT / "figures"


def headline():
    tc = pd.read_csv(ROOT / "results/bench/benchmark_full_long.csv")
    cp = pd.read_csv(ROOT / "results/bench/cptac_baselines_long.csv")
    rk = pd.read_csv(ROOT / "results/bench/average_ranks.csv")
    keys = [("EXPR_gene_r(TPM)", "Expression\nper-gene r"), ("METH_promoter_gene_r(beta)", "Promoter methylation\nper-gene r"),
            ("CNV_gene_rho", "Copy number\nper-gene ρ"), ("GEN_auroc", "Mutation\nper-gene AUROC")]
    models = [m for m in MODELS if m != "mean" and m in set(tc.model)]
    t1 = tc[tc.tier == 1].groupby(["model", "metric"]).value.median()
    c1 = cp[cp.tier == 1].groupby(["model", "metric"]).value.median()
    order = sorted(models, key=lambda m: -t1.get((m, "EXPR_gene_r(TPM)"), 0))
    fig, axes = plt.subplots(1, 5, figsize=(13, 4.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
    y = np.arange(len(order))[::-1]
    for ax, (k, name) in zip(axes, keys):
        for yi, m in zip(y, order):
            col, mk = MODELS[m][1], MODELS[m][2]
            v = t1.get((m, k), np.nan)
            ax.scatter(v, yi, s=60 if m == "omicsbridge" else 38, color=col, marker=mk, edgecolors="white", linewidths=1, zorder=3)
            if (m, k) in c1:
                ax.scatter(c1[(m, k)], yi, s=38, facecolors="white", edgecolors=col, marker=mk, linewidths=1.3, zorder=3)
        ax.set_yticks(y, [label(m) for m in order])
        ax.set_title(name, fontsize=8.5); style_ax(ax)
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color="#257de0", alpha=0.07, zorder=0)
    r = rk.set_index("model").average_rank
    ax = axes[-1]
    for yi, m in zip(y, order):
        v = r.get(label(m), np.nan)
        ax.barh(yi, v, color=MODELS[m][1], height=0.6, alpha=0.9 if m == "omicsbridge" else 0.55)
        ax.text(v + 0.15, yi, f"{v:.1f}", va="center", fontsize=7)
    ax.set_title("Average rank\n(95 task × metric blocks; lower = better)", fontsize=8.5); style_ax(ax)
    axes[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK2, label="TCGA-HNSC test (n = 94)"),
                            plt.Line2D([], [], marker="o", ls="", mfc="white", color=INK2, label="CPTAC-HNSC zero-shot (n = 108)")],
                   loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, fontsize=7.5)
    fig.suptitle("OmicsBridge vs 10 cross-omics models: Tier-1 medians (all four omics used)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.2, wspace=0.12); fig.savefig(FIG / "benchmark_headline.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    headline(); print("ok")   # the architecture diagram: scripts/architecture_figure.py
