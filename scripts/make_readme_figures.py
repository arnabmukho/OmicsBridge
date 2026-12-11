"""README figures: architecture schematic and headline benchmark (from results/bench/*.csv).

usage: python scripts/make_readme_figures.py   ->  figures/architecture.png, figures/benchmark_headline.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.plotstyle import plt, MODELS, INK, INK2, GRID, SLOTS, label, style_ax  # noqa: E402

FIG = ROOT / "figures"
MOD_COL = {"GEN": SLOTS[7], "CNV": SLOTS[5], "METH": SLOTS[6], "EXPR": SLOTS[0]}


def box(ax, x, y, w, h, text, fc="#f4f6f8", ec=INK2, fs=7.5, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(12, 5.6)); ax.set_xlim(0, 1.01); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.065, 0.95, "Any input subset", ha="center", fontsize=8.5, fontweight="bold")
    for i, (m, sub) in enumerate([("GEN", "somatic mutations"), ("CNV", "copy-number state"), ("METH", "promoter + body β"), ("EXPR", "TPM")]):
        box(ax, 0.01, 0.75 - i * 0.18, 0.11, 0.13, f"{m}\n{sub}", fc=MOD_COL[m] + "22", ec=MOD_COL[m], fs=7.3)
    ax.text(0.065, 0.13, "each modality is an\ninput, a target or unused", ha="center", fontsize=6.8, color=INK2)
    box(ax, 0.145, 0.24, 0.135, 0.52, "Model space\n\nlog2 TPM, M-values,\nz-scored with the\ntraining cohort\n\n5,000 genes per block\n371 mutated genes\n\n+ per-gene cis channels\n(same gene,\nother omics)", fs=6.6)
    for i in range(4): arrow(ax, 0.12, 0.815 - i * 0.18, 0.15, 0.5 + (1.5 - i) * 0.07)
    ax.text(0.47, 0.95, "Network ensemble (10 members)", ha="center", fontsize=8.5, fontweight="bold")
    for y0, title, body, col in (
            (0.53, "Task-conditioned transformer  ×5 seeds",
             "4 omics × 8 tokens (d = 64) + modality / role / slot embeddings\n2 pre-norm layers, 8 heads; learned target query tokens", SLOTS[6]),
            (0.16, "Multi-omics VAE  ×5 seeds",
             "one VAE encoder per omics, product-of-experts fusion\n(latent 128), InfoNCE alignment, one decoder per omics", SLOTS[3])):
        ax.add_patch(FancyBboxPatch((0.30, y0), 0.34, 0.33, boxstyle="round,pad=0.008,rounding_size=0.012", fc=col + "14", ec=col, lw=1))
        ax.text(0.47, y0 + 0.29, title, ha="center", fontsize=8, fontweight="bold")
        ax.text(0.47, y0 + 0.19, body, ha="center", va="center", fontsize=6.7, linespacing=1.4)
        box(ax, 0.315, y0 + 0.02, 0.145, 0.08, "ridge-initialised linear\nskip path (rank 128)", fc="white", fs=6.5)
        box(ax, 0.48, y0 + 0.02, 0.145, 0.08, "per-gene cis heads\n(closed-form init)", fc="white", fs=6.5)
    arrow(ax, 0.28, 0.56, 0.30, 0.69); arrow(ax, 0.28, 0.44, 0.30, 0.32)
    box(ax, 0.68, 0.44, 0.11, 0.17, "average of the\n10 networks\n(per target: its\nbest checkpoint)", fs=6.8)
    arrow(ax, 0.64, 0.69, 0.68, 0.58); arrow(ax, 0.64, 0.32, 0.68, 0.47)
    box(ax, 0.68, 0.10, 0.11, 0.20, "RidgeCis\n\nclosed-form ridge\n+ per-gene cis\ncorrection", fc=SLOTS[1] + "18", ec=SLOTS[1], fs=6.8)
    ax.plot([0.2125, 0.2125, 0.66], [0.24, 0.08, 0.08], color=INK2, lw=1.1); arrow(ax, 0.66, 0.08, 0.68, 0.14)
    box(ax, 0.82, 0.28, 0.075, 0.30, "blend\n\nw · RidgeCis\n+ (1 − w) · net\n\nw chosen on\nvalidation per\ntier × target", fc=SLOTS[0] + "18", ec=SLOTS[0], fs=6.5)
    arrow(ax, 0.79, 0.52, 0.82, 0.48); arrow(ax, 0.79, 0.20, 0.82, 0.34)
    box(ax, 0.915, 0.24, 0.08, 0.38, "Native\noutputs\n\nTPM\nβ values\nCNV state +\n5-class prob.\nmutation\nprob. / call", fs=6.7)
    arrow(ax, 0.895, 0.43, 0.915, 0.43)
    ax.text(0.5, 0.005, "One model serves all 50 input → output combinations of the four omics "
            "(14 Tier-1 tasks use all four; 36 Tier-2 tasks leave one or two out).", ha="center", fontsize=7.5, color=INK2)
    fig.savefig(FIG / "architecture.png", dpi=200); plt.close(fig)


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
    architecture(); headline(); print("ok")
