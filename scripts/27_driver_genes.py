"""Step 27: how well does each model predict the HNSC driver genes?

Per-gene accuracy on the 50 HNSC drivers in data/annotation/hnsc_driver_genes.txt, next to the genome-wide
median, for every model that makes cross-omics predictions. Drivers are the genes a clinician would actually
look at, and they are not the genes the model was selected on, so this is the harder, more honest test.

Needs the saved test predictions in artifacts/bench_preds/ (scripts/22) and reuses the cached per-gene scores
written by scripts/23 (artifacts/bench_scores/*.pkl), so it costs seconds once the benchmark has been run.

MOGONET is deliberately absent: it is an end-to-end patient classifier and never predicts omics values, so it
has no per-gene correlation to report. It is compared on clinical endpoints in scripts/24 instead.

Outputs: results/bench/driver_genes.{csv,md}, figures/bench/14_driver_genes.png
Usage: python -I scripts/27_driver_genes.py [--models omicsbridge tmonet pls ridge ...] [--block EXPR]
"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.plotstyle import plt, label as _label, style_ax  # noqa: E402

CACHE = ROOT / "artifacts/bench_scores"; OUT = ROOT / "results/bench"; FIG = ROOT / "figures/bench"
DEFAULT = ["omicsbridge", "tmonet", "pls", "ridge", "mlp", "vae", "gnn", "knn"]
NICE = {"tmonet": "TMO-Net", "pls": "PLS regression", "ridge": "Ridge", "omicsbridge": "OmicsBridge",
        "gnn": "GNN (patient graph)", "knn": "kNN", "mean": "Cohort mean"}
BLOCKS = {"EXPR": "expression (per-gene r)", "METH_promoter": "promoter methylation (per-gene r)",
          "CNV": "copy number (per-gene rho)", "GEN": "mutation (per-gene AUROC)"}


def nice(m): return NICE.get(m, _label(m))


def drivers():
    f = ROOT / "data/annotation/hnsc_driver_genes.txt"
    return [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]


def load_scores(m):
    f = CACHE / f"{m}.pkl"
    if not f.exists():
        raise SystemExit(f"missing {f}\nRun scripts/22_benchmark_models.py then scripts/23_benchmark_stats.py first.")
    rows, G, boot = pickle.loads(f.read_bytes())   # G: {(model, task, block): per-gene array}
    return G


def block_genes(D, block):
    """Gene symbols behind one target block, in the order of the per-gene arrays."""
    c = D.cfg["columns"]
    if block in c:
        return list(c[block])
    if block == "METH_promoter":
        return list(c["METH"][:D.n_prom])
    if block == "METH_body":
        return list(c["METH"][D.n_prom:])
    return list(c[block])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT)
    ap.add_argument("--block", default="EXPR", choices=list(BLOCKS))
    ap.add_argument("--task", default="GEN+CNV+METH->EXPR", help="which task's per-gene scores to use")
    a = ap.parse_args()

    from omicsbridge.data import OmicsData
    D = OmicsData("cpu")
    names = [g.split("|")[0] for g in block_genes(D, a.block)]
    dv = drivers()
    rows, per_gene = [], {}
    for m in a.models:
        G = load_scores(m)
        key = (m, a.task, a.block)
        if key not in G:
            print(f"  skip {m}: no per-gene scores for task {a.task}, block {a.block}"); continue
        s_ = pd.Series(np.asarray(G[key], float), index=names)
        s_ = s_[~s_.index.duplicated()]
        hit = [g for g in dv if g in s_.index]
        per_gene[m] = s_.reindex(hit)
        rows.append({"model": nice(m), "n_drivers_measured": len(hit),
                     "driver_median": float(np.nanmedian(s_.reindex(hit))),
                     "genome_median": float(np.nanmedian(s_)),
                     "driver_minus_genome": float(np.nanmedian(s_.reindex(hit)) - np.nanmedian(s_))})
    if not rows:
        raise SystemExit("no scores found for any model")
    t = pd.DataFrame(rows).sort_values("driver_median", ascending=False).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "driver_genes.csv", index=False)
    (OUT / "driver_genes.md").write_text(t.to_markdown(index=False))
    print(t.to_string(index=False))

    M = pd.DataFrame(per_gene).rename(columns=nice)
    M = M.loc[M.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [2.6, 1]})
    im = ax[0].imshow(M.values, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=max(0.3, np.nanmax(M.values)))
    ax[0].set_xticks(range(M.shape[1])); ax[0].set_xticklabels(M.columns, rotation=35, ha="right", fontsize=9)
    ax[0].set_yticks(range(M.shape[0])); ax[0].set_yticklabels(M.index, fontsize=7)
    ax[0].set_title(f"HNSC driver genes: {BLOCKS[a.block]}\n{a.task} (TCGA test, n = 94)", fontsize=11)
    fig.colorbar(im, ax=ax[0], fraction=.03, pad=.02)
    w = 0.38; y = np.arange(len(t))
    ax[1].barh(y - w / 2, t.driver_median, w, color="#C44E52", label="HNSC drivers")
    ax[1].barh(y + w / 2, t.genome_median, w, color="#AAAAAA", label="all genes")
    ax[1].set_yticks(y); ax[1].set_yticklabels(t.model, fontsize=9); ax[1].invert_yaxis()
    ax[1].set_xlabel("median per-gene accuracy"); ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("drivers vs genome-wide", fontsize=11); style_ax(ax[1])
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "14_driver_genes.png", dpi=200)
    print("wrote", OUT / "driver_genes.csv", FIG / "14_driver_genes.png")


if __name__ == "__main__":
    main()
