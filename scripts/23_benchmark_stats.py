"""Step 23: score every saved test prediction (scripts/22), statistics, tables and figures.

Every model is scored with the same code (omicsbridge.evaluate.evaluate_preds, native data space) on the same 94 test
patients and 50 tasks. Statistics:
  * task medians per tier (the headline numbers);
  * gene-level paired Wilcoxon signed-rank test per task and target block, OmicsBridge vs each model, on the
    per-gene metric (EXPR / METH: per-gene Pearson r; CNV: per-gene Spearman of the expected state; GEN: per-gene AUROC),
    Benjamini-Hochberg FDR over all tests -> significant win / no difference / significant loss;
  * task-level paired Wilcoxon over the tasks of each block;
  * Friedman test over all (task, metric) blocks + Nemenyi critical difference on the average ranks;
  * patient bootstrap (B = 500, paired: the same resampled patients for every model) of the Tier-1 medians
    (model space: z-scores for EXPR / METH, expected state for CNV) and of the OmicsBridge-minus-model difference.
The OmicsBridge ablations (ob_*) are reported separately; they were NOT used to choose the final model (that choice
was made on validation, scripts/21).

Outputs: results/bench/*.csv|md, results/bench/BENCHMARK_REPORT.md, figures/bench/*.png
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, studentized_range

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.data import OmicsData  # noqa: E402
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline, observed_model_space  # noqa: E402
from omicsbridge.plotstyle import plt, MODELS, INK, INK2, GRID, SLOTS, SEQ, DIV, label, style_ax  # noqa: E402

PRED = ROOT / "artifacts/bench_preds"; OUT = ROOT / "results/bench"; FIG = ROOT / "figures/bench"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
REF = "omicsbridge"
ABL = {"omicsbridge": "Final (blend: ensemble+cis + RidgeCis)", "ob_net": "Network ensemble+cis x10 only",
       "ob_tf": "Transformer+cis x5 only", "ob_mae": "Multi-AE+cis x5 only", "ob_ridgecis": "RidgeCis only"}
METRICS = [("EXPR_gene_r(TPM)", "EXPR per-gene r", "EXPR"), ("METH_promoter_gene_r(beta)", "METH promoter per-gene r", "METH_promoter"),
           ("METH_body_gene_r(beta)", "METH body per-gene r", "METH_body"), ("CNV_gene_rho", "CNV per-gene ρ", "CNV"),
           ("CNV_bacc5", "CNV balanced acc. (5-class)", None), ("GEN_auroc", "GEN per-gene AUROC", "GEN"),
           ("EXPR_patient_r(TPM)", "EXPR per-patient r", None)]
GENE_ARR = {"EXPR": ("EXPR", "native_tpm", "_gene_r"), "METH_promoter": ("METH_promoter", "native_beta", "_gene_r"),
            "METH_body": ("METH_body", "native_beta", "_gene_r"), "CNV": ("CNV", "native_state", "_gene_rho"),
            "GEN": ("GEN", "native_binary", "_auroc")}
TIER = {t["name"]: t["tier"] for t in TASKS}
B = 500


def load_preds(m):
    z = np.load(PRED / f"{m}.npz"); out = {}
    for k in z.files:
        tn, mod = k.split("|"); a = z[k].astype(np.float32)
        if mod == "CNV":
            a = np.clip(a / 255.0, 1e-4, None); a = a / a.sum(-1, keepdims=True)
        out.setdefault(tn, {})[mod] = a
    return out


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def colcorr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(0) / den, np.nan)


CACHE = ROOT / "artifacts/bench_scores"


def score_model(m):
    """Headline metrics, per-gene arrays and Tier-1 paired bootstrap for one model (cached by prediction mtime)."""
    import pickle
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"{m}.pkl"
    if f.exists() and f.stat().st_mtime > (PRED / f"{m}.npz").stat().st_mtime:
        return pickle.loads(f.read_bytes())
    torch.set_num_threads(1); t0 = time.time()
    D = OmicsData("cpu"); te = D.idx["test"]; scal = dict(np.load(ROOT / "artifacts/scalers.npz")); P = load_preds(m)
    rows, G = [], {}
    for t in TASKS:
        if t["name"] not in P: continue
        res = evaluate_preds(P[t["name"]], D, te, scal, keep_arrays=True)
        for k, v in headline(res).items():
            rows.append({"model": m, "task": t["name"], "tier": t["tier"], "n_inputs": len(t["inputs"]), "metric": k, "value": v})
        for blk, (a, b, c) in GENE_ARR.items():
            if a in res: G[(m, t["name"], blk)] = np.asarray(res[a][b][c], float)
    # paired patient bootstrap of the Tier-1 medians (model space); the same resamples for every model (seed 0)
    obs = observed_model_space(D, te); obs = {"EXPR": obs["EXPR"], "METH": obs["METH"], "CNV": (obs["CNV"] - 2).astype(float)}
    npro = D.n_prom; T1 = [t for t in TASKS if t["tier"] == 1]
    rng = np.random.default_rng(0); idxs = [rng.integers(0, len(te), len(te)) for _ in range(B)]
    blks = [("EXPR", "EXPR", slice(None)), ("METH_promoter", "METH", slice(0, npro)), ("METH_body", "METH", slice(npro, None)), ("CNV", "CNV", slice(None))]
    boot = {}
    for name, mod, sl in blks:
        ts = [t["name"] for t in T1 if mod in t["targets"] and t["name"] in P]
        if not ts: continue
        vals = np.zeros((B, len(ts)))
        for j, tn in enumerate(ts):
            p = P[tn][mod]; p = (p * np.arange(-2, 3)).sum(-1) if mod == "CNV" else p[:, sl]; o = obs[mod][:, sl]
            for bi, ii in enumerate(idxs):
                pp, oo = p[ii], o[ii]
                if mod == "CNV": pp, oo = rankdata(pp, axis=0), rankdata(oo, axis=0)
                vals[bi, j] = np.nanmedian(colcorr(pp, oo))
        boot[(m, name)] = np.median(vals, 1)
    out = (rows, G, boot); f.write_bytes(pickle.dumps(out))
    print(f"scored {m} ({time.time() - t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    D = OmicsData("cpu")
    avail = [m for m in list(MODELS) + [a for a in ABL if a != REF] if (PRED / f"{m}.npz").exists()]
    if "--cached-only" in sys.argv:  # quick re-plot: only models whose cached scores are current
        avail = [m for m in avail if (CACHE / f"{m}.pkl").exists() and (CACHE / f"{m}.pkl").stat().st_mtime > (PRED / f"{m}.npz").stat().st_mtime]
    main = [m for m in MODELS if m in avail]
    print("models:", avail, flush=True)

    # ------------------------------------------------------------------ scoring + bootstrap (one process per model, cached)
    workers = int(os.environ.get("NCPUS", "4"))
    with Pool(min(len(avail), workers)) as pool:
        outs = dict(zip(avail, pool.map(score_model, avail)))
    rows = [r for m in avail for r in outs[m][0]]
    G = {k: v for m in avail for k, v in outs[m][1].items()}
    boot = {k: v for m in avail for k, v in outs[m][2].items()}
    print(f"scored {len(avail)} models ({time.time() - t0:.0f}s)", flush=True)
    long = pd.DataFrame(rows); long.to_csv(OUT / "benchmark_full_long.csv", index=False)

    def tier_table(models, tier):
        s = long[(long.tier == tier) & long.model.isin(models)].groupby(["model", "metric"]).value.median().unstack()
        s = s.reindex(columns=[k for k, _, _ in METRICS]).rename(columns={k: n for k, n, _ in METRICS})
        return s.reindex([m for m in models if m in s.index]).rename(index=lambda x: ABL.get(x, label(x)) if x.startswith("ob_") else label(x))
    tabs = {tier: tier_table(main, tier) for tier in (1, 2)}
    for tier, s in tabs.items(): s.to_csv(OUT / f"tier{tier}_task_medians.csv")
    abl = [m for m in ABL if m in avail]
    abl_tabs = {tier: tier_table(abl, tier).rename(index=dict(zip([label(m) if m == REF else ABL[m] for m in abl], [ABL[m] for m in abl]))) for tier in (1, 2)}

    # ------------------------------------------------------------------ gene-level paired tests
    gt = []
    for m in main + [a for a in abl if a != REF]:
        if m in (REF, "mean"): continue  # the cohort mean has no per-gene correlation
        for (mm, tn, blk), a in G.items():
            if mm != REF or (m, tn, blk) not in G: continue
            b = G[(m, tn, blk)]; ok = np.isfinite(a) & np.isfinite(b); d = a[ok] - b[ok]
            p = wilcoxon(a[ok], b[ok]).pvalue if (d != 0).any() else 1.0
            gt.append({"model": m, "task": tn, "tier": TIER[tn], "block": blk, "n_genes": int(ok.sum()), "median_ob": float(np.median(a[ok])),
                       "median_model": float(np.median(b[ok])), "median_delta": float(np.median(d)), "frac_genes_ob_better": float((d > 0).mean()), "p": float(p)})
    gt = pd.DataFrame(gt); gt["q_bh"] = bh(gt.p)
    gt["outcome"] = np.where(gt.q_bh >= 0.05, "no difference", np.where(gt.median_delta > 0, "OmicsBridge better", "OmicsBridge worse"))
    gt.to_csv(OUT / "gene_level_wilcoxon.csv", index=False)
    wtl = gt[gt.model.isin(main)].groupby(["model", "outcome"]).size().unstack(fill_value=0).reindex(columns=["OmicsBridge better", "no difference", "OmicsBridge worse"], fill_value=0)

    # ------------------------------------------------------------------ task-level paired tests
    tt = []
    for m in main:
        if m == REF: continue
        for k, name, _ in METRICS:
            x = long[(long.metric == k) & long.model.isin([REF, m])].pivot_table(index="task", columns="model", values="value").dropna()
            if len(x) < 5 or m not in x: continue
            d = x[REF] - x[m]
            tt.append({"model": label(m), "metric": name, "n_tasks": len(x), "median_delta": d.median(), "ob_wins": int((d > 0).sum()),
                       "p_wilcoxon": wilcoxon(x[REF], x[m]).pvalue if (d != 0).any() else 1.0})
    tt = pd.DataFrame(tt); tt["q_bh"] = bh(tt.p_wilcoxon); tt.to_csv(OUT / "task_level_wilcoxon.csv", index=False)

    # ------------------------------------------------------------------ Friedman + Nemenyi over (task, metric) blocks
    blocks = long[long.model.isin(main) & long.metric.isin([k for k, _, g in METRICS if g])].pivot_table(index=["task", "metric"], columns="model", values="value")
    fr_models = [m for m in main if m in blocks and m != "mean"]
    blk = blocks[fr_models].dropna()
    rk = blk.rank(axis=1, ascending=False).mean().sort_values()
    fr = friedmanchisquare(*[blk[m] for m in fr_models])
    k_, n_ = len(fr_models), len(blk)
    cd = studentized_range.ppf(0.95, k_, np.inf) / np.sqrt(2) * np.sqrt(k_ * (k_ + 1) / (6 * n_))
    pd.DataFrame({"model": [label(m) for m in rk.index], "average_rank": rk.values}).to_csv(OUT / "average_ranks.csv", index=False)

    bt = []
    for (m, name), v in boot.items():
        r = {"model": m, "block": name, "median": float(np.median(v)), "ci_low": float(np.percentile(v, 2.5)), "ci_high": float(np.percentile(v, 97.5))}
        if m != REF and (REF, name) in boot:
            d = boot[(REF, name)] - v
            r |= {"delta_ob_minus_model": float(np.median(d)), "delta_ci_low": float(np.percentile(d, 2.5)), "delta_ci_high": float(np.percentile(d, 97.5)),
                  "p_boot_one_sided": float((d <= 0).mean())}
        bt.append(r)
    bt = pd.DataFrame(bt); bt.to_csv(OUT / "bootstrap_tier1_model_space.csv", index=False)

    # ================================================================== figures
    col = lambda m: MODELS[m][1] if m in MODELS else INK2  # noqa: E731
    mk = lambda m: MODELS[m][2] if m in MODELS else "o"  # noqa: E731

    # 01 tier medians, every metric
    fig, axes = plt.subplots(1, 7, figsize=(15, 4.4), sharey=True)
    order = list(rk.index) + [m for m in main if m not in rk.index]
    yy = {m: i for i, m in enumerate(order[::-1])}
    for ax, (k, name, _) in zip(axes, METRICS):
        for tier, dy, face in ((1, 0.14, True), (2, -0.14, False)):
            s = long[(long.tier == tier) & (long.metric == k)].groupby("model").value.median()
            for m in order:
                if m in s and np.isfinite(s[m]):
                    ax.scatter(s[m], yy[m] + dy, s=34, marker=mk(m), color=col(m) if face else "white", edgecolors=col(m), linewidths=1.3, zorder=3)
        ax.set_title(name, fontsize=7.5); style_ax(ax)
    axes[0].set_yticks(list(yy.values()), [label(m) for m in yy])
    axes[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK2, label="Tier 1 (14 tasks)"),
                            plt.Line2D([], [], marker="o", ls="", mfc="white", color=INK2, label="Tier 2 (36 tasks)")],
                   loc="lower left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=7)
    fig.suptitle("Cross-omics translation, TCGA-HNSC test set (n = 94): median over tasks; models ordered by average rank",
                 x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "01_tier_medians_all_metrics.png"); plt.close(fig)

    # 02 bootstrap CIs (Tier-1, model space)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    for ax, name in zip(axes, ["EXPR", "METH_promoter", "METH_body", "CNV"]):
        s = bt[(bt.block == name) & bt.model.isin(main)].set_index("model").reindex(order[::-1]).dropna(subset=["median"])
        y = np.arange(len(s))
        ax.hlines(y, s.ci_low, s.ci_high, color=[col(m) for m in s.index], lw=2.2, zorder=2)
        for yi, (m, r) in zip(y, s.iterrows()):
            ax.scatter(r["median"], yi, s=36, marker=mk(m), color=col(m), edgecolors="white", linewidths=1, zorder=3)
        ax.set_yticks(y, [label(m) for m in s.index]); ax.set_title(name.replace("_", " "), fontsize=8); style_ax(ax)
    fig.supxlabel(f"Tier-1 median per-gene correlation (model space), 95% patient-bootstrap CI (B = {B})", fontsize=8)
    fig.suptitle("Uncertainty of the Tier-1 headline numbers (test n = 94)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "02_bootstrap_ci_tier1.png"); plt.close(fig)

    # 03 per-task heatmaps (4 main metrics)
    fig, axes = plt.subplots(1, 4, figsize=(16, 6.4))
    for ax, k, name in zip(axes, ["EXPR_gene_r(TPM)", "METH_promoter_gene_r(beta)", "CNV_gene_rho", "GEN_auroc"],
                           ["EXPR per-gene r", "METH promoter per-gene r", "CNV per-gene ρ", "GEN per-gene AUROC"]):
        x = long[(long.metric == k) & long.model.isin(order) & (long.model != "mean")].pivot_table(index="task", columns="model", values="value")
        x = x[[m for m in order if m in x]]; x = x.loc[sorted(x.index, key=lambda s: (TIER[s], -x.loc[s].mean()))]
        im = ax.imshow(x.values, aspect="auto", cmap=SEQ)
        ax.set_xticks(range(x.shape[1]), [label(m) for m in x.columns], rotation=60, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(x)), x.index, fontsize=5.5); ax.spines[:].set_visible(False)
        ax.axhline(sum(TIER[s] == 1 for s in x.index) - 0.5, color=INK, lw=0.8)
        best = np.nanargmax(x.values, 1)
        for i, j in enumerate(best): ax.scatter(j, i, s=6, color="white", zorder=3)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); ax.set_title(name, fontsize=8)
    fig.suptitle("Per-task test scores (rows above the line: Tier 1; white dot: best model in the row)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "03_per_task_heatmaps.png"); plt.close(fig)

    # 04 critical difference (average rank) diagram
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(rk))[::-1]
    ax.scatter(rk.values, y, s=50, c=[col(m) for m in rk.index], edgecolors="white", linewidths=1.2, zorder=3)
    for yi, (m, v) in zip(y, rk.items()): ax.text(v + 0.12, yi, f"{label(m)}  {v:.2f}", va="center", fontsize=7)
    ax.plot([rk.iloc[0], rk.iloc[0] + cd], [len(rk) - 0.3] * 2, color=INK, lw=2)
    ax.text(rk.iloc[0] + cd / 2, len(rk) - 0.1, f"Nemenyi CD = {cd:.2f}", ha="center", fontsize=7)
    ax.set_yticks([]); ax.set_xlabel("Average rank over %d (task, metric) blocks (1 = best)" % n_); style_ax(ax)
    ax.set_xlim(0.5, k_ + 2.8); ax.spines["left"].set_visible(False)
    ax.set_title(f"Average rank across all tasks and metrics (Friedman χ² = {fr.statistic:.0f}, p = {fr.pvalue:.1e})", loc="left")
    fig.savefig(FIG / "04_average_rank_cd.png"); plt.close(fig)

    # 05 gene-level win / tie / loss
    w = wtl.reindex([m for m in order if m in wtl.index])
    fig, ax = plt.subplots(figsize=(7, 3.8)); y = np.arange(len(w))[::-1]; left = np.zeros(len(w))
    for c_, (o, cc) in enumerate(zip(w.columns, [SLOTS[0], "#cccccc", SLOTS[1]])):
        ax.barh(y, w[o], left=left, color=cc, height=0.7, edgecolor="white", linewidth=2, label=o); left += w[o].values
    for yi, (m, r) in zip(y, w.iterrows()):
        ax.text(r.sum() + 1, yi, f"{r.iloc[0]} / {int(r.sum())}", va="center", fontsize=7)
    ax.set_yticks(y, [label(m) for m in w.index]); style_ax(ax)
    ax.set_xlabel("(task, target block) comparisons; gene-level paired Wilcoxon, BH-FDR 5%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7); ax.set_title("OmicsBridge vs each model, gene by gene within each task", loc="left")
    fig.savefig(FIG / "05_gene_level_win_tie_loss.png"); plt.close(fig)

    # 06 per-gene distributions for the four Tier-1 "3 -> 1" tasks
    t31 = [t for t in TASKS if t["tier"] == 1 and len(t["targets"]) == 1]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=False)
    for ax, t in zip(axes, t31):
        blk_ = {"EXPR": "EXPR", "METH": "METH_promoter", "CNV": "CNV", "GEN": "GEN"}[t["targets"][0]]
        ms = [m for m in order if (m, t["name"], blk_) in G and m != "mean"]
        data = [G[(m, t["name"], blk_)][np.isfinite(G[(m, t["name"], blk_)])] for m in ms]
        bp = ax.boxplot(data, vert=False, widths=0.6, showfliers=False, patch_artist=True, medianprops={"color": INK, "lw": 1.2},
                        whiskerprops={"color": INK2}, capprops={"color": INK2})
        for patch, m in zip(bp["boxes"], ms): patch.set_facecolor(col(m)); patch.set_alpha(0.75); patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(ms) + 1), [label(m) for m in ms], fontsize=6.5); ax.invert_yaxis(); style_ax(ax)
        ax.set_title(f"{t['name']}\n({blk_.replace('_', ' ')}: per-gene {'AUROC' if blk_ == 'GEN' else 'ρ' if blk_ == 'CNV' else 'r'})", fontsize=7.5)
    fig.suptitle("Per-gene accuracy distributions, Tier-1 three-to-one tasks (test)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "06_per_gene_distributions.png"); plt.close(fig)

    # 07 per-gene scatter: OmicsBridge vs the strongest competitors on the primary task
    prim = "GEN+CNV+METH->EXPR"; comp = [m for m in ("tmonet", "ridge", "vae", "gnn") if (m, prim, "EXPR") in G]
    fig, axes = plt.subplots(1, len(comp), figsize=(3.3 * len(comp), 3.4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), comp):
        a, b = G[(REF, prim, "EXPR")], G[(m, prim, "EXPR")]; ok = np.isfinite(a) & np.isfinite(b)
        ax.scatter(b[ok], a[ok], s=2, color=SLOTS[0], alpha=0.25, linewidths=0)
        ax.plot([-0.4, 1], [-0.4, 1], color=INK2, lw=0.8, ls="--")
        ax.set_xlabel(f"{label(m)} per-gene r"); style_ax(ax, "both")
        ax.text(0.03, 0.95, f"OmicsBridge higher for {np.mean(a[ok] > b[ok]):.0%} of genes", transform=ax.transAxes, fontsize=7, va="top")
    np.atleast_1d(axes)[0].set_ylabel("OmicsBridge per-gene r")
    fig.suptitle(f"{prim}: per-gene Pearson r (TPM, test), one dot per gene", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "07_primary_task_per_gene_scatter.png"); plt.close(fig)

    # 08 accuracy vs number of input modalities
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (k, name) in zip(axes, [("EXPR_gene_r(TPM)", "EXPR per-gene r"), ("METH_promoter_gene_r(beta)", "METH promoter per-gene r"),
                                    ("CNV_gene_rho", "CNV per-gene ρ"), ("GEN_auroc", "GEN per-gene AUROC")]):
        s = long[(long.metric == k) & long.model.isin(order) & (long.model != "mean")].groupby(["model", "n_inputs"]).value.median().unstack()
        for m in [x for x in order if x in s.index]:
            ax.plot(s.columns, s.loc[m], marker=mk(m), color=col(m), lw=2 if m == REF else 1, ms=5, label=label(m), alpha=1 if m == REF else 0.8)
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("number of input modalities"); ax.set_title(name, fontsize=8); style_ax(ax, "y")
    axes[-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Median test accuracy by number of input omics", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "08_accuracy_vs_n_inputs.png"); plt.close(fig)

    # 09 OmicsBridge ablations on test (confirmatory; not used for selection)
    if len(abl) > 1:
        fig, axes = plt.subplots(1, 6, figsize=(14, 2.8), sharey=True)
        for ax, (k, name, g) in zip(axes, [x for x in METRICS if x[2]] + [METRICS[4]]):
            for tier, dy, face in ((1, 0.12, True), (2, -0.12, False)):
                s = long[(long.tier == tier) & (long.metric == k)].groupby("model").value.median()
                for i, m in enumerate(abl[::-1]):
                    if m in s: ax.scatter(s[m], i + dy, s=34, color=SLOTS[abl.index(m)] if face else "white", edgecolors=SLOTS[abl.index(m)], linewidths=1.3, zorder=3)
            ax.set_title(name, fontsize=7.5); style_ax(ax)
        axes[0].set_yticks(range(len(abl)), [ABL[m] for m in abl[::-1]], fontsize=7)
        fig.suptitle("OmicsBridge ablations on test (filled: Tier 1, open: Tier 2; the final model was chosen on validation)",
                     x=0.01, ha="left", fontweight="bold", fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / "09_omicsbridge_ablation_test.png"); plt.close(fig)

    # ================================================================== report
    f = lambda x: x.round(3).to_markdown()  # noqa: E731
    gsum = gt[gt.model.isin(main)].groupby("model").agg(comparisons=("p", "size"), ob_better=("outcome", lambda s: (s == "OmicsBridge better").sum()),
                                                        ob_worse=("outcome", lambda s: (s == "OmicsBridge worse").sum()),
                                                        median_frac_genes_ob_better=("frac_genes_ob_better", "median"))
    gsum = gsum.reindex([m for m in order if m in gsum.index]).rename(index=label)
    btm = bt[bt.model.isin(main) & ~bt.model.isin([REF, "mean"])].assign(model=lambda d: d.model.map(label),
        p_boot_one_sided=lambda d: d.p_boot_one_sided.map(lambda x: f"< {1 / B:.3f}" if x == 0 else f"{x:.3f}"))
    md = ["# OmicsBridge benchmark: TCGA-HNSC test set (n = 94), 50 cross-omics tasks", "",
          "Every model was trained on the same 400 development patients, with hyper-parameters chosen on validation (340 / 60), "
          "and scored once on the 94 test patients by the same evaluation code (native data space). "
          "Medians over tasks of per-task medians over genes.", "",
          "## Tier 1 (14 tasks; all four omics used)", "", f(tabs[1]), "", "## Tier 2 (36 tasks)", "", f(tabs[2]), "",
          f"## Average rank over {n_} (task, metric) blocks", "",
          f"Friedman χ² = {fr.statistic:.1f}, p = {fr.pvalue:.2e}; Nemenyi critical difference at α = 0.05: {cd:.2f}. "
          "Models whose average ranks differ by more than the CD differ significantly.", "",
          pd.DataFrame({"average rank": rk.round(2)}).rename(index=label).to_markdown(), "",
          "## Gene-level paired tests (OmicsBridge vs each model, per task and target block)", "",
          "Wilcoxon signed-rank on the per-gene metric, BH-FDR over all comparisons (5%).", "", gsum.round(3).to_markdown(), "",
          "## Task-level paired tests", "", tt.assign(p_wilcoxon=tt.p_wilcoxon.map("{:.1e}".format), q_bh=tt.q_bh.map("{:.1e}".format)).round(4).to_markdown(index=False), "",
          "## Paired patient bootstrap, Tier-1 medians (model space, B = %d)" % B, "",
          "delta = OmicsBridge minus model; p_boot_one_sided = share of bootstrap samples in which OmicsBridge is not better.", "",
          btm.round(4).to_markdown(index=False), "",
          "## OmicsBridge ablations (test; the final model was chosen on validation, scripts/21)", "",
          "Tier 1", "", f(abl_tabs[1]), "", "Tier 2", "", f(abl_tabs[2]), ""]
    (OUT / "BENCHMARK_REPORT.md").write_text("\n".join(md))
    print("\n".join(md)); print(f"done ({time.time() - t0:.0f}s)")
