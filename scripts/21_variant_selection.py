"""Step 21: which OmicsBridge approach is best? Validation-only comparison of every OmicsBridge variant.

All variants are fitted on the same 340 training patients and scored on the 60 validation patients over all
50 tasks. The test set is not touched.

Variants (networks from scripts/train_final.py, incl. --stage ablation; RidgeCis = omicsbridge/ridge_cis.py)
  Transformer x1 / x5 (no cis | with cis)        task-conditioned transformer (r1 config), 1 or 5 seeds
  Multi-omics VAE x1 / x5 (no cis | with cis)    per-omics VAE + product-of-experts fusion (r3 config)
  Network ensemble x10 (no cis | with cis)       5 transformers + 5 multi-omics VAEs
  RidgeCis only                                  closed-form ridge + per-gene cis correction (no SGD)
  OmicsBridge                                    Network ensemble x10 (with cis) blended with RidgeCis per
                                                 (tier, modality): w * RidgeCis + (1 - w) * network; the released model
  OmicsBridge without cis heads                  the same blend on the networks without cis heads
  Ridge (reference)                              plain multi-output ridge

Selection criterion (same as scripts/15_select_blend.py): median over genes of the per-gene
Spearman correlation in model space (CNV through the expected state), averaged over the tasks that target a
modality, then over the four modalities. "Overall" = mean of the Tier-1 and Tier-2 criteria.

Honest scoring of the blends: their weights are themselves chosen on validation, so scoring them on the same
patients would favour them. Every variant is therefore scored by repeated 2-fold cross-fitting INSIDE the
validation set (R random halves): blend weights are chosen on one half and the variant is scored on the other
half, and vice versa. Non-blend variants are scored on exactly the same halves, so the comparison is paired.
(The networks' early-stopping epochs were also picked on validation; that bias is shared by every network
variant and by both blends.)

Outputs
  results/variants/variant_scores_val.csv        variant x (tier, modality): cross-fitted mean, sd, full-val score
  results/variants/variant_task_scores_val.csv   variant x task: full-validation criterion per task
  results/variants/variant_selection.md          ranking, paired tests, chosen variant
  results/variants/blend_curves_val.json         blend criterion vs weight (full validation)
  figures/variants/01_variant_ranking.png        overall cross-fitted score per variant (mean +- sd over halves)
  figures/variants/02_variant_by_modality.png    per tier x modality
  figures/variants/03_variant_task_heatmap.png   per-task delta vs plain ridge
  figures/variants/04_blend_weight_curves.png    criterion vs blend weight per tier x modality
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge import ensemble as ENS, ridge_cis  # noqa: E402
from omicsbridge.predict import load  # noqa: E402
from omicsbridge.evaluate import observed_model_space  # noqa: E402
from omicsbridge.plotstyle import plt, INK, INK2, GRID, SLOTS, DIV, style_ax  # noqa: E402

OUT = ROOT / "results/variants"; FIG = ROOT / "figures/variants"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
MODS = ("GEN", "CNV", "METH", "EXPR")
TF = ["r1_tf_ridge_lr1e4"] + [f"r1_s{i}" for i in range(1, 5)]
MAE = ["r3_mae_ridge_lr1e4"] + [f"r3_s{i}" for i in range(1, 5)]
C = lambda rs: [r + "_cis" for r in rs]  # noqa: E731
NET = {"Transformer ×1 (no cis)": TF[:1], "Transformer ×5 (no cis)": TF, "Multi-omics VAE ×1 (no cis)": MAE[:1],
       "Multi-omics VAE ×5 (no cis)": MAE, "Network ensemble ×10 (no cis)": TF + MAE,
       "Transformer ×1 (with cis)": C(TF[:1]), "Transformer ×5 (with cis)": C(TF), "Multi-omics VAE ×1 (with cis)": C(MAE[:1]),
       "Multi-omics VAE ×5 (with cis)": C(MAE), "Network ensemble ×10 (with cis)": C(TF + MAE)}
FINAL = "OmicsBridge"   # = Network ensemble x10 (with cis) blended with RidgeCis: the released model
BLENDS = {"OmicsBridge without cis heads": "Network ensemble ×10 (no cis)", FINAL: "Network ensemble ×10 (with cis)"}
RC, RIDGE = "RidgeCis only", "Ridge (reference)"
W = np.round(np.arange(0, 1.01, 0.1), 2)
R = 10  # repeated random halvings of the validation set


def ranks(x):
    return rankdata(x, axis=0)


def gene_spearman(p, o):
    """median over genes of Spearman(pred, obs) across patients (rows)."""
    a = ranks(p); b = ranks(o)
    a = a - a.mean(0); b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, (a * b).sum(0) / den, np.nan)
    return float(np.nanmedian(r)) if np.isfinite(r).any() else np.nan


def vec(p, m):
    return (p * np.arange(-2, 3)).sum(-1) if m == "CNV" else p


def score(p, m, rows):
    return gene_spearman(vec(p, m)[rows], OBS[m][rows])


def report(ov, sc, tests):
    """Markdown report + figure 01 (also runnable alone: --report-only, from the saved CSVs)."""
    best = ov.variant.iloc[0]
    piv = sc.pivot_table(index="variant", columns=["tier", "modality"], values="crossfit_mean").loc[ov.variant]
    md = ["# Which OmicsBridge approach is best? (validation only, n = 60; trained on 340)", "",
          f"Criterion: median per-gene Spearman (model space), mean over tasks per modality, then over modalities; overall = mean of Tier 1 and Tier 2. "
          f"Scores are repeated 2-fold cross-fitted inside validation ({R} random halvings; blend weights chosen on one half, scored on the other). Test set not used.", "",
          "## Ranking", "", ov.round(4).to_markdown(index=False), "",
          "## Per tier and target modality (cross-fitted)", "", piv.round(4).to_markdown(), "",
          f"## Paired comparison: **{best}** vs every other variant", "",
          "halves_best_wins: of the 2R validation halves, how many score higher for the best variant. "
          "task_targets_best_wins: of the 76 (task, target) pairs, how many score higher (Wilcoxon signed-rank p over those pairs).", "",
          tests.assign(wilcoxon_p_tasks=tests.wilcoxon_p_tasks.map("{:.1e}".format)).round(4).to_markdown(index=False), "",
          f"**Selected approach: {best}.**", ""]
    (OUT / "variant_selection.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)

    # ---- figures ----
    global fam
    fam = lambda v: SLOTS[0] if v.startswith("OmicsBridge") else SLOTS[1] if v.startswith("Ridge") else SLOTS[2] if v.startswith("Network") else SLOTS[6] if v.startswith("Transformer") else SLOTS[3]  # noqa: E731
    o = ov.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(o))
    ax.errorbar(o.overall_crossfit, y, xerr=o.overall_crossfit_sd, fmt="none", ecolor=GRID, elinewidth=3, capsize=0, zorder=1)
    for yi, (_, r) in zip(y, o.iterrows()):
        star = r.variant == best   # selected variant: large star
        ax.scatter(r.overall_crossfit, yi, s=220 if star else 55, marker="*" if star else "o", color=fam(r.variant),
                   edgecolors="white", linewidths=1 if star else 1.5, zorder=4 if star else 3)
        ax.text(r.overall_crossfit + r.overall_crossfit_sd + 0.002, yi, f"{r.overall_crossfit:.3f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, o.variant); style_ax(ax)
    ax.set_xlabel("Validation criterion (median per-gene Spearman; mean ± sd over 2×%d cross-fitted halves)" % R)
    ax.set_title("OmicsBridge variants, all 50 tasks (validation n = 60, trained on 340)", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
               ((SLOTS[0], "OmicsBridge (networks + RidgeCis blend)"), (SLOTS[2], "Network ensemble (transformers + VAEs)"), (SLOTS[6], "Transformer"),
                (SLOTS[3], "Multi-omics VAE"), (SLOTS[1], "Closed form (ridge)"))]
    ax.legend(handles=handles, loc="upper left", fontsize=6.5)
    fig.savefig(FIG / "01_variant_ranking.png"); plt.close(fig)


def figures(ov, sc, task_full, bc):
    """Figures 02-04 from the saved outputs (also run by --report-only)."""
    cells = [(tier, m) for tier in (1, 2) for m in MODS]
    cell_tasks = {(tier, m): [t["name"] for t in TASKS if t["tier"] == tier and m in t["targets"]] for tier, m in cells}
    tier_of = {t["name"]: t["tier"] for t in TASKS}
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharey=True)
    order = list(ov.variant)[::-1]
    for (tier, m), ax in zip(cells, axes.flat):
        s = sc[(sc.tier == tier) & (sc.modality == m)].set_index("variant").loc[order]
        yy = np.arange(len(s))
        ax.errorbar(s.crossfit_mean, yy, xerr=s.crossfit_sd, fmt="none", ecolor=GRID, elinewidth=3, zorder=1)
        ax.scatter(s.crossfit_mean, yy, s=28, c=[fam(v) for v in s.index], edgecolors="white", linewidths=1, zorder=3)
        ax.set_title(f"Tier {tier} → {m} ({len(cell_tasks[(tier, m)])} tasks)", fontsize=8); style_ax(ax)
        ax.set_yticks(yy, s.index, fontsize=6.5)
    fig.supxlabel("Validation per-gene Spearman (cross-fitted mean ± sd)", fontsize=8)
    fig.suptitle("OmicsBridge variants by tier and target modality", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "02_variant_by_modality.png"); plt.close(fig)

    delta = task_full[[v for v in ov.variant if v != RIDGE]].sub(task_full[RIDGE], axis=0)
    delta.index = [f"{tn} [{m}]" for tn, m in delta.index]
    delta = delta.loc[sorted(delta.index, key=lambda s: (tier_of[s.split(" [")[0]], s))]
    lim = np.nanpercentile(np.abs(delta.values), 98)
    fig, ax = plt.subplots(figsize=(7.5, 12))
    im = ax.imshow(delta.values, aspect="auto", cmap=DIV, vmin=-lim, vmax=lim)
    ax.set_xticks(range(delta.shape[1]), delta.columns, rotation=55, ha="right", fontsize=6.5)
    ax.set_yticks(range(delta.shape[0]), delta.index, fontsize=5.5)
    n1 = sum(tier_of[s.split(" [")[0]] == 1 for s in delta.index)
    ax.axhline(n1 - 0.5, color=INK, lw=0.8); ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Δ per-gene Spearman vs plain ridge (validation)")
    ax.set_title("Per task and target: each OmicsBridge variant minus ridge\n(rows above the line: Tier 1; below: Tier 2)", loc="left")
    fig.savefig(FIG / "03_variant_task_heatmap.png"); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True)
    for (tier, m), ax in zip(cells, axes.flat):
        for b, cv in bc["curves"].items():
            col = SLOTS[0] if b == FINAL else SLOTS[2]
            ax.plot(W, cv[f"{tier}:{m}"], color=col, lw=2, label="OmicsBridge (networks with cis)" if b == FINAL else "OmicsBridge without cis heads")
            wb = bc["chosen_full_val"][b][f"{tier}:{m}"]; ax.scatter(wb, cv[f"{tier}:{m}"][int(round(wb * 10))], s=30, color=col, edgecolors="white", zorder=3)
        ax.set_title(f"Tier {tier} → {m}", fontsize=8); style_ax(ax, "both")
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.supxlabel("Blend weight w on RidgeCis (0 = network only, 1 = RidgeCis only)", fontsize=8)
    fig.supylabel("Validation per-gene Spearman", fontsize=8)
    fig.suptitle("Blend weight curves (full validation; dot = chosen weight)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "04_blend_weight_curves.png"); plt.close(fig)


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        ov_, sc_ = pd.read_csv(OUT / "variant_overall_val.csv"), pd.read_csv(OUT / "variant_scores_val.csv")
        report(ov_, sc_, pd.read_csv(OUT / "variant_paired_tests_val.csv"))
        figures(ov_, sc_, pd.read_csv(OUT / "variant_task_scores_val.csv", index_col=[0, 1]),
                json.loads((OUT / "blend_curves_val.json").read_text())); sys.exit(0)
    t0 = time.time()
    _, D = load(C(TF)[0]); va, tr = D.idx["val"], D.idx["train"]
    obs = observed_model_space(D, va); OBS = {m: (obs[m] - 2 if m == "CNV" else obs[m]).astype(float) for m in MODS}
    nva = len(va); cohorts = {"val": (D, va)}

    # ---- predictions on validation (running sums per network group; each checkpoint loaded once) ----
    member_of = {}
    for g, runs in NET.items():
        for r in runs: member_of.setdefault(r, []).append(g)
    sums = {g: {} for g in NET}
    for r, groups in member_of.items():
        p = ENS.predict_all(TASKS, cohorts, runs=[r], blend=False)
        for (tn, _), d in p.items():
            for m, a in d.items():
                for g in groups:
                    s = sums[g].setdefault(tn, {})
                    s[m] = s.get(m, 0) + a.astype(np.float32)
        print(f"{r} predicted ({time.time() - t0:.0f}s)", flush=True)
    P = {g: {tn: {m: a / len(NET[g]) for m, a in d.items()} for tn, d in sums[g].items()} for g in NET}
    P[RC] = {t["name"]: ridge_cis.fit_predict(D, t, tr, cohorts)["val"] for t in TASKS}
    P[RIDGE] = {t["name"]: ridge_cis.fit_predict(D, t, tr, cohorts, use_cis=False)["val"] for t in TASKS}
    print(f"ridge variants done ({time.time() - t0:.0f}s)", flush=True)

    cells = [(tier, m) for tier in (1, 2) for m in MODS]
    cell_tasks = {(tier, m): [t["name"] for t in TASKS if t["tier"] == tier and m in t["targets"]] for tier, m in cells}
    tier_of = {t["name"]: t["tier"] for t in TASKS}

    def blend(base, w_of):
        return {tn: {m: w_of[(tier_of[tn], m)] * P[RC][tn][m] + (1 - w_of[(tier_of[tn], m)]) * P[base][tn][m]
                     for m in d} for tn, d in P[base].items()}

    def choose_w(base, rows):
        w_of, curves = {}, {}
        for c in cells:
            sc = [np.nanmean([score(w * P[RC][tn][c[1]] + (1 - w) * P[base][tn][c[1]], c[1], rows) for tn in cell_tasks[c]]) for w in W]
            w_of[c] = float(W[int(np.nanargmax(sc))]); curves[f"{c[0]}:{c[1]}"] = sc
        return w_of, curves

    # ---- full-validation scores (blends with in-sample weights; reported for reference only) ----
    allrows = np.arange(nva); full_w, curves = {}, {}
    for b, base in BLENDS.items():
        full_w[b], curves[b] = choose_w(base, allrows); P[b] = blend(base, full_w[b])
    variants = list(NET) + [RC, RIDGE] + list(BLENDS)
    task_full = pd.DataFrame({v: {(tn, m): score(P[v][tn][m], m, allrows) for tn, d in P[v].items() for m in d} for v in variants})
    print(f"full-val scores done ({time.time() - t0:.0f}s)", flush=True)

    # ---- repeated 2-fold cross-fitting inside validation ----
    rng = np.random.default_rng(0); cf = {v: {c: [] for c in cells} for v in variants}; cf_task = {v: {} for v in variants}
    for rep in range(R):
        perm = rng.permutation(nva); halves = (perm[: nva // 2], perm[nva // 2:])
        for fit_rows, ev_rows in (halves, halves[::-1]):
            Pb = {b: blend(base, choose_w(base, fit_rows)[0]) for b, base in BLENDS.items()}
            for v in variants:
                pv = Pb.get(v, P[v])
                for c in cells:
                    s = [score(pv[tn][c[1]], c[1], ev_rows) for tn in cell_tasks[c]]
                    cf[v][c].append(np.nanmean(s))
                    for tn, x in zip(cell_tasks[c], s): cf_task[v].setdefault((tn, c[1]), []).append(x)
        print(f"cross-fit rep {rep + 1}/{R} ({time.time() - t0:.0f}s)", flush=True)

    # ---- tables ----
    rows = []
    for v in variants:
        for c in cells:
            full = np.nanmean([task_full.loc[(tn, c[1]), v] for tn in cell_tasks[c]])
            rows.append({"variant": v, "tier": c[0], "modality": c[1], "crossfit_mean": np.mean(cf[v][c]),
                         "crossfit_sd": np.std(cf[v][c]), "full_val": full})
    sc = pd.DataFrame(rows); sc.to_csv(OUT / "variant_scores_val.csv", index=False)
    task_full.index.names = ["task", "target"]; task_full.to_csv(OUT / "variant_task_scores_val.csv")

    def overall(v, key="crossfit"):
        s = sc[sc.variant == v]
        if key == "crossfit":   # per half: mean over modalities per tier, then over tiers
            arr = np.array([cf[v][c] for c in cells])          # (8, 2R)
            return arr[:4].mean(0) / 2 + arr[4:].mean(0) / 2
        return s.groupby("tier").full_val.mean().mean()
    ov = pd.DataFrame({"variant": variants,
                       "overall_crossfit": [overall(v).mean() for v in variants],
                       "overall_crossfit_sd": [overall(v).std() for v in variants],
                       "tier1_crossfit": [sc[(sc.variant == v) & (sc.tier == 1)].crossfit_mean.mean() for v in variants],
                       "tier2_crossfit": [sc[(sc.variant == v) & (sc.tier == 2)].crossfit_mean.mean() for v in variants],
                       "overall_full_val": [overall(v, "full") for v in variants]}).sort_values("overall_crossfit", ascending=False)
    ov.to_csv(OUT / "variant_overall_val.csv", index=False)
    best = ov.variant.iloc[0]

    # paired tests: best vs each other variant, over the 2R halves (overall) and over the 75 task-target pairs
    keys = sorted(cf_task[best])
    tests = []
    for v in variants:
        if v == best: continue
        a, b = overall(best), overall(v)
        ta = np.array([np.nanmean(cf_task[best][k]) for k in keys]); tb = np.array([np.nanmean(cf_task[v][k]) for k in keys])
        ok = np.isfinite(ta) & np.isfinite(tb)
        tests.append({"vs": v, "delta_overall": float((a - b).mean()), "halves_best_wins": int((a > b).sum()), "halves": len(a),
                      "task_targets_best_wins": int((ta[ok] > tb[ok]).sum()), "task_targets": int(ok.sum()),
                      "wilcoxon_p_tasks": float(wilcoxon(ta[ok], tb[ok]).pvalue) if (ta[ok] != tb[ok]).any() else 1.0})
    tests = pd.DataFrame(tests); tests.to_csv(OUT / "variant_paired_tests_val.csv", index=False)
    (OUT / "blend_curves_val.json").write_text(json.dumps({"weights": W.tolist(), "curves": curves,
                                                          "chosen_full_val": {b: {f"{k[0]}:{k[1]}": w for k, w in d.items()} for b, d in full_w.items()}}, indent=1))
    report(ov, sc, tests)
    figures(ov, sc, task_full, json.loads((OUT / "blend_curves_val.json").read_text()))

    print(f"done ({time.time() - t0:.0f}s)")
