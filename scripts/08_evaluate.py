"""Step 7: evaluate a trained OmicsBridge run.

1. GEN thresholds: per-gene threshold maximising Youden's J on VAL (task CNV+METH+EXPR->GEN),
   saved to artifacts/gen_thresholds.json (genes with <2 val positives keep the train prevalence).
2. All 50 tasks on TEST (and VAL): native-space + model-space metrics -> results/eval_<run>_<split>.json,
   tidy table results/eval_<run>_<split>.csv.
3. Loss curves per task with saturation epoch (first epoch with val loss <= best*1.01).
4. Mean-collapse diagnostics for the primary task (GEN+CNV+METH->EXPR): per-gene r histogram vs
   mean baseline, per-gene r vs mean expression, predicted/observed SD ratio, per-patient scatter,
   observed-vs-predicted heatmaps (native TPM / beta).
5. Modality importance: predictability (mean per-gene Spearman when the modality is a target, all
   tasks) and informativeness (gain from adding modality a to the inputs, matched tasks) + heatmap.
6. UMAP of patient embeddings (TEST), coloured by input-modality set and by HPV status if available.
Figures use model space unless the title says "native".
Usage: python -I scripts/08_evaluate.py --run final
"""
import argparse, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS, MODALITIES  # noqa: E402
from omicsbridge.predict import load, predict_model_space, inverse_transform  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline, observed_model_space  # noqa: E402
from omicsbridge import metrics as Mx  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="final"); a = ap.parse_args()
FIG = ROOT / "figures" / a.run; FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"
from omicsbridge import ensemble as ENS  # noqa: E402
if (ROOT / "artifacts/final_spec.json").exists() and a.run == "final":
    _, D = load(ENS.final_spec()["runs"][0])
    model = ENS.embedding_model()
    _PRED = ENS.predict_all([t["name"] for t in TASKS], {"val": (D, D.idx["val"]), "test": (D, D.idx["test"])})
else:
    model, D = load(a.run); _PRED = None


def PMS(task, split):
    """Model-space prediction for a task on a split (ensemble if final_spec exists)."""
    if _PRED is not None:
        return None, _PRED[(task, split)]
    return predict_model_space(model, D, task, D.idx[split])
scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
PRIMARY = "GEN+CNV+METH->EXPR"


def savefig(n):
    plt.tight_layout(); plt.savefig(FIG / f"{n}.png"); plt.close()


# ---------------- 1. GEN thresholds on VAL ----------------
va = D.idx["val"]
_, pv = PMS("CNV+METH+EXPR->GEN", "val")
yv = D.x["GEN"][va].cpu().numpy(); genes = D.cfg["columns"]["GEN"]
thr = {}
for j, g in enumerate(genes):
    if yv[:, j].sum() >= 2:
        f, t, th = roc_curve(yv[:, j], pv["GEN"][:, j]); thr[g] = float(np.clip(th[np.argmax(t - f)], 1e-4, 1))
    else:
        thr[g] = float(scal["GEN_prevalence"][j])
if (ROOT / "artifacts/final_spec.json").exists() and "REFIT" in ENS.final_spec().get("description", "") and a.run == "final":
    # refit models have seen VAL: keep the out-of-sample thresholds calibrated by the 340-patient ensemble
    thr = json.loads((ROOT / "artifacts/gen_thresholds_340val.json").read_text())
else:
    (ROOT / "artifacts/gen_thresholds.json").write_text(json.dumps(thr))

# ---------------- 2. all tasks ----------------
def unified_scores(pred, idx):
    """Per-modality per-gene Spearman median in model space (comparable across modalities)."""
    obs = observed_model_space(D, idx); s = {}
    for m, p in pred.items():
        if m == "CNV": p, o = (p * np.arange(-2, 3)).sum(-1), obs["CNV"]
        else: o = obs[m]
        s[m] = float(np.nanmedian(Mx.continuous(p, o)["_gene_rho"]))
    return s


all_res, rows, uni = {}, [], {}
for split in ("val", "test"):
    idx = D.idx[split]; all_res[split] = {}
    for t in TASKS:
        _, p = PMS(t["name"], split)
        r = evaluate_preds(p, D, idx, scal, thr)
        all_res[split][t["name"]] = r
        if split == "test":
            uni[t["name"]] = unified_scores(p, idx)
            rows.append({"task": t["name"], "tier": t["tier"], **headline(r), **{f"uni_{k}": v for k, v in uni[t["name"]].items()}})
    (RES / f"eval_{a.run}_{split}.json").write_text(json.dumps(all_res[split], indent=1, default=float))
tab = pd.DataFrame(rows); tab.to_csv(RES / f"eval_{a.run}_test.csv", index=False)

# ---------------- 3. loss curves + saturation ----------------
tl = pd.read_csv(ROOT / "logs" / a.run / "task_losses.csv"); ep = pd.read_csv(ROOT / "logs" / a.run / "epochs.csv")
sat = {}
for name, g in tl.groupby("task"):
    best = g.val_loss.min(); sat[name] = int(g.epoch[g.val_loss <= best * 1.01 + 1e-12].iloc[0])
best_tot = ep.val_loss.min(); sat_total = int(ep.epoch[ep.val_loss <= best_tot * 1.01].iloc[0])
(RES / f"saturation_{a.run}.json").write_text(json.dumps({"total": sat_total, "best_epoch": int(ep.val_loss.idxmin() + 1), "per_task": sat}, indent=1))
fig, ax = plt.subplots(10, 5, figsize=(16, 26))
for axx, t in zip(ax.ravel(), TASKS):
    g = tl[tl.task == t["name"]]
    axx.plot(g.epoch, g.train_loss, ".", ms=2, c="#4C72B0", label="train (when active)")
    axx.plot(g.epoch, g.val_loss, "-", c="#C44E52", label="val")
    axx.axvline(sat[t["name"]], ls="--", c="k", lw=.8)
    axx.set_title(f"T{t['tier']} {t['name']}  sat={sat[t['name']]}", fontsize=7)
ax[0, 0].legend(fontsize=6, frameon=False); savefig("loss_curves_all_tasks")
plt.figure(figsize=(6, 3.5))
plt.plot(ep.epoch, ep.train_loss, label="train"); plt.plot(ep.epoch, ep.val_loss, label="val (all 50 tasks)")
plt.axvline(sat_total, ls="--", c="k", lw=.8, label=f"saturation epoch {sat_total}"); plt.legend(frameon=False); plt.xlabel("epoch")
savefig("loss_total")

# ---------------- 4. primary-task diagnostics ----------------
te = D.idx["test"]
sys.path.insert(0, str(ROOT / "scripts"))
_, p = PMS(PRIMARY, "test")
obs = observed_model_space(D, te)
pats = [D.patients[i] for i in te.tolist()]
nat_p = inverse_transform(p, D, pats, scal); nat_o = inverse_transform({"EXPR": obs["EXPR"]}, D, pats, scal)
cm = Mx.continuous(nat_p["EXPR_log2tpm"].values, nat_o["EXPR_log2tpm"].values)
mean_pred = np.zeros_like(obs["EXPR"]) + D.x["EXPR"][D.idx["train"]].mean(0).cpu().numpy()
cb = Mx.continuous(inverse_transform({"EXPR": mean_pred}, D, pats, scal)["EXPR_log2tpm"].values, nat_o["EXPR_log2tpm"].values)
mean_expr = nat_o["EXPR_log2tpm"].values.mean(0)
sd_ratio = p["EXPR"].std(0) / obs["EXPR"].std(0)
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
ax[0, 0].hist(cm["_gene_r"], bins=60, alpha=.7, label=f"OmicsBridge (median {np.nanmedian(cm['_gene_r']):.3f})", color="#C44E52")
ax[0, 0].hist(cb["_gene_r"][np.isfinite(cb["_gene_r"])], bins=60, alpha=.5, label="cohort-mean baseline", color="grey")
ax[0, 0].set_title("per-gene Pearson r, native log2TPM (test)"); ax[0, 0].legend(frameon=False)
ax[0, 1].hist(cm["_patient_r"], bins=40, alpha=.7, color="#C44E52", label=f"OmicsBridge (median {np.nanmedian(cm['_patient_r']):.3f})")
ax[0, 1].hist(cb["_patient_r"], bins=40, alpha=.5, color="grey", label=f"mean baseline (median {np.nanmedian(cb['_patient_r']):.3f})")
ax[0, 1].set_title("per-patient Pearson r (high even for the mean predictor!)"); ax[0, 1].legend(frameon=False)
ax[0, 2].scatter(mean_expr, cm["_gene_r"], s=2, alpha=.4, c="#C44E52"); ax[0, 2].set_xlabel("mean log2(TPM+1)"); ax[0, 2].set_ylabel("per-gene r")
ax[0, 2].set_title("per-gene r vs expression level")
ax[1, 0].hist(sd_ratio, bins=60, color="#55A868"); ax[1, 0].axvline(1, c="k", lw=.8)
ax[1, 0].set_title(f"pred SD / obs SD per gene (median {np.median(sd_ratio):.2f}); 0 = mean collapse")
ax[1, 1].scatter(nat_o["EXPR_log2tpm"].values[0], nat_p["EXPR_log2tpm"].values[0], s=2, alpha=.3)
ax[1, 1].set_title(f"one test patient: obs vs pred log2TPM (r={cm['_patient_r'][0]:.2f})"); ax[1, 1].set_xlabel("observed"); ax[1, 1].set_ylabel("predicted")
ax[1, 2].scatter(cm["_gene_r"], cm["_gene_rmse"], s=2, alpha=.4); ax[1, 2].set_xlabel("per-gene r"); ax[1, 2].set_ylabel("per-gene RMSE (log2TPM)")
savefig("primary_task_diagnostics")
top = np.argsort(-np.nan_to_num(cm["_gene_r"]))[:40]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
o = nat_o["EXPR_log2tpm"].iloc[:, top]; pr = nat_p["EXPR_log2tpm"].iloc[:, top]; order = np.argsort(o.iloc[:, 0].values)
vmin, vmax = np.percentile(o.values, [2, 98])
for axx, d, ttl in ((ax[0], o, "observed"), (ax[1], pr, "predicted")):
    im = axx.imshow(d.values[order].T, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axx.set_yticks(range(len(top))); axx.set_yticklabels(d.columns, fontsize=5); axx.set_title(f"{ttl} native log2(TPM+1), top-40 genes, test patients")
plt.colorbar(im, ax=ax); plt.savefig(FIG / "primary_heatmap_top_genes.png"); plt.close()
_, pm = PMS("GEN+CNV+EXPR->METH", "test")
nm_p = inverse_transform(pm, D, pats, scal); nm_o = inverse_transform({"METH": obs["METH"]}, D, pats, scal)
cmb = Mx.continuous(nm_p["METH_promoter_beta"].values, nm_o["METH_promoter_beta"].values)
tb = np.argsort(-np.nan_to_num(cmb["_gene_r"]))[:40]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for axx, d, ttl in ((ax[0], nm_o["METH_promoter_beta"], "observed"), (ax[1], nm_p["METH_promoter_beta"], "predicted")):
    im = axx.imshow(d.iloc[:, tb].values.T, aspect="auto", cmap="magma", vmin=0, vmax=1)
    axx.set_yticks(range(40)); axx.set_yticklabels(d.columns[tb], fontsize=5); axx.set_title(f"{ttl} native promoter beta (GEN+CNV+EXPR->METH)")
plt.colorbar(im, ax=ax); plt.savefig(FIG / "meth_heatmap_top_genes.png"); plt.close()
diag = {"primary_native_log2tpm": {k: v for k, v in cm.items() if not k.startswith("_")},
        "mean_baseline_native_log2tpm": {k: v for k, v in cb.items() if not k.startswith("_")},
        "pred_sd_ratio_median": float(np.median(sd_ratio)),
        "gene_r_by_expression_quartile": pd.Series(cm["_gene_r"]).groupby(pd.qcut(mean_expr, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])).median().to_dict()}
(RES / f"diagnostics_{a.run}.json").write_text(json.dumps(diag, indent=1, default=float))

# ---------------- 5. modality importance ----------------
M4 = MODALITIES
pred_tab = pd.DataFrame([{"target": m, "task": n, "score": s[m]} for n, s in uni.items() for m in s])
predictability = pred_tab.groupby("target").score.agg(["mean", "median", "count"]).sort_values("mean", ascending=False)
by = {(frozenset(t["inputs"]), frozenset(t["targets"])): t["name"] for t in TASKS}
gain = pd.DataFrame(index=M4, columns=M4, dtype=float); gain_n = gain.copy()
for add in M4:
    for tgt in M4:
        if add == tgt: continue
        diffs = []
        for t in TASKS:
            S, O = set(t["inputs"]), set(t["targets"])
            if tgt in O and add not in S and add not in O:
                k = (frozenset(S | {add}), frozenset(O))
                if k in by: diffs.append(uni[by[k]][tgt] - uni[t["name"]][tgt])
        gain.loc[add, tgt] = np.mean(diffs); gain_n.loc[add, tgt] = len(diffs)
informativeness = gain.mean(1).sort_values(ascending=False)
imp = pd.DataFrame({"predictability_mean_gene_spearman": predictability["mean"], "informativeness_mean_gain": informativeness})
imp["predictability_rank"] = imp.iloc[:, 0].rank(ascending=False).astype(int)
imp["informativeness_rank"] = imp.iloc[:, 1].rank(ascending=False).astype(int)
imp.to_csv(RES / f"modality_importance_{a.run}.csv"); gain.to_csv(RES / f"modality_gain_{a.run}.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
im = ax[0].imshow(gain.values.astype(float), cmap="RdBu_r", vmin=-np.nanmax(np.abs(gain.values.astype(float))), vmax=np.nanmax(np.abs(gain.values.astype(float))))
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(M4); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(M4)
ax[0].set_xlabel("target modality"); ax[0].set_ylabel("modality ADDED to inputs")
for i in range(4):
    for j in range(4):
        if i != j: ax[0].text(j, i, f"{gain.values[i, j]:+.3f}\n(n={int(gain_n.values[i, j])})", ha="center", va="center", fontsize=7)
ax[0].set_title("gain in per-gene Spearman from adding a modality"); plt.colorbar(im, ax=ax[0])
ax[1].bar(imp.index, imp.iloc[:, 0], color="#4C72B0", label="predictability"); ax[1].bar(imp.index, imp.iloc[:, 1], color="#DD8452", alpha=.8, label="informativeness")
ax[1].legend(frameon=False); ax[1].set_title("modality importance (test)")
savefig("modality_importance")

# ---------------- 6. UMAP of embeddings ----------------
import umap  # noqa: E402
from omicsbridge.model import ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED  # noqa: E402
embs, lab = [], []
in_sets = [c for r in range(1, 5) for c in combinations(M4, r)]
for S in in_sets:
    roles = torch.full((len(te), 4), ROLE_UNUSED, dtype=torch.long, device=te.device)
    for i, m in enumerate(M4):
        roles[:, i] = ROLE_INPUT if m in S else ROLE_TARGET
    x = {m: (D.x[m][te] if m in S else torch.zeros_like(D.x[m][te])) for m in M4}
    embs.append(model.embed(x, roles).cpu().numpy()); lab += ["+".join(S)] * len(te)
E = np.concatenate(embs); U = umap.UMAP(random_state=0).fit_transform(E)
full = np.array(lab) == "+".join(M4)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for s in in_sets:
    k = "+".join(s); mk = np.array(lab) == k
    ax[0].scatter(U[mk, 0], U[mk, 1], s=4, label=k)
ax[0].legend(fontsize=5, frameon=False, markerscale=2, ncol=2); ax[0].set_title("UMAP of patient embeddings, coloured by input modality set (test)")
pat_ids = np.tile(np.arange(len(te)), len(in_sets))
ax[1].scatter(U[:, 0], U[:, 1], s=4, c=pat_ids, cmap="tab20"); ax[1].set_title("same, coloured by patient (same patient = same colour)")
savefig("umap_embeddings")
print(tab.round(3).to_string()); print(imp.round(3)); print("saturation", sat_total)
