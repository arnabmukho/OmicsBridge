"""Evaluation metrics. Continuous metrics work in any space (native or model); the caller decides.

continuous(pred, obs)  -> per-patient & per-gene Pearson/Spearman, per-gene RMSE, R^2
binary(prob, obs, thr) -> per-gene AUROC / AUPRC / balanced accuracy (genes with >=2 positives)
cnv(prob5, states)     -> per-gene balanced accuracy (5-class), gain/loss AUROC, Spearman of E[state]
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score


def _rowcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)


def _rank(x, axis):
    return rankdata(x, axis=axis)  # vectorised; average ranks for ties


def continuous(pred, obs):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    gene_r = _rowcorr(pred.T, obs.T); pat_r = _rowcorr(pred, obs)
    # per-patient r after removing the cohort-mean profile (observed mean, applied to both): patient-specific signal only
    mu = obs.mean(0, keepdims=True); pat_r_c = _rowcorr(pred - mu, obs - mu)
    gene_rho = _rowcorr(_rank(pred, 0).T, _rank(obs, 0).T); pat_rho = _rowcorr(_rank(pred, 1), _rank(obs, 1))
    rmse = np.sqrt(((pred - obs) ** 2).mean(0))
    sst = ((obs - obs.mean(0)) ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2_gene = 1 - ((pred - obs) ** 2).sum(0) / sst
    r2_global = 1 - ((pred - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
    return {
        "per_gene_pearson_median": float(np.nanmedian(gene_r)), "per_gene_spearman_median": float(np.nanmedian(gene_rho)),
        "per_patient_pearson_median": float(np.nanmedian(pat_r)), "per_patient_spearman_median": float(np.nanmedian(pat_rho)),
        "per_patient_centered_pearson_median": float(np.nanmedian(pat_r_c)),
        "per_gene_rmse_median": float(np.median(rmse)), "per_gene_r2_median": float(np.nanmedian(r2_gene[sst > 0])),
        "r2_global": float(r2_global), "frac_genes_r_gt_0.3": float(np.nanmean(gene_r > 0.3)),
        "_gene_r": gene_r, "_gene_rho": gene_rho, "_patient_r": pat_r, "_patient_r_centered": pat_r_c, "_gene_rmse": rmse, "_gene_r2": r2_gene,
    }


def binary(prob, obs, thr=0.5, min_pos=2):
    prob, obs = np.asarray(prob, float), np.asarray(obs).astype(int)
    thr = np.broadcast_to(np.asarray(thr, float), (prob.shape[1],))
    auc, ap, bacc, keep = [], [], [], []
    for j in range(obs.shape[1]):
        y = obs[:, j]
        if min_pos <= y.sum() <= len(y) - 1:
            auc.append(roc_auc_score(y, prob[:, j])); ap.append(average_precision_score(y, prob[:, j]))
            bacc.append(balanced_accuracy_score(y, prob[:, j] >= thr[j])); keep.append(j)
    ap_base = obs[:, keep].mean(0) if keep else np.array([])
    return {"n_genes_evaluable": len(keep), "auroc_median": float(np.median(auc)) if auc else np.nan,
            "auprc_median": float(np.median(ap)) if ap else np.nan,
            "auprc_lift_median": float(np.median(np.array(ap) / ap_base)) if ap else np.nan,
            "balanced_acc_median": float(np.median(bacc)) if bacc else np.nan,
            "_auroc": np.array(auc), "_genes": np.array(keep)}


def cnv(prob5, states):
    prob5, states = np.asarray(prob5, float), np.asarray(states).astype(int)
    pred = prob5.argmax(-1) - 2
    ev = (prob5 * np.arange(-2, 3)).sum(-1)
    bacc, auc_gain, auc_loss = [], [], []
    for j in range(states.shape[1]):
        y = states[:, j]
        if len(np.unique(y)) > 1:
            bacc.append(balanced_accuracy_score(y, pred[:, j]))
        g = (y >= 1).astype(int); l = (y <= -1).astype(int)
        if 2 <= g.sum() <= len(g) - 2: auc_gain.append(roc_auc_score(g, prob5[:, j, 3:].sum(-1)))
        if 2 <= l.sum() <= len(l) - 2: auc_loss.append(roc_auc_score(l, prob5[:, j, :2].sum(-1)))
    c = continuous(ev, states)
    return {"balanced_acc_5class_median": float(np.median(bacc)), "accuracy": float((pred == states).mean()),
            "auroc_gain_median": float(np.median(auc_gain)) if auc_gain else np.nan,
            "auroc_loss_median": float(np.median(auc_loss)) if auc_loss else np.nan,
            "expected_state_per_gene_spearman_median": c["per_gene_spearman_median"],
            "expected_state_per_patient_pearson_median": c["per_patient_pearson_median"],
            "_gene_rho": c["_gene_rho"]}
