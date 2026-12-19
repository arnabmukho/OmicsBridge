"""Uniform evaluation of model-space predictions (from OmicsBridge or any baseline).

Observed native matrices are obtained by inverse-transforming the observed model-space data
with the same saved scalers. This is exact for TPM, CNV and mutation; for methylation it equals
the observed beta except for the [1e-3, 1-1e-3] clip and train-median imputation of the few
missing values (documented in the README).
"""
import numpy as np, torch

from . import metrics as M
from .predict import inverse_transform


def observed_model_space(D, idx):
    x = D.batch(idx)
    return {"GEN": x["GEN"].cpu().numpy(), "CNV": D.cnv_class[idx].cpu().numpy(),
            "METH": x["METH"].cpu().numpy(), "EXPR": x["EXPR"].cpu().numpy()}


def evaluate_preds(pred, D, idx, scal, thr=None, keep_arrays=False):
    """pred: {mod: model-space prediction}; GEN = probabilities, CNV = (B,G,5) probs,
    METH/EXPR = z-scores. Returns {block: {"native": {...}, "model": {...}}}."""
    obs = observed_model_space(D, idx)
    pats = [D.patients[i] for i in idx.tolist()]
    obs_in = {m: obs[m] for m in pred}
    if "CNV" in obs_in:
        obs_in["CNV"] = np.eye(5)[obs["CNV"]]  # one-hot -> argmax gives the observed state
    nat_p = inverse_transform(pred, D, pats, scal, thr)
    nat_o = inverse_transform(obs_in, D, pats, scal, None)
    out = {}
    strip = (lambda d: d) if keep_arrays else (lambda d: {k: v for k, v in d.items() if not k.startswith("_")})
    if "EXPR" in pred:
        out["EXPR"] = {"native_tpm": strip(M.continuous(nat_p["EXPR_tpm"].values, nat_o["EXPR_tpm"].values)),
                       "native_log2tpm": strip(M.continuous(nat_p["EXPR_log2tpm"].values, nat_o["EXPR_log2tpm"].values)),
                       "model_z": strip(M.continuous(pred["EXPR"], obs["EXPR"]))}
    if "METH" in pred:
        n = D.n_prom
        for k, sl in (("promoter", slice(0, n)), ("body", slice(n, None))):
            out[f"METH_{k}"] = {"native_beta": strip(M.continuous(nat_p[f"METH_{k}_beta"].values, nat_o[f"METH_{k}_beta"].values)),
                                "model_z": strip(M.continuous(pred["METH"][:, sl], obs["METH"][:, sl]))}
    if "CNV" in pred:
        out["CNV"] = {"native_state": strip(M.cnv(pred["CNV"], obs["CNV"] - 2))}
    if "GEN" in pred:
        t = np.array([thr.get(g, 0.5) for g in D.cfg["columns"]["GEN"]]) if thr else 0.5
        out["GEN"] = {"native_binary": strip(M.binary(pred["GEN"], obs["GEN"], t))}
    return out


def headline(res):
    """One scalar per block for tables: per-gene Pearson (continuous), AUROC (GEN), balanced acc (CNV)."""
    h = {}
    for b, r in res.items():
        if b == "EXPR": h["EXPR_gene_r(TPM)"] = r["native_tpm"]["per_gene_pearson_median"]; h["EXPR_patient_r(TPM)"] = r["native_tpm"]["per_patient_pearson_median"]; h["EXPR_patient_r_centered(TPM)"] = r["native_tpm"]["per_patient_centered_pearson_median"]
        elif b.startswith("METH"): h[f"{b}_gene_r(beta)"] = r["native_beta"]["per_gene_pearson_median"]; h[f"{b}_patient_r(beta)"] = r["native_beta"]["per_patient_pearson_median"]; h[f"{b}_patient_r_centered(beta)"] = r["native_beta"]["per_patient_centered_pearson_median"]
        elif b == "CNV": h["CNV_bacc5"] = r["native_state"]["balanced_acc_5class_median"]; h["CNV_gene_rho"] = r["native_state"]["expected_state_per_gene_spearman_median"]
        elif b == "GEN": h["GEN_auroc"] = r["native_binary"]["auroc_median"]
    return h
