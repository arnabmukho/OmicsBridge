"""Step 4: model-space preprocessing. ALL statistics are fit on the 340 TRAIN patients only.

EXPR : log2(TPM+1); drop genes with log2TPM < 1 in >= 90% of train patients; keep top-N by
       train variance; z-score per gene (train mean / sd).
METH : promoter and body handled as two blocks of the METH modality. beta clipped to
       [1e-3, 1-1e-3] -> M = log2(b/(1-b)); genes with > 20% missing (train) dropped; remaining
       NaN imputed with train gene median (in M space); top-N by train variance; z-score.
CNV  : GISTIC2 states {-2..2}; top-N by train variance; model input = state/2; target = class
       index state+2 (5-class per gene).
Forced genes: the HNSC drivers in data/annotation/hnsc_driver_genes.txt are always kept in the three
       continuous blocks (EXPR, METH, CNV); pass --no-force-genes to select on variance alone.
GEN  : binary; genes mutated in >= 3% of train patients (top-N variance is meaningless for a
       matrix that is ~99.5% zeros); model input/target = 0/1.
Outputs: data/processed/model_space.npz (+ index/columns json) and artifacts/scalers.npz +
         artifacts/transform_config.json (used by predict_native for inverse transforms).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P, ART = ROOT / "data/processed", ROOT / "artifacts"
ART.mkdir(exist_ok=True)
N_TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
MUT_MIN_FREQ = 0.03
EPS = 1e-3
S = json.loads((ROOT / "data/splits.json").read_text())
train = S["train"]; cohort = sorted(S["train"] + S["val"] + S["test"])
cfg, scal, report = {"n_top": N_TOP, "beta_clip": EPS, "mut_min_freq": MUT_MIN_FREQ, "blocks": {}}, {}, {}


def load_force():
    """Genes always kept in the continuous blocks, whatever their variance (default: the HNSC drivers).

    Top-variance selection otherwise drops well-known drivers (PTEN, MYC, ERBB2, CUL3, ...), and a model
    that never sees a gene cannot be asked about it. Forcing 50 genes costs ~1% of the feature budget.
    Disable with --no-force-genes.
    """
    if "--no-force-genes" in sys.argv:
        return []
    f = ROOT / "data/annotation/hnsc_driver_genes.txt"
    if not f.exists():
        return []
    return [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]


FORCE = load_force()


def topvar(df, n):
    """Top-n by training variance, but genes in FORCE are kept first (they displace the weakest of the n)."""
    order = df.loc[train].var().sort_values(ascending=False).index
    keep = [g for g in order if g in set(FORCE)]
    rest = [g for g in order if g not in set(keep)]
    sel = keep + rest[:max(0, n - len(keep))]
    return df.loc[:, [g for g in order if g in set(sel)]]      # keep variance order for reproducibility


def zscore(name, df):
    mu, sd = df.loc[train].mean(), df.loc[train].std(ddof=0).replace(0, 1.0)
    scal[f"{name}_mean"], scal[f"{name}_sd"] = mu.to_numpy("float32"), sd.to_numpy("float32")
    return ((df - mu) / sd).astype("float32")


blocks = {}
# ---- EXPR
tpm = pd.read_parquet(P / "expr_tpm.parquet").loc[cohort]
lt = np.log2(tpm + 1)
low = (lt.loc[train] < 1).mean() >= 0.9
report["EXPR"] = {"genes_in": tpm.shape[1], "dropped_low_expr": int(low.sum())}
lt = topvar(lt.loc[:, ~low], N_TOP)
blocks["EXPR"] = zscore("EXPR", lt)
cfg["blocks"]["EXPR"] = {"modality": "EXPR", "type": "gaussian", "native": "TPM", "inverse": "tpm = 2**(z*sd+mean) - 1, clip >= 0"}
report["EXPR"]["kept"] = lt.shape[1]
report["EXPR"]["forced_genes_kept"] = sorted(set(FORCE) & set(lt.columns))
report["EXPR"]["min_train_var_kept_log2tpm"] = float(lt.loc[train].var().min())

# ---- METH promoter / body
for region in ("promoter", "body"):
    b = pd.read_parquet(P / f"meth_beta_{region}.parquet").loc[cohort]
    miss = b.loc[train].isna().mean() > 0.2
    b = b.loc[:, ~miss].clip(EPS, 1 - EPS)
    m = np.log2(b / (1 - b))
    m = m.fillna(m.loc[train].median())
    m = topvar(m, N_TOP)
    name = f"METH_{region}"
    blocks[name] = zscore(name, m)
    cfg["blocks"][name] = {"modality": "METH", "type": "gaussian", "native": "beta",
                           "inverse": "M = z*sd+mean; beta = 2**M/(1+2**M), clip [0,1]"}
    report[name] = {"genes_in": int(b.shape[1] + miss.sum()), "dropped_missing": int(miss.sum()), "kept": m.shape[1],
                    "forced_genes_kept": sorted(set(FORCE) & set(m.columns))}

# ---- CNV
cnv = pd.read_parquet(P / "cnv_gistic.parquet").loc[cohort].astype("float32")
cnv = topvar(cnv, N_TOP)
blocks["CNV"] = cnv
cfg["blocks"]["CNV"] = {"modality": "CNV", "type": "ordinal5", "native": "GISTIC state",
                        "inverse": "state = argmax(class) - 2"}
report["CNV"] = {"kept": cnv.shape[1], "forced_genes_kept": sorted(set(FORCE) & set(cnv.columns))}

# ---- GEN
mut = pd.read_parquet(P / "mut_binary_hgnc.parquet").loc[cohort].astype("float32")
keep = mut.loc[train].mean() >= MUT_MIN_FREQ
mut = mut.loc[:, keep]
blocks["GEN"] = mut
scal["GEN_prevalence"] = mut.loc[train].mean().to_numpy("float32")
cfg["blocks"]["GEN"] = {"modality": "GEN", "type": "bernoulli", "native": "binary 0/1 + probability",
                        "inverse": "p = sigmoid(logit); binary = p >= threshold (val-calibrated)"}
# GEN keeps its frequency rule: a driver mutated in under 3% of 340 training patients gives too few
# positives for a usable per-gene AUROC, so forcing it in would add noise rather than coverage.
report["GEN"] = {"kept": mut.shape[1], "min_freq": MUT_MIN_FREQ, "forced_genes_not_applied": True,
                 "drivers_present": sorted(set(FORCE) & set(mut.columns))}

order = ["GEN", "CNV", "METH_promoter", "METH_body", "EXPR"]
cfg["block_order"] = order
cfg["columns"] = {k: list(blocks[k].columns) for k in order}
cfg["patients"] = cohort
np.savez_compressed(P / "model_space.npz", **{k: blocks[k].to_numpy("float32") for k in order})
np.savez(ART / "scalers.npz", **scal)
(ART / "transform_config.json").write_text(json.dumps(cfg))
(ROOT / "results/preprocess_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=1))
