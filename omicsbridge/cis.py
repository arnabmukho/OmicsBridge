"""Cis features: for every target feature (gene g of the target modality), the same gene's values in the
OTHER modalities, taken from the full processed matrices (not only the top-5000 model-space columns).

  target EXPR  g -> CNV_g, promoter M_g, body M_g, mut_g
  target METH  g -> CNV_g, log2TPM_g, mut_g            (promoter and body columns alike)
  target CNV   g -> log2TPM_g, promoter M_g, body M_g, mut_g
  target GEN   g -> log2TPM_g, CNV_g, promoter M_g, body M_g
Only channels whose source modality is a task INPUT are used. Each channel is standardised per gene on
the training patients; a missing gene/patient is 0 (= the training mean) and a per-gene availability
flag is appended so the model can tell "absent" from "average".
Returns a tensor (n_patients_all, D_target, k) aligned to OmicsData.patients.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
_RAW = {}


def _raw(name):
    if name not in _RAW:
        f = {"CNV": "cnv_gistic", "EXPR": "expr_tpm", "PROM": "meth_beta_promoter", "BODY": "meth_beta_body", "GEN": "mut_binary"}[name]
        d = pd.read_parquet(ROOT / f"data/processed/{f}.parquet")
        d = d.loc[:, ~d.columns.duplicated()]
        if name == "EXPR": d = np.log2(d + 1)
        if name in ("PROM", "BODY"):
            b = d.clip(1e-3, 1 - 1e-3); d = np.log2(b / (1 - b))
        _RAW[name] = d.astype(np.float32)
    return _RAW[name]


CHANNELS = {"EXPR": [("CNV", "CNV"), ("PROM", "METH"), ("BODY", "METH"), ("GEN", "GEN")],
            "METH": [("CNV", "CNV"), ("EXPR", "EXPR"), ("GEN", "GEN")],
            "CNV": [("EXPR", "EXPR"), ("PROM", "METH"), ("BODY", "METH"), ("GEN", "GEN")],
            "GEN": [("EXPR", "EXPR"), ("CNV", "CNV"), ("PROM", "METH"), ("BODY", "METH")]}


def build_cis(D, target, inputs, train_idx=None, device="cuda"):
    cfg = json.loads((ROOT / "artifacts/transform_config.json").read_text())
    genes = (cfg["columns"]["METH_promoter"] + cfg["columns"]["METH_body"]) if target == "METH" else cfg["columns"][target]
    pats = D.patients
    tr = (train_idx if train_idx is not None else D.idx["train"]).cpu().numpy()
    chans = []
    for raw, src in CHANNELS[target]:
        if src not in inputs:
            continue
        d = _raw(raw).reindex(index=pats)
        a = d.reindex(columns=genes).to_numpy()                     # n x G (NaN where gene/patient absent)
        mu, sd = np.nanmean(a[tr], 0), np.nanstd(a[tr], 0)
        ok = np.isfinite(mu) & (sd > 1e-6)
        z = np.where(ok, (a - np.nan_to_num(mu)) / np.where(ok, sd, 1), 0)
        chans += [np.nan_to_num(z, nan=0.0).clip(-6, 6), np.broadcast_to(ok, a.shape).astype(np.float32)]
    return torch.tensor(np.stack(chans, -1), dtype=torch.float32, device=device)
