"""predict_native(task, patient_ids): model predictions in the ORIGINAL data formats.

Returns a dict of DataFrames, one per target block, each indexed by patient (rows) with gene
symbols as columns, matching the observed native matrices' layout restricted to the modelled
genes (data/processed/*.parquet):
  EXPR          -> {"EXPR_tpm": TPM, "EXPR_log2tpm": log2(TPM+1)}
  METH          -> {"METH_promoter_beta": beta, "METH_body_beta": beta}
  CNV           -> {"CNV_state": int in {-2..2}, "CNV_prob": 5-class probs (MultiIndex columns)}
  GEN           -> {"GEN_prob": P(mutated), "GEN_binary": 0/1 at the validation-calibrated threshold}
Inverse transforms use only saved artifacts (artifacts/scalers.npz, transform_config.json,
gen_thresholds.json), so predictions are reproducible outside the training session.

Inputs for the task's INPUT modalities are always read from the observed model-space data of
those patients; target modalities are never shown to the model.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch

from .model import OmicsBridge, MODS, ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED
from .tasks import TASKS
from .data import OmicsData

ROOT = Path(__file__).resolve().parents[1]
_CACHE = {}
_DATA = {}


def _resolve_task(task):
    if isinstance(task, int):
        return TASKS[task]
    if isinstance(task, str):
        return next(t for t in TASKS if t["name"] == task)
    S, O = task  # (inputs, targets)
    return next(t for t in TASKS if set(t["inputs"]) == set(S) and set(t["targets"]) == set(O))


def load(run="final", ckpt="best.pt", device="cuda"):
    key = (run, ckpt, device)
    if key not in _CACHE:
        ck = torch.load(ROOT / "artifacts/checkpoints" / run / ckpt, map_location=device, weights_only=False)
        c = json.loads((ROOT / "logs" / run / "config.json").read_text())
        from .build import build_model
        m = build_model(c, c["dims"]).to(device)
        m.load_state_dict(ck["state"]); m.eval()
        dk = (device, c.get("pw_cap", 30.0))
        if dk not in _DATA:
            _DATA[dk] = OmicsData(device, pw_cap=dk[1])          # one shared data object (cis attached once)
        while len(_CACHE) >= 4:                                  # bounded model cache (GPU memory)
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (m, _DATA[dk])
    return _CACHE[key]


def inverse_transform(block_outputs, D, cols, scal, thresholds=None):
    """Model-space outputs (numpy) -> native DataFrames. block_outputs keys: GEN, CNV, METH, EXPR."""
    cfg, out = D.cfg, {}
    idx = pd.Index(cols, name="patient")
    if "EXPR" in block_outputs:
        g = D.cfg["columns"]["EXPR"]
        l2 = block_outputs["EXPR"] * scal["EXPR_sd"] + scal["EXPR_mean"]
        out["EXPR_log2tpm"] = pd.DataFrame(l2, idx, g)
        out["EXPR_tpm"] = pd.DataFrame(np.clip(np.exp2(l2) - 1, 0, None), idx, g)
    if "METH" in block_outputs:
        z = block_outputs["METH"]; n = D.n_prom
        for name, zz in (("promoter", z[:, :n]), ("body", z[:, n:])):
            M = zz * scal[f"METH_{name}_sd"] + scal[f"METH_{name}_mean"]
            beta = np.clip(np.exp2(M) / (1 + np.exp2(M)), 0, 1)
            out[f"METH_{name}_beta"] = pd.DataFrame(beta, idx, cfg["columns"][f"METH_{name}"])
    if "CNV" in block_outputs:
        p = block_outputs["CNV"]  # (B, G, 5) probabilities
        g = cfg["columns"]["CNV"]
        out["CNV_state"] = pd.DataFrame(p.argmax(-1) - 2, idx, g).astype("int8")
        out["CNV_prob"] = pd.DataFrame(p.reshape(len(idx), -1), idx,
                                       pd.MultiIndex.from_product([g, [-2, -1, 0, 1, 2]], names=["gene", "state"]))
    if "GEN" in block_outputs:
        g = cfg["columns"]["GEN"]; p = block_outputs["GEN"]
        thr = np.array([thresholds.get(x, 0.5) for x in g]) if thresholds else 0.5
        out["GEN_prob"] = pd.DataFrame(p, idx, g)
        out["GEN_binary"] = pd.DataFrame((p >= thr).astype("int8"), idx, g)
    return out


@torch.no_grad()
def predict_model_space(model, D, task, idx, x=None):
    t = _resolve_task(task)
    roles = torch.full((len(idx), 4), ROLE_UNUSED, dtype=torch.long, device=idx.device)
    for i, m in enumerate(MODS):
        if m in t["inputs"]: roles[:, i] = ROLE_INPUT
        if m in t["targets"]: roles[:, i] = ROLE_TARGET
    if getattr(model, "uses_cis", False) and x is None:
        from .cis import attach_cis
        attach_cis(D)
    x = x if x is not None else D.batch(idx)
    x = {m: (x[m] if m in t["inputs"] else torch.zeros_like(x[m])) for m in MODS} | {k: v for k, v in x.items() if k.startswith("cis_")}  # targets never seen; cis gated by roles
    out = model(x, roles)
    res = {}
    for m in t["targets"]:
        if m == "CNV": res[m] = out[m].softmax(-1).cpu().numpy()
        elif m == "GEN": res[m] = torch.sigmoid(out[m]).cpu().numpy()
        else: res[m] = out[m].float().cpu().numpy()
    return t, res


def predict_combo(task, idx, runs=("final",), permod=True, device="cuda", Dx=None, x=None):
    """Ensemble prediction in model space: average over `runs` (e.g. seeds); with permod=True each
    target modality m uses that run's best_mod_<m>.pt checkpoint (selected on validation) if present."""
    t = _resolve_task(task); acc = {}
    for run in runs:
        for m in t["targets"]:
            ck = f"best_mod_{m}.pt" if permod and (ROOT / "artifacts/checkpoints" / run / f"best_mod_{m}.pt").exists() else "best.pt"
            model, D = load(run, ck, device)
            _, p = predict_model_space(model, Dx or D, t["name"], idx, x)
            acc.setdefault(m, []).append(p[m])
    return t, {m: np.mean(v, 0) for m, v in acc.items()}


def predict_native(task, patient_ids, run="final", ckpt="best.pt", device="cuda", runs=None, permod=True):
    """If `runs` is given (list of run names), predictions are the ensemble average of those runs,
    using per-target-modality checkpoints when permod=True (see artifacts/final_spec.json)."""
    if runs is None:
        spec = ROOT / "artifacts/final_spec.json"
        if run == "final" and spec.exists():
            js = json.loads(spec.read_text()); runs, permod = js["runs"], js["permod"]
    if runs is not None:
        _, D = load(runs[0], "best.pt", device)
        pos = {p: i for i, p in enumerate(D.patients)}
        idx = torch.tensor([pos[p] for p in patient_ids], device=device)
        scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
        thrf = ROOT / "artifacts" / "gen_thresholds.json"
        _, res = predict_combo(task, idx, runs, permod, device)
        return inverse_transform(res, D, list(patient_ids), scal, json.loads(thrf.read_text()) if thrf.exists() else None)
    return _predict_native_single(task, patient_ids, run, ckpt, device)


def _predict_native_single(task, patient_ids, run="final", ckpt="best.pt", device="cuda"):
    """task: name ('GEN+CNV+METH->EXPR'), task id, or (inputs, targets) tuple.
    patient_ids: TCGA patient barcodes (12 chars) present in the processed cohort."""
    model, D = load(run, ckpt, device)
    pos = {p: i for i, p in enumerate(D.patients)}
    idx = torch.tensor([pos[p] for p in patient_ids], device=device)
    scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
    thrf = ROOT / "artifacts" / "gen_thresholds.json"
    thr = json.loads(thrf.read_text()) if thrf.exists() else None
    _, res = predict_model_space(model, D, task, idx)
    return inverse_transform(res, D, list(patient_ids), scal, thr)
