"""Final OmicsBridge = ensemble of runs (artifacts/final_spec.json), per-target-modality checkpoints.

Each run directory holds best_mod_<M>.pt (checkpoint with the best validation per-gene metric for
target modality M). Prediction of target M = average over runs of that run's best_mod_<M> model:
z-scores averaged for EXPR/METH, probabilities averaged for CNV (5-class) and GEN.
Checkpoints are loaded one at a time (memory-safe); `predict_all` loads each checkpoint once and
predicts every requested (task, cohort) pair that targets that modality.
"""
import json
from pathlib import Path
import numpy as np, torch

from .build import build_model
from .tasks import TASKS
from .model import MODS

ROOT = Path(__file__).resolve().parents[1]


def final_spec():
    return json.loads((ROOT / "artifacts/final_spec.json").read_text())


def _load(run, ckpt, dims, device="cuda"):
    c = json.loads((ROOT / "logs" / run / "config.json").read_text())
    m = build_model(c, c["dims"]).to(device)
    m.load_state_dict(torch.load(ROOT / "artifacts/checkpoints" / run / ckpt, map_location=device, weights_only=False)["state"])
    return m.eval()


def _resolve(task):
    return task if isinstance(task, dict) else next(t for t in TASKS if t["name"] == task)


@torch.no_grad()
def predict_all(tasks, cohorts, runs=None, device="cuda", blend=True):
    """tasks: list of task names/dicts; cohorts: {name: (Dx, idx)}.
    Returns {(task_name, cohort): {M: model-space prediction (numpy)}}."""
    from .predict import predict_model_space
    runs = runs or final_spec()["runs"]
    if blend is True and runs != final_spec().get("runs"):
        blend = False
    tasks = [_resolve(t) for t in tasks]
    acc = {}
    for run in runs:
        for m in MODS:
            need = [t for t in tasks if m in t["targets"]]
            if not need:
                continue
            ck = f"best_mod_{m}.pt" if (ROOT / "artifacts/checkpoints" / run / f"best_mod_{m}.pt").exists() else "best.pt"
            model = _load(run, ck, None, device)
            for t in need:
                for cname, (Dx, idx) in cohorts.items():
                    _, p = predict_model_space(model, Dx, t["name"], idx)
                    acc.setdefault((t["name"], cname), {}).setdefault(m, []).append(p[m])
            del model; torch.cuda.empty_cache()
    res = {k: {m: np.mean(v, 0) for m, v in d.items()} for k, d in acc.items()}
    spec = final_spec() if (ROOT / "artifacts/final_spec.json").exists() else {}
    wts = spec.get("ridge_blend") if blend and runs == spec.get("runs") else (blend if isinstance(blend, dict) else None)
    if wts:
        res = blend_ridge(res, tasks, cohorts, wts, refit="REFIT" in spec.get("description", "") and runs == spec.get("runs"), device=device, run0=runs[0])
    return res


def _train_data(run0, device="cuda"):
    from .predict import load
    return load(run0, "best.pt", device)[1]


def blend_ridge(res, tasks, cohorts, wts, refit=False, device="cuda", run0=None):
    """OmicsBridge-final = w * RidgeCis + (1 - w) * network ensemble, per target modality and tier
    (weights chosen on validation, artifacts/final_spec.json["ridge_blend"] = {"<tier>:<M>": w}).
    RidgeCis is fitted on the same patients as the networks (train, or train+val for the refit)."""
    from . import ridge_cis
    D = _train_data(run0 or final_spec()["runs"][0], device)
    tr = torch.cat([D.idx["train"], D.idx["val"]]) if refit else D.idx["train"]
    for t in tasks:
        rc = ridge_cis.fit_predict(D, t, tr, cohorts)
        for c in cohorts:
            for m, p in res[(t["name"], c)].items():
                w = wts.get(f"{t['tier']}:{m}", 0.0)
                res[(t["name"], c)][m] = w * rc[c][m] + (1 - w) * p
    return res


def embedding_model(device="cuda"):
    """Embeddings come from the first run's best.pt (a single model keeps one coherent latent space)."""
    return _load(final_spec()["runs"][0], "best.pt", None, device)
