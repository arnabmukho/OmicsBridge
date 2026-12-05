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
def predict_all(tasks, cohorts, runs=None, device="cuda"):
    """tasks: list of task names/dicts; cohorts: {name: (Dx, idx)}.
    Returns {(task_name, cohort): {M: model-space prediction (numpy)}}."""
    from .predict import predict_model_space
    runs = runs or final_spec()["runs"]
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
    return {k: {m: np.mean(v, 0) for m, v in d.items()} for k, d in acc.items()}


def embedding_model(device="cuda"):
    """Embeddings come from the first run's best.pt (a single model keeps one coherent latent space)."""
    return _load(final_spec()["runs"][0], "best.pt", None, device)
