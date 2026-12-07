"""RidgeCis: closed-form ridge + per-gene cis correction (no SGD), for any of the 50 tasks.

For each target modality m of a task:
  1. dual ridge from the concatenated INPUT modalities (alpha = validation-selected per task, from
     results/baselines_test.json), 5-fold cross-fitted on the training patients;
  2. out-of-fold residuals are regressed, gene by gene, on that gene's cis channels from the task's
     input modalities only (omicsbridge.cis; ridge penalty lam);
  3. prediction = full-training ridge + cis correction.
CNV is fitted on one-hot classes (5 per gene) and returned as normalised probabilities; GEN on 0/1 and
returned as clipped probabilities - the same model-space format as OmicsBridge, so the two can be blended.
"""
import json
from pathlib import Path
import torch

from .cis import attach_cis, chan_sources, SRC_IDX
from .tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
MODS = ("GEN", "CNV", "METH", "EXPR")


def _alpha(task):
    f = ROOT / "results/baselines_test.json"
    return json.loads(f.read_text())[task]["ridge"]["alpha"] if f.exists() else 1e3


def _Y(D, m, idx):
    if m == "CNV":
        return torch.nn.functional.one_hot(D.cnv_class[idx], 5).double().reshape(len(idx), -1)
    return D.x[m][idx].double()


def _ridge(Xa, Ya, Xq, alpha):
    mu, ym = Xa.mean(0), Ya.mean(0); Xc = Xa - mu
    M = torch.linalg.solve(Xc @ Xc.T + alpha * torch.eye(len(Xa), device=Xa.device, dtype=Xa.dtype), Ya - ym)
    return (Xq - mu) @ Xc.T @ M + ym


def _gate(C, m, inputs):
    use = torch.tensor([s in [SRC_IDX[i] for i in inputs] for s in chan_sources(m)], device=C.device, dtype=C.dtype)
    return C * use


@torch.no_grad()
def fit_predict(D, task, train_idx, queries, lam=10.0, use_cis=True):
    """queries: {name: (Dx, idx)} (Dx may be another cohort with the same model space).
    Returns {name: {m: model-space prediction (numpy)}}."""
    t = task if isinstance(task, dict) else next(x for x in TASKS if x["name"] == task)
    alpha = _alpha(t["name"]); attach_cis(D)
    X = torch.cat([D.x[s][train_idx] for s in t["inputs"]], 1).double(); n = len(train_idx)
    folds = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(X.device) % 5
    out = {q: {} for q in queries}
    for m in t["targets"]:
        Y = _Y(D, m, train_idx)
        q_ridge = {}
        for q, (Dx, idx) in queries.items():
            attach_cis(Dx)
            Xq = torch.cat([Dx.x[s][idx] for s in t["inputs"]], 1).double()
            q_ridge[q] = _ridge(X, Y, Xq, alpha)
        c = 5 if m == "CNV" else 1
        if use_cis:
            P = torch.zeros_like(Y)
            for f in range(5):
                a, b = folds != f, folds == f
                P[b] = _ridge(X[a], Y[a], X[b], alpha)
            G = Y.shape[1] // c
            R = (Y - P).view(n, G, c)
            C = _gate(D.cis[m][train_idx].double(), m, t["inputs"])
            cm, rm = C.mean(0), R.mean(0)
            Cc, Rc = C - cm, R - rm
            XtX = torch.einsum("ngk,ngj->gkj", Cc, Cc) + lam * torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
            W = torch.linalg.solve(XtX, torch.einsum("ngk,ngc->gkc", Cc, Rc))
        for q, (Dx, idx) in queries.items():
            y = q_ridge[q]
            if use_cis:
                Cq = _gate(Dx.cis[m][idx].double(), m, t["inputs"])
                y = y + (torch.einsum("ngk,gkc->ngc", Cq - cm, W) + rm).reshape(len(idx), -1)
            y = y.float()
            if m == "CNV":
                p = y.view(len(idx), -1, 5).clamp(min=1e-4); out[q][m] = (p / p.sum(-1, keepdim=True)).cpu().numpy()
            elif m == "GEN":
                out[q][m] = y.clamp(1e-4, 1 - 1e-4).cpu().numpy()
            else:
                out[q][m] = y.cpu().numpy()
    return out
