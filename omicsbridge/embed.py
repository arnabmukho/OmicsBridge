"""Embedding-extraction interface for downstream (clinical) fine-tuning.

    from omicsbridge.embed import extract_embeddings
    E = extract_embeddings(patient_ids, inputs=("GEN", "CNV", "METH", "EXPR"), run="final")
    # -> DataFrame (patients x d), d = model width (default 128)

The embedding is the mean of the transformer output tokens of the INPUT modalities, with all
other modalities marked as targets (so the same encoder state that drives cross-modal
prediction). Any non-empty subset of modalities can be used as input, so patients with
missing modalities can still be embedded.
"""
import numpy as np, pandas as pd, torch

from .model import MODS, ROLE_INPUT, ROLE_TARGET
from .predict import load


@torch.no_grad()
def extract_embeddings(patient_ids, inputs=MODS, run="final", ckpt="best.pt", device="cuda", x=None):
    model, D = load(run, ckpt, device)
    if x is None:
        pos = {p: i for i, p in enumerate(D.patients)}
        idx = torch.tensor([pos[p] for p in patient_ids], device=device)
        x = D.batch(idx)
    n = len(patient_ids)
    roles = torch.tensor([[ROLE_INPUT if m in inputs else ROLE_TARGET for m in MODS]] * n, device=device)
    x = {m: (x[m] if m in inputs else torch.zeros_like(x[m])) for m in MODS}
    e = model.embed(x, roles).cpu().numpy()
    return pd.DataFrame(e, index=pd.Index(patient_ids, name="patient"), columns=[f"emb_{i}" for i in range(e.shape[1])])
