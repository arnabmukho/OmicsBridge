"""Reference: ridge on VALIDATION with the same Tier-1 per-gene Spearman metric as select_run.py.
alpha picked per task on the same val data -> slightly optimistic for ridge."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
B = import_module("07_baselines")
from omicsbridge.tasks import TASKS
from omicsbridge.evaluate import observed_model_space
from omicsbridge import metrics as M
D = B.D; va = D.idx["val"]; obs = observed_model_space(D, va)
s = {m: [] for m in ("GEN", "CNV", "METH", "EXPR")}
for t in TASKS:
    if t["tier"] != 1: continue
    best = None
    for a in [1e2, 1e3, 1e4, 1e5]:
        p = B.ridge(t, a, va); sc = {}
        for m, v in p.items():
            v = (v * np.arange(-2, 3)).sum(-1) if m == "CNV" else v
            sc[m] = np.nanmedian(M.continuous(v, obs[m])["_gene_rho"])
        if best is None or np.mean(list(sc.values())) > np.mean(list(best.values())): best = sc
    for m, v in best.items(): s[m].append(v)
r = {k: float(np.mean(v)) for k, v in s.items()}; r["mean"] = float(np.mean(list(r.values())))
print(pd.Series(r).round(4).to_string()); pd.Series(r).to_csv(ROOT / "results/ridge_val_reference.csv")
