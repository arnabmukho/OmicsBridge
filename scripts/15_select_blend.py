"""Choose the RidgeCis / network-ensemble blend weight per (tier, target modality) on VALIDATION, using
the 340-patient ensemble (artifacts/final_spec_340.json) and RidgeCis fitted on the same 340 patients.
Criterion = select_run's metric (median per-gene Spearman in model space, CNV via expected state),
averaged over the tier's tasks. Writes the weights into final_spec_340.json (inherited by the 400 refit).
Test set untouched."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS
from omicsbridge import ensemble as ENS, ridge_cis, metrics as M
from omicsbridge.predict import load
from omicsbridge.evaluate import observed_model_space

sp = ROOT / "artifacts/final_spec_340.json"; spec = json.loads(sp.read_text())
_, D = load(spec["runs"][0]); va = D.idx["val"]; obs = observed_model_space(D, va)
net = ENS.predict_all(TASKS, {"val": (D, va)}, runs=spec["runs"], blend=False)
rc = {t["name"]: ridge_cis.fit_predict(D, t, D.idx["train"], {"val": (D, va)})["val"] for t in TASKS}


def score(p, m):
    v = (p * np.arange(-2, 3)).sum(-1) if m == "CNV" else p
    return np.nanmedian(M.continuous(v, obs[m])["_gene_rho"])


W = np.round(np.arange(0, 1.01, 0.1), 2); wts, table = {}, {}
for tier in (1, 2):
    for m in ("GEN", "CNV", "METH", "EXPR"):
        ts = [t for t in TASKS if t["tier"] == tier and m in t["targets"]]
        sc = [np.mean([score(w * rc[t["name"]][m] + (1 - w) * net[(t["name"], "val")][m], m) for t in ts]) for w in W]
        wts[f"{tier}:{m}"] = float(W[int(np.argmax(sc))]); table[f"{tier}:{m}"] = {"net": sc[0], "ridge_cis": sc[-1], "best": max(sc), "w": wts[f"{tier}:{m}"]}
        print(tier, m, {k: round(v, 4) for k, v in table[f"{tier}:{m}"].items()}, flush=True)
spec["ridge_blend"] = wts
spec["description"] += " Final prediction = per-(tier, modality) blend of RidgeCis (omicsbridge/ridge_cis.py) and the network ensemble; weights chosen on validation (results/blend_val.json)."
sp.write_text(json.dumps(spec, indent=1)); (ROOT / "results/blend_val.json").write_text(json.dumps(table, indent=1))
