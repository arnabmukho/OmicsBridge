"""Model selection on VALIDATION: mean per-gene Spearman (model space) over target modalities of
the 14 Tier-1 tasks; loss-definition independent. Usage: python -I scripts/select_run.py run1 run2 ..."""
import sys, json, os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS
from omicsbridge.predict import load, predict_model_space, predict_combo
from omicsbridge.evaluate import observed_model_space
from omicsbridge import metrics as M
rows = []
for spec in sys.argv[1:]:
    # spec: "run" (best.pt) | "run:permod" | "runA+runB+...:permod" (ensemble)
    name, _, mode = spec.partition(":"); runs = name.split("+"); permod = mode == "permod"; run = runs[0]
    model, D = load(run); va = D.idx["val"]; obs = observed_model_space(D, va); s = {m: [] for m in ("GEN", "CNV", "METH", "EXPR")}
    for t in TASKS:
        if t["tier"] != 1: continue
        _, p = predict_combo(t["name"], va, runs, permod)
        for m, v in p.items():
            v = (v * np.arange(-2, 3)).sum(-1) if m == "CNV" else v
            s[m].append(np.nanmedian(M.continuous(v, obs[m])["_gene_rho"]))
    r = {k: float(np.mean(v)) for k, v in s.items()}; r["mean"] = float(np.mean(list(r.values()))); r["run"] = spec
    _, p = predict_combo("GEN+CNV+METH->EXPR", va, runs, permod)
    c = M.continuous(p["EXPR"], obs["EXPR"])
    r["prim_gene_r"] = c["per_gene_pearson_median"]; r["prim_patient_r"] = c["per_patient_pearson_median"]
    r["prim_sd_ratio"] = float(np.median(p["EXPR"].std(0) / obs["EXPR"].std(0)))
    r["params_M"] = json.loads((ROOT / "logs" / run / "summary.json").read_text())["n_params"] / 1e6 * len(runs)
    rows.append(r)
d = pd.DataFrame(rows).set_index("run"); pd.set_option("display.width", 200); print(d.round(4).to_string()); d.to_csv(ROOT / ("results/" + (os.environ.get("SEL_OUT") or "model_selection_val.csv")))
