"""Bookkeeping for the final-model spec files (no modelling decisions are made here).

  write_specs.py 340         artifacts/final_spec_340.json (+ _nocis) for the 10-member ensemble trained on 340
  write_specs.py link RUN    logs/final and artifacts/checkpoints/final point at RUN (used by 08/09 for the
                             representative member's loss curves and embedding model)
"""
import json, shutil, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
BASE = ["r1_tf_ridge_lr1e4", "r1_s1", "r1_s2", "r1_s3", "r1_s4", "r3_mae_ridge_lr1e4", "r3_s1", "r3_s2", "r3_s3", "r3_s4"]
DESC = ("Final OmicsBridge-cis = ensemble of 5 transformer seeds (r1 config) + 5 multi-autoencoder seeds (r3 config); "
        "each target modality uses that run's best_mod_<M>.pt; outputs averaged (z-scores / probabilities). Embeddings: "
        "runs[0] best.pt. Every member carries per-target cis heads (omicsbridge/cis.py; closed-form init, 10x lr). "
        "Final prediction = per-(tier, modality) blend of RidgeCis and the network ensemble; weights chosen on validation.")


def sel(name):
    f = ROOT / "results" / name
    return pd.read_csv(f, index_col=0) if f.exists() else None


cmd = sys.argv[1]
if cmd == "340":
    s = sel("sel_cis_val.csv")
    note = "" if s is None else f"Validation Tier-1 mean per-gene Spearman: " + ", ".join(f"{k.split(':')[0][:24]}... {v:.4f}" for k, v in s["mean"].items()) + "."
    spec = {"description": DESC, "selection": note + " results/sel_cis_val.csv. Test set not used.",
            "runs": [f"{r}_cis" for r in BASE], "permod": True}
    old = ART / "final_spec_340.json"
    if old.exists() and "ridge_blend" in json.loads(old.read_text()) and "--keep-blend" in sys.argv:
        spec["ridge_blend"] = json.loads(old.read_text())["ridge_blend"]
    old.write_text(json.dumps(spec, indent=1))
    (ART / "final_spec_340_nocis.json").write_text(json.dumps({"description": DESC.split(" Every member")[0], "runs": BASE, "permod": True}, indent=1))
    print("wrote final_spec_340.json", spec["runs"])
elif cmd == "link":
    run = sys.argv[2]
    dst = ROOT / "logs/final"; shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    for f in ("config.json", "epochs.csv", "task_losses.csv", "summary.json"):
        if (ROOT / "logs" / run / f).exists():
            shutil.copy2(ROOT / "logs" / run / f, dst / f)
    (dst / "SOURCE.txt").write_text(run + "\n")
    ck = ART / "checkpoints/final"; shutil.rmtree(ck, ignore_errors=True); ck.mkdir(parents=True)
    for f in (ART / "checkpoints" / run).glob("*.pt"):
        (ck / f.name).symlink_to(f.resolve())
    print("logs/final and checkpoints/final ->", run)
