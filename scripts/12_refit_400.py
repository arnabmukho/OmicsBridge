"""Refit every ensemble member on all 400 development patients (train + val) with its exact
validation-selected config and per-modality epochs (summary.json best_mod_epoch). No new decisions;
the test set is still untouched. Writes artifacts/final_spec.json -> refit runs (previous spec kept
as artifacts/final_spec_340.json for reference)."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "artifacts/final_spec.json").read_text())
if not (ROOT / "artifacts/final_spec_340.json").exists():
    (ROOT / "artifacts/final_spec_340.json").write_text(json.dumps(spec, indent=1))
spec340 = json.loads((ROOT / "artifacts/final_spec_340.json").read_text())
SKIP = {"run", "n_params", "dims", "save_epochs", "train_split", "max_epochs"}
new = []
for run in spec340["runs"]:
    c = json.loads((ROOT / "logs" / run / "config.json").read_text())
    ep = json.loads((ROOT / "logs" / run / "summary.json").read_text())["best_mod_epoch"]
    args = []
    for k, v in c.items():
        if k in SKIP or v is None: continue
        args += [f"--{k}", str(v)]
    name = f"{run}_refit400"
    cmd = [sys.executable, "-I", "scripts/06_train.py", "--run", name, "--train_split", "trainval", "--save_epochs", json.dumps(ep)] + args
    print(name, ep, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=open(ROOT / "logs" / f"{name}.out", "w"), stderr=subprocess.STDOUT)
    new.append(name)
spec_new = dict(spec340, runs=new, description=spec340["description"] + " REFIT on 400 (train+val) at validation-selected per-modality epochs.",
                selection=spec340["selection"] + " Refit declared final BEFORE any test evaluation of it.")
(ROOT / "artifacts/final_spec_400.json").write_text(json.dumps(spec_new, indent=1))  # swapped in after the 340 reference evaluation
print("done", new)
