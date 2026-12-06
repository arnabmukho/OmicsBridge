"""Train the cis-augmented OmicsBridge: every ensemble member's exact config (artifacts/final_spec_340.json)
+ --cis 1, same seed, same 340/60 split, same validation-based per-modality checkpointing.
usage: 14_train_cis.py [run ...]   (default: all runs in the 340 spec)."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
runs = sys.argv[1:] or json.loads((ROOT / "artifacts/final_spec_340.json").read_text())["runs"]
SKIP = {"run", "n_params", "dims", "save_epochs", "train_split", "max_epochs", "cis"}
for run in runs:
    c = json.loads((ROOT / "logs" / run / "config.json").read_text())
    args = sum(([f"--{k}", str(v)] for k, v in c.items() if k not in SKIP and v is not None), [])
    name = f"{run}_cis"
    if (ROOT / "logs" / name / "summary.json").exists():
        continue
    print(name, flush=True)
    subprocess.run([sys.executable, "-I", "scripts/06_train.py", "--run", name, "--cis", "1"] + args, cwd=ROOT, check=True,
                   stdout=open(ROOT / "logs" / f"{name}.out", "w"), stderr=subprocess.STDOUT)
