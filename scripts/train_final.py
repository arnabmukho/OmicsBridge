"""Train the final OmicsBridge model end to end (run after 05_preprocess.py and 07_baselines.py test).

Stages (each skipped when its output already exists, so the script can be re-run after an interruption):
  1. Train 10 networks on the 340 training patients, with per-gene cis heads:
     5 task-conditioned transformers (seeds 0-4) + 5 multi-omics VAEs with product-of-experts fusion (seeds 0-4).
     Each run keeps the validation-best checkpoint per target modality (best_mod_<M>.pt).
  2. artifacts/final_spec_340.json lists the ensemble; 15_select_blend.py chooses the per-(tier, modality)
     RidgeCis blend weights on validation.
  3. 08_evaluate.py on the 340-patient ensemble calibrates the per-gene mutation thresholds on validation
     (artifacts/gen_thresholds_340val.json), before any network has seen the validation patients.
  4. Every network is refit on all 400 development patients (train + val) at its validation-selected
     per-modality epochs; artifacts/final_spec.json then points at the refit runs (the released model).
The test patients are never used here. Afterwards: 08_evaluate.py --run final, 10_external_and_export.py final.

Optional --stage ablation trains the same 10 networks without cis heads (needed only by 21_variant_selection.py).

usage: python -I scripts/train_final.py [--stage 1|2|3|4|ablation]   (default: stages 1-4 in order)
"""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART, LOGS = ROOT / "artifacts", ROOT / "logs"
PY = [sys.executable, "-I", "-W", "ignore"]

COMMON = ["--label_smooth", "0.1", "--pw_cap", "5", "--corr", "0.5", "--var", "0", "--p_in", "0", "--patience", "30",
          "--ridge_init", "1000", "--lr", "1e-4", "--skip_rank", "128", "--cis", "1"]
FAMILIES = {  # run-name prefix -> architecture arguments (all other settings are 06_train.py defaults)
    "r1": ["--arch", "transformer", "--d", "64", "--head_hidden", "256", "--layers", "2", "--p_head", "0.3"],
    "r3": ["--arch", "mae"],
}
BASE = {"r1_tf_ridge_lr1e4": ("r1", 0), "r1_s1": ("r1", 1), "r1_s2": ("r1", 2), "r1_s3": ("r1", 3), "r1_s4": ("r1", 4),
        "r3_mae_ridge_lr1e4": ("r3", 0), "r3_s1": ("r3", 1), "r3_s2": ("r3", 2), "r3_s3": ("r3", 3), "r3_s4": ("r3", 4)}
RUNS340 = [f"{b}_cis" for b in BASE]
DESC = ("Final OmicsBridge = ensemble of 5 transformer seeds + 5 multi-omics VAE (PoE) seeds, each with per-gene cis heads; "
        "each target modality uses that run's best_mod_<M>.pt; outputs averaged (z-scores / probabilities). "
        "Final prediction = per-(tier, modality) blend of RidgeCis (omicsbridge/ridge_cis.py) and the network ensemble; "
        "weights chosen on validation (results/blend_val.json).")


def run(cmd, log):
    print(" ".join(cmd[3:]), flush=True)
    with open(LOGS / log, "w") as f:
        subprocess.run(PY + cmd, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)


def link(run_name):
    """logs/final and artifacts/checkpoints/final -> run_name (08/09 read the representative member from there)."""
    dst = LOGS / "final"; shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    for f in ("config.json", "epochs.csv", "task_losses.csv", "summary.json"):
        if (LOGS / run_name / f).exists():
            shutil.copy2(LOGS / run_name / f, dst / f)
    (dst / "SOURCE.txt").write_text(run_name + "\n")
    ck = ART / "checkpoints/final"; shutil.rmtree(ck, ignore_errors=True); ck.mkdir(parents=True)
    for f in (ART / "checkpoints" / run_name).glob("*.pt"):
        (ck / f.name).symlink_to(f.resolve())


def stage1():
    for base, (fam, seed) in BASE.items():
        name = f"{base}_cis"
        if (LOGS / name / "summary.json").exists():
            continue
        run(["scripts/06_train.py", "--run", name, "--seed", str(seed)] + FAMILIES[fam] + COMMON, f"{name}.out")


def ablation():
    for base, (fam, seed) in BASE.items():
        if (LOGS / base / "summary.json").exists():
            continue
        args = COMMON[:-2]  # COMMON ends with "--cis 1"
        run(["scripts/06_train.py", "--run", base, "--seed", str(seed)] + FAMILIES[fam] + args, f"{base}.out")


def stage2():
    spec = {"description": DESC, "selection": "Chosen on validation (scripts/21_variant_selection.py). Test set not used.",
            "runs": RUNS340, "permod": True}
    (ART / "final_spec_340.json").write_text(json.dumps(spec, indent=1))
    run(["scripts/15_select_blend.py"], "select_blend.out")


def stage3():
    shutil.copy2(ART / "final_spec_340.json", ART / "final_spec.json")
    link(RUNS340[0])
    run(["scripts/08_evaluate.py", "--run", "final"], "eval_340.out")
    shutil.copy2(ART / "gen_thresholds.json", ART / "gen_thresholds_340val.json")


def stage4():
    spec = json.loads((ART / "final_spec_340.json").read_text())
    skip = {"run", "n_params", "dims", "save_epochs", "train_split", "max_epochs"}
    runs = []
    for r in spec["runs"]:
        name = f"{r}_refit400"; runs.append(name)
        if (LOGS / name / "summary.json").exists():
            continue
        cfg = json.loads((LOGS / r / "config.json").read_text())
        epochs = json.loads((LOGS / r / "summary.json").read_text())["best_mod_epoch"]
        args = sum(([f"--{k}", str(v)] for k, v in cfg.items() if k not in skip and v is not None), [])
        run(["scripts/06_train.py", "--run", name, "--train_split", "trainval", "--save_epochs", json.dumps(epochs)] + args,
            f"{name}.out")
    final = dict(spec, runs=runs, description=spec["description"] + " REFIT on 400 (train+val) at validation-selected per-modality epochs.")
    (ART / "final_spec_400.json").write_text(json.dumps(final, indent=1))
    shutil.copy2(ART / "final_spec_400.json", ART / "final_spec.json")
    link(runs[0])
    print("final model:", runs)


if __name__ == "__main__":
    LOGS.mkdir(exist_ok=True)
    stages = {"1": stage1, "2": stage2, "3": stage3, "4": stage4}
    pick = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else None
    if pick == "ablation":
        ablation()
    for k, f in stages.items():
        if pick in (None, k):
            f()
