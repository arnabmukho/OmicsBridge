"""Step 29: does per-gene recalibration repair per-patient correlation at no per-gene cost?

Motivation
----------
On the benchmark OmicsBridge has the best per-gene correlation but ranks behind ridge and PLS on
per-patient correlation. omicsbridge/calibrate.py argues that this is an artefact: a per-gene affine
map leaves per-gene Pearson r exactly unchanged (Pearson is invariant to positive affine transforms),
but it can repair the across-gene profile that per-patient r measures. This script tests that claim
on real TCGA data instead of simulation.

Protocol (no test data is used to fit anything)
-----------------------------------------------
The 340-patient ensemble (artifacts/final_spec_340.json) has never seen the 60 validation patients.
  1. predict VALIDATION  -> fit per-gene (a_g, b_g) with calibrate.fit
  2. predict TEST        -> apply those coefficients unchanged, score before and after
Only continuous blocks are calibrated (EXPR, METH promoter/body). GEN probabilities and CNV class
probabilities are left alone: an affine map on a probability is not a probability.

Using the 340 ensemble for both halves avoids assuming that offsets transfer from the 340-patient
models to the 400-patient refits. --spec final tests that transfer separately: it fits on the
validation predictions of the 340 ensemble and applies them to the refit-400 model, which is the
form that would actually ship.

Outputs: results/calibration_report.{csv,md}
Usage:   python -I scripts/29_calibration_report.py [--spec 340|final] [--modes offset,affine,varmatch]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge import calibrate, ensemble as ENS  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline, observed_model_space  # noqa: E402
from omicsbridge.predict import load  # noqa: E402
from omicsbridge.tasks import TASKS  # noqa: E402

CONT = ("EXPR", "METH")  # blocks whose predictions are z-scores and so may be affinely remapped


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def main():
    which = arg("--spec", "340")
    modes = arg("--modes", "offset,affine,varmatch").split(",")
    spec_path = ROOT / ("artifacts/final_spec_340.json" if which == "340" else "artifacts/final_spec.json")
    if not spec_path.exists():
        raise SystemExit(f"{spec_path} not found - run scripts/train_final.py first")
    runs = json.loads(spec_path.read_text())["runs"]

    # The coefficients are always fitted with the 340-patient ensemble, whose validation patients are
    # genuinely held out. Predictions to correct come from `runs` (340 or the refit-400 model).
    fit_runs = json.loads((ROOT / "artifacts/final_spec_340.json").read_text())["runs"]

    scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
    _, D = load(runs[0])
    va, te = D.idx["val"], D.idx["test"]

    print(f"[spec] {spec_path.name}: {len(runs)} runs; fitting coefficients on {len(va)} validation patients", flush=True)
    pv = ENS.predict_all(TASKS, {"val": (D, va)}, runs=fit_runs, blend=False)
    pt = ENS.predict_all(TASKS, {"test": (D, te)}, runs=runs, blend=(which == "final"))
    pv = {tn: d for (tn, _), d in pv.items()}
    pt = {tn: d for (tn, _), d in pt.items()}

    obs_va = observed_model_space(D, va)

    rows = []
    for t in TASKS:
        tn = t["name"]
        base = evaluate_preds(pt[tn], D, te, scal)
        h0 = headline(base)
        for mode in modes:
            cal = dict(pt[tn])
            for m in pt[tn]:
                if not m.startswith(CONT):
                    continue
                ab = calibrate.fit(pv[tn][m], obs_va[m], mode=mode)
                cal[m] = calibrate.apply(pt[tn][m], ab)
            h1 = headline(evaluate_preds(cal, D, te, scal))
            for k in h0:
                rows.append({"task": tn, "tier": t.get("tier"), "mode": mode, "metric": k,
                             "before": h0[k], "after": h1.get(k, np.nan),
                             "delta": h1.get(k, np.nan) - h0[k]})
        print(f"[done] {tn}", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "results/calibration_report.csv"
    df.to_csv(out, index=False)

    # Summary: per-gene metrics must not move (sanity check on the invariance claim);
    # per-patient metrics are the ones that should improve.
    lines = ["# Per-gene recalibration on the TEST split", "",
             f"Spec: `{spec_path.name}`; coefficients fitted on {len(va)} held-out validation patients.", "",
             "Per-gene Pearson r is mathematically invariant to a per-gene affine map, so `gene_r`",
             "rows are a correctness check: they must read ~0. The `patient_r` rows are the result.", ""]
    g = df.assign(kind=np.where(df.metric.str.contains("patient_r_centered"), "per-patient (centred)",
                   np.where(df.metric.str.contains("patient_r"), "per-patient",
                   np.where(df.metric.str.contains("gene_r"), "per-gene (invariance check)", "other"))))
    s = g[g.kind != "other"].groupby(["mode", "kind"]).agg(
        median_delta=("delta", "median"), mean_delta=("delta", "mean"),
        worst=("delta", "min"), best=("delta", "max"), n=("delta", "size")).reset_index()
    lines += ["| mode | metric | median delta | mean delta | worst | best | n |",
              "|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        lines.append(f"| {r.mode} | {r.kind} | {r.median_delta:+.4f} | {r.mean_delta:+.4f} | "
                     f"{r.worst:+.4f} | {r.best:+.4f} | {r.n} |")
    (ROOT / "results/calibration_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
