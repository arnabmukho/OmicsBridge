"""Step 9: (a) export native-format prediction matrices; (b) CPTAC-HNSC external validation.

(a) For the TCGA TEST set and CPTAC-HNSC, the four "3->1" Tier-1 tasks (all other modalities as
    input) are written in native formats to results/predictions/<cohort>/:
      EXPR_tpm.parquet, EXPR_log2tpm.parquet, METH_promoter_beta.parquet, METH_body_beta.parquet,
      CNV_state.parquet, CNV_prob.parquet, GEN_prob.parquet, GEN_binary.parquet
    (patients x genes, same orientation/naming as the observed matrices).
(b) CPTAC: all 50 tasks zero-shot; then light fine-tuning (whole model, lr 1e-4, 30 epochs,
    same multi-task sampler, no early stopping on the evaluation half) on a random half of CPTAC,
    evaluated on the other half and compared with zero-shot on that same half.
Outputs: results/cptac_zeroshot.csv, results/cptac_finetune.csv
"""
import copy, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.model import MODS  # noqa: E402
from omicsbridge.predict import load, predict_model_space, inverse_transform  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline  # noqa: E402
from importlib import import_module  # noqa: E402
T = import_module("06_train")

run = next((a for a in sys.argv[1:] if not a.startswith("--")), "final")
from omicsbridge import ensemble as ENS  # noqa: E402
USE_ENS = (ROOT / "artifacts/final_spec.json").exists() and run == "final"
if USE_ENS:
    _, D = load(ENS.final_spec()["runs"][0]); model = None
else:
    model, D = load(run)
cfg = json.loads((ROOT / "logs" / (ENS.final_spec()["runs"][0] if USE_ENS else run) / "config.json").read_text())
scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
thr = json.loads((ROOT / "artifacts/gen_thresholds.json").read_text())
dev = "cuda"


class CptacData:
    """Same interface as OmicsData, built from data/processed_cptac/model_space.npz."""
    proc_dir = "data/processed_cptac"
    def __init__(self):
        z = np.load(ROOT / "data/processed_cptac/model_space.npz")
        self.cfg, self.n_prom = D.cfg, D.n_prom
        self.patients = list(z["patients"])
        cnv = z["CNV"]
        self.x = {"GEN": torch.tensor(z["GEN"], device=dev), "CNV": torch.tensor(cnv / 2.0, device=dev),
                  "METH": torch.tensor(np.concatenate([z["METH_promoter"], z["METH_body"]], 1), device=dev),
                  "EXPR": torch.tensor(z["EXPR"], device=dev)}
        self.cnv_class = torch.tensor(cnv + 2, device=dev, dtype=torch.long)
        self.dims = D.dims; self.gen_pos_weight = D.gen_pos_weight; self.cnv_class_w = D.cnv_class_w
        n = len(self.patients); perm = np.random.default_rng(0).permutation(n)
        self.idx = {"all": torch.arange(n, device=dev), "ft": torch.tensor(np.sort(perm[: n // 2]), device=dev),
                    "eval": torch.tensor(np.sort(perm[n // 2:]), device=dev)}
        self.idx["train"] = self.idx["ft"]

    def batch(self, idx):
        return {m: self.x[m][idx] for m in MODS} | {f"cis_{t}": v[idx] for t, v in (getattr(self, "cis", None) or {}).items()}


C = CptacData()
THREE_TO_ONE = [t for t in TASKS if t["tier"] == 1 and len(t["targets"]) == 1]


def export(Dx, idx, cohort, mdl):
    out = ROOT / "results/predictions" / cohort; out.mkdir(parents=True, exist_ok=True)
    pats = [Dx.patients[i] for i in idx.tolist()]
    pre = ENS.predict_all(THREE_TO_ONE, {"c": (Dx, idx)}) if mdl is None else None
    for t in THREE_TO_ONE:
        p = pre[(t["name"], "c")] if mdl is None else predict_model_space(mdl, Dx, t["name"], idx)[1]
        for k, df in inverse_transform(p, Dx, pats, scal, thr).items():
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [f"{g}|{s}" for g, s in df.columns]
            df.index.name = "patient"; df.to_parquet(out / f"{k}.parquet")
    print("exported", cohort, len(pats))


def evaluate_all(mdl, Dx, idx, label):
    rows = []
    pre = ENS.predict_all(TASKS, {"c": (Dx, idx)}) if mdl is None else None
    for t in TASKS:
        p = pre[(t["name"], "c")] if mdl is None else predict_model_space(mdl, Dx, t["name"], idx)[1]
        rows.append({"task": t["name"], "tier": t["tier"], "setting": label, **headline(evaluate_preds(p, Dx, idx, scal, thr))})
    return pd.DataFrame(rows)


if "--no-export" not in sys.argv:
    export(D, D.idx["test"], "tcga_test", model)
    export(C, C.idx["all"], "cptac_hnsc", model)

zs = evaluate_all(model, C, C.idx["all"], "zero-shot (all 108)")


class Renorm(CptacData):
    """Zero-shot + cohort re-standardisation of continuous INPUT blocks (EXPR, METH) with CPTAC's
    own per-gene mean/sd (label-free; target statistics are never used: evaluation compares
    against the original TCGA-scaled observed values)."""
    def __init__(self):
        super().__init__()
        self.x_obs = {m: v.clone() for m, v in self.x.items()}
        for m in ("EXPR", "METH"):
            v = self.x[m]; self.x[m] = (v - v.mean(0)) / v.std(0).clamp(min=1e-3)

    def batch(self, idx, observed=False):
        src = self.x_obs if observed else self.x
        return {m: src[m][idx] for m in MODS} | {f"cis_{t}": v[idx] for t, v in (getattr(self, "cis", None) or {}).items()}


import omicsbridge.evaluate as EV  # noqa: E402
Cr = Renorm()
_orig = EV.observed_model_space
EV.observed_model_space = lambda Dx, idx: _orig(Dx, idx) if not isinstance(Dx, Renorm) else {
    "GEN": Dx.x_obs["GEN"][idx].cpu().numpy(), "CNV": Dx.cnv_class[idx].cpu().numpy(),
    "METH": Dx.x_obs["METH"][idx].cpu().numpy(), "EXPR": Dx.x_obs["EXPR"][idx].cpu().numpy()}
zr = evaluate_all(model, Cr, Cr.idx["all"], "zero-shot + input re-standardisation (all 108)")
zs = pd.concat([zs, zr]); zs.to_csv(ROOT / "results/cptac_zeroshot.csv", index=False)
cols0 = [c for c in zs.columns if c not in ("task", "tier", "setting")]
print(zs[zs.tier == 1].groupby("setting")[cols0].median().round(3).T.to_string())

# light fine-tuning on half, evaluate on the other half
base = ENS._load(ENS.final_spec()["runs"][0], "best.pt", None) if USE_ENS else model  # single member for fine-tuning
ft = copy.deepcopy(base); ft.train()
opt = torch.optim.AdamW(ft.parameters(), lr=1e-4, weight_decay=cfg["wd"])
R = T.task_roles(dev); rng = np.random.default_rng(0)
t1 = [t["id"] for t in TASKS if t["tier"] == 1]; t2 = [t["id"] for t in TASKS if t["tier"] == 2]
for ep in range(30):
    active = np.array(t1 + list(rng.choice(t2, 16, replace=False)))
    order = torch.cat([C.idx["ft"][torch.randperm(len(C.idx["ft"]), device=dev)] for _ in range(8)])
    for b in order.split(32):
        roles = R[torch.tensor(rng.choice(active, len(b)), device=dev)]
        tot, _, _ = T.compute_loss(ft, C, b, roles, cfg, {})
        opt.zero_grad(); tot.mean().backward(); torch.nn.utils.clip_grad_norm_(ft.parameters(), 1.0); opt.step()
ft.eval()
res = pd.concat([evaluate_all(base, C, C.idx["eval"], "zero-shot, single member (eval half)"),
                 evaluate_all(ft, C, C.idx["eval"], "fine-tuned, single member (eval half)")])
res.to_csv(ROOT / "results/cptac_finetune.csv", index=False)
cols = [c for c in res.columns if c not in ("task", "tier", "setting")]
print(res[res.tier == 1].groupby("setting")[cols].median().round(3).T.to_string())
