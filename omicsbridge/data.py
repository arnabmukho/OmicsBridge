"""Model-space data container. METH = [promoter | body] concatenated along genes."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODS = ("GEN", "CNV", "METH", "EXPR")


class OmicsData:
    def __init__(self, device="cuda", root=ROOT, pw_cap=30.0):
        z = np.load(root / "data/processed/model_space.npz")
        self.cfg = json.loads((root / "artifacts/transform_config.json").read_text())
        self.splits = json.loads((root / "data/splits.json").read_text())
        self.patients = self.cfg["patients"]
        pos = {p: i for i, p in enumerate(self.patients)}
        self.idx = {k: torch.tensor([pos[p] for p in self.splits[k]], device=device) for k in ("train", "val", "test")}
        meth = np.concatenate([z["METH_promoter"], z["METH_body"]], 1)
        self.n_prom = z["METH_promoter"].shape[1]
        cnv = z["CNV"]
        self.x = {"GEN": torch.tensor(z["GEN"], device=device),
                  "CNV": torch.tensor(cnv / 2.0, device=device),
                  "METH": torch.tensor(meth, device=device),
                  "EXPR": torch.tensor(z["EXPR"], device=device)}
        self.cnv_class = torch.tensor(cnv + 2, device=device, dtype=torch.long)
        self.dims = {m: self.x[m].shape[1] for m in MODS}
        tr = self.idx["train"]
        p = self.x["GEN"][tr].mean(0).clamp(1e-3, 1 - 1e-3)
        self.gen_pos_weight = ((1 - p) / p).clamp(max=pw_cap)
        # CNV class weights (inverse sqrt frequency on train) to avoid collapse to state 0
        f = torch.bincount(self.cnv_class[tr].flatten(), minlength=5).float()
        self.cnv_class_w = (f.sum() / (5 * f)).sqrt()

    def batch(self, idx):
        return {m: self.x[m][idx] for m in MODS} | {f"cis_{t}": v[idx] for t, v in (getattr(self, "cis", None) or {}).items()}
