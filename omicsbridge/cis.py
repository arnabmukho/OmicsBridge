"""Cis features: for every target feature (gene g of the target modality), the same gene's values in the
OTHER modalities, taken from the full processed matrices (not only the top-5000 model-space columns).

  target EXPR  g -> CNV_g, promoter M_g, body M_g, mut_g
  target METH  g -> CNV_g, log2TPM_g, mut_g            (promoter and body columns alike)
  target CNV   g -> log2TPM_g, promoter M_g, body M_g, mut_g
  target GEN   g -> log2TPM_g, CNV_g, promoter M_g, body M_g
Only channels whose source modality is a task INPUT are used. Each channel is standardised per gene on
the training patients; a missing gene/patient is 0 (= the training mean) and a per-gene availability
flag is appended so the model can tell "absent" from "average".
Returns a tensor (n_patients_all, D_target, k) aligned to OmicsData.patients.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
_RAW = {}


def _raw(name):
    if name not in _RAW:
        f = {"CNV": "cnv_gistic", "EXPR": "expr_tpm", "PROM": "meth_beta_promoter", "BODY": "meth_beta_body", "GEN": "mut_binary"}[name]
        d = pd.read_parquet(ROOT / f"data/processed/{f}.parquet")
        d = d.loc[:, ~d.columns.duplicated()]
        if name == "EXPR": d = np.log2(d + 1)
        if name in ("PROM", "BODY"):
            b = d.clip(1e-3, 1 - 1e-3); d = np.log2(b / (1 - b))
        _RAW[name] = d.astype(np.float32)
    return _RAW[name]


_CODING = None


def _coding():
    """protein-coding gene symbols (GENCODE v36): the genes a whole-exome MAF actually assays."""
    global _CODING
    if _CODING is None:
        gt = pd.read_csv(ROOT / "data/processed/expr_gene_types.csv")
        _CODING = set(gt.loc[gt.gene_type == "protein_coding", "gene_name"])
    return _CODING


def _channel(raw_name, d, pats, genes, mu=None, sd=None, stat_rows=None):
    """One cis channel -> (z, flag, mu, sd). For mutations (whole-exome MAF): a protein-coding gene absent
    from the MAF matrix is ASSAYED WILD-TYPE (0, flag 1) for every patient with MAF data; non-coding genes
    (lncRNA, miRNA, pseudogenes ...) are NOT ASSAYED (flag 0). A never-mutated gene has z = 0, flag 1."""
    a = d.reindex(index=list(pats), columns=genes).to_numpy().astype(np.float64)
    if raw_name == "GEN":
        has_maf = np.asarray(pd.Index(list(pats)).isin(d.index))
        cod = np.array([g in _coding() for g in genes])
        a[np.ix_(has_maf, cod)] = np.nan_to_num(a[np.ix_(has_maf, cod)], nan=0.0)
    if mu is None:
        s_ = a[stat_rows]; mu, sd = np.nanmean(s_, 0), np.nanstd(s_, 0)
    okg = np.isfinite(mu)
    z = (a - np.nan_to_num(mu)) / np.where(okg & (sd > 1e-6), sd, np.inf)   # zero-variance -> z = 0
    flag = np.isfinite(z) & okg[None]
    return np.where(flag, z, 0.0).clip(-6, 6).astype(np.float32), flag.astype(np.float32), mu, sd


CHANNELS = {"EXPR": [("CNV", "CNV"), ("PROM", "METH"), ("BODY", "METH"), ("GEN", "GEN")],
            "METH": [("CNV", "CNV"), ("EXPR", "EXPR"), ("GEN", "GEN")],
            "CNV": [("EXPR", "EXPR"), ("PROM", "METH"), ("BODY", "METH"), ("GEN", "GEN")],
            "GEN": [("EXPR", "EXPR"), ("CNV", "CNV"), ("PROM", "METH"), ("BODY", "METH")]}


def build_cis(D, target, inputs, train_idx=None, device="cuda"):
    cfg = json.loads((ROOT / "artifacts/transform_config.json").read_text())
    genes = (cfg["columns"]["METH_promoter"] + cfg["columns"]["METH_body"]) if target == "METH" else cfg["columns"][target]
    pats = D.patients
    tr = (train_idx if train_idx is not None else D.idx["train"]).cpu().numpy()
    chans = []
    for raw, src in CHANNELS[target]:
        if src not in inputs:
            continue
        z, f, _, _ = _channel(raw, _raw(raw), pats, genes, stat_rows=tr)
        chans += [z, f]
    return torch.tensor(np.stack(chans, -1), dtype=torch.float32, device=device)


# ---------------------------------------------------------------- OmicsBridge integration
import torch.nn as nn  # noqa: E402

_FILES = {"data/processed": {"CNV": "cnv_gistic", "EXPR": "expr_tpm", "PROM": "meth_beta_promoter", "BODY": "meth_beta_body", "GEN": "mut_binary"},
          "data/processed_cptac": {"CNV": "cnv_state", "EXPR": "expr_tpm", "PROM": "meth_beta_promoter", "BODY": "meth_beta_body", "GEN": "mut_binary"}}
_RAWD = {}
SRC_IDX = {"GEN": 0, "CNV": 1, "METH": 2, "EXPR": 3}   # == model.MODS order


def chan_sources(target):
    """modality index of every cis channel (value + availability flag per source)."""
    return [SRC_IDX[src] for _, src in CHANNELS[target] for _ in (0, 1)]


def _raw_dir(proc, name):
    key = (proc, name)
    if key not in _RAWD:
        d = pd.read_parquet(ROOT / proc / f"{_FILES[proc][name]}.parquet")
        d = d.loc[:, ~d.columns.duplicated()]
        if name == "EXPR": d = np.log2(d + 1)
        if name in ("PROM", "BODY"):
            b = d.clip(1e-3, 1 - 1e-3); d = np.log2(b / (1 - b))
        _RAWD[key] = d.astype(np.float32)
    return _RAWD[key]


def _genes(target):
    c = json.loads((ROOT / "artifacts/transform_config.json").read_text())["columns"]
    return c["METH_promoter"] + c["METH_body"] if target == "METH" else c[target]


def cis_stats():
    """Per-gene mean/sd of every cis channel on the 340 TCGA training patients (fixed, reused for CPTAC)."""
    f = ROOT / "artifacts/cis_stats_v2.npz"   # v2: exome-aware mutation channel
    if f.exists():
        return dict(np.load(f))
    cfg = json.loads((ROOT / "artifacts/transform_config.json").read_text())
    tr = json.loads((ROOT / "data/splits.json").read_text())["train"]
    st = {}
    for t, chans in CHANNELS.items():
        for j, (raw, _) in enumerate(chans):
            _, _, mu, sd = _channel(raw, _raw_dir("data/processed", raw), tr, _genes(t), stat_rows=slice(None))
            st[f"{t}_{j}_mu"], st[f"{t}_{j}_sd"] = mu, sd
    np.savez(f, **st)
    return st


def attach_cis(Dx, device="cuda"):
    """Dx.cis = {target: (n, G, 2*len(CHANNELS[target]))} for every target modality."""
    if getattr(Dx, "cis", None) is not None:
        return Dx
    proc = getattr(Dx, "proc_dir", "data/processed"); st = cis_stats(); Dx.cis = {}
    for t, chans in CHANNELS.items():
        cs = []
        for j, (raw, _) in enumerate(chans):
            z, f, _, _ = _channel(raw, _raw_dir(proc, raw), Dx.patients, _genes(t), st[f"{t}_{j}_mu"], st[f"{t}_{j}_sd"])
            cs += [z, f]
        Dx.cis[t] = torch.tensor(np.stack(cs, -1), dtype=torch.float32, device=device)
    return Dx


class CisHead(nn.Module):
    def __init__(self, n_genes, k, c, emb=16, h=32):
        super().__init__(); self.c = c
        self.W = nn.Parameter(torch.zeros(n_genes, k, c)); self.b = nn.Parameter(torch.zeros(n_genes, c))
        self.emb = nn.Parameter(torch.randn(n_genes, emb) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(k + emb, h), nn.GELU(), nn.Linear(h, c))
        nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)

    def forward(self, C):
        B, G, _ = C.shape
        return torch.einsum("bgk,gkc->bgc", C, self.W) + self.b + self.mlp(torch.cat([C, self.emb[None].expand(B, -1, -1)], -1))


class CisBridge(nn.Module):
    """OmicsBridge (transformer or MAE) + per-target cis heads. A cis channel is used only when its
    source modality is a task INPUT (role 0); otherwise value and flag are zeroed. Heads start at zero,
    so training starts exactly at the base model (incl. its ridge-initialised skip path)."""
    uses_cis = True

    def __init__(self, base, dims):
        super().__init__(); self.base = base; self.aux = None
        self.heads = nn.ModuleDict({t: CisHead(dims[t], 2 * len(CHANNELS[t]), 5 if t == "CNV" else 1) for t in CHANNELS})
        for t in CHANNELS:
            self.register_buffer(f"src_{t}", torch.tensor(chan_sources(t)), persistent=False)

    @property
    def skip_rank(self):
        return self.base.skip_rank

    def forward(self, x, roles):
        out = self.base(x, roles); self.aux = getattr(self.base, "aux", None)
        for t, head in self.heads.items():
            C = x.get(f"cis_{t}")
            if C is None:
                continue
            use = (roles[:, getattr(self, f"src_{t}")] == 0).float()          # B x k
            y = head(C * use[:, None, :])
            out[t] = out[t] + (y if t == "CNV" else y.squeeze(-1))
        return out

    def embed(self, x, roles):
        return self.base.embed(x, roles)


@torch.no_grad()
def cis_init(model, D, alpha_ridge=1e3, lam=10.0):
    """Closed-form start for the cis heads (training split only): per target t, 5-fold cross-fitted ridge
    from the other three modalities gives out-of-fold residuals; each gene's cis weights are then the
    per-gene ridge solution (penalty lam) of those residuals on its cis channels. Together with the
    ridge-initialised skip path the model starts at the benchmark's best family (cis_ridge)."""
    tr = D.idx["train"]; n = len(tr)
    folds = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(tr.device) % 5
    for t, head in model.heads.items():
        srcs = [s for s in ("GEN", "CNV", "METH", "EXPR") if s != t]
        X = torch.cat([D.x[s][tr] for s in srcs], 1).double()
        Y = (torch.nn.functional.one_hot(D.cnv_class[tr], 5).double().reshape(n, -1) if t == "CNV" else D.x[t][tr].double())
        P = torch.zeros_like(Y)
        for f in range(5):
            a, b = folds != f, folds == f
            mu, ym = X[a].mean(0), Y[a].mean(0); Xa = X[a] - mu
            M = torch.linalg.solve(Xa @ Xa.T + alpha_ridge * torch.eye(int(a.sum()), device=X.device, dtype=X.dtype), Y[a] - ym)
            P[b] = (X[b] - mu) @ Xa.T @ M + ym
        Rz = (Y - P).float()
        c = head.c; G = head.W.shape[0]
        Rz = Rz.view(n, G, c)
        if t == "CNV":   # residual in probability space -> approx logit scale (p(1-p) ~ 0.2)
            Rz = Rz / 0.2
        C = D.cis[t][tr]                                                       # n,G,k
        Cm = C - C.mean(0); Rm = Rz - Rz.mean(0)
        XtX = torch.einsum("ngk,ngj->gkj", Cm, Cm) + lam * torch.eye(C.shape[-1], device=C.device)
        XtY = torch.einsum("ngk,ngc->gkc", Cm, Rm)
        W = torch.linalg.solve(XtX, XtY)                                      # G,k,c
        head.W.copy_(W); head.b.copy_(-(C.mean(0)[..., None] * W).sum(1))
