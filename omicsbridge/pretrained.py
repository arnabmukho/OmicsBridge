"""Use the released OmicsBridge model on new samples.

    from omicsbridge.pretrained import OmicsBridgePretrained
    ob = OmicsBridgePretrained("omicsbridge-v1")                 # folder made by scripts/export_weights.py
    out = ob.predict({"EXPR": tpm, "CNV": cnv, "GEN": mut}, targets=["METH"])
    out["METH_promoter_beta"]                                     # patients x genes, beta values

Inputs are gene-level matrices, patients (rows) x HGNC gene symbols (columns), in their native units:
  EXPR           TPM (not log-transformed)
  METH_promoter  beta value, mean over TSS1500/TSS200/5'UTR/1stExon probes of the gene (450K / EPIC)
  METH_body      beta value, mean over gene-body probes            (METH needs both blocks)
  CNV            GISTIC-like gene state in {-2, -1, 0, 1, 2}
  GEN            0/1 protein-altering somatic mutation (whole-exome; absent coding genes = wild type)
Any non-empty subset of the four modalities can be given; the rest can be predicted. Genes missing from an
input are treated as the training-cohort mean. Outputs are native DataFrames (see omicsbridge.predict):
EXPR_tpm, EXPR_log2tpm, METH_promoter_beta, METH_body_beta, CNV_state, CNV_prob, GEN_prob, GEN_binary.

The prediction is exactly the benchmarked final model: the average of 10 networks (5 transformer + 5
multi-autoencoder, each with per-gene cis heads, per-target-modality checkpoints), blended per tier and target
modality with RidgeCis (closed-form ridge + per-gene cis correction, refitted at load time on the 400 TCGA-HNSC
development patients shipped with the weights).
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch

from .build import build_model
from .cis import CHANNELS, chan_sources
from .model import MODS, ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED
from .predict import inverse_transform
from .ridge_cis import _ridge, _gate

BLOCKS = ("GEN", "CNV", "METH_promoter", "METH_body", "EXPR")


class OmicsBridgePretrained:
    def __init__(self, path, device=None):
        self.path = Path(path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        rd = lambda f: json.loads((self.path / f).read_text())  # noqa: E731
        self.manifest = rd("manifest.json")
        self.cfg = rd("preprocessing/transform_config.json")
        self.scal = dict(np.load(self.path / "preprocessing/scalers.npz"))
        self.cis_st = dict(np.load(self.path / "preprocessing/cis_stats.npz"))
        self.thr = rd("preprocessing/gen_thresholds.json")
        self.alpha = rd("preprocessing/ridge_alphas.json")
        self.coding = set((self.path / "preprocessing/protein_coding_genes.txt").read_text().split())
        self.runs, self.blend = self.manifest["runs"], self.manifest["ridge_blend"]
        self.n_prom = len(self.cfg["columns"]["METH_promoter"])
        self.dims = {"GEN": len(self.cfg["columns"]["GEN"]), "CNV": len(self.cfg["columns"]["CNV"]),
                     "METH": 2 * self.n_prom, "EXPR": len(self.cfg["columns"]["EXPR"])}
        ref = np.load(self.path / "reference/train_model_space.npz")
        t = lambda a: torch.tensor(np.asarray(a, np.float32), device=self.device)  # noqa: E731
        self.ref_x = {m: t(ref[m]) for m in MODS}
        self.ref_cnv = torch.tensor(ref["CNV_state"].astype(np.int64) + 2, device=self.device)
        rc = np.load(self.path / "reference/train_cis.npz")
        self.ref_cis = {m: t(rc[m]) for m in CHANNELS}
        self._nets = {}

    # ------------------------------------------------------------------ inputs
    def _genes(self, target):
        c = self.cfg["columns"]
        return c["METH_promoter"] + c["METH_body"] if target == "METH" else c[target]

    def prepare(self, inputs):
        """native DataFrames -> (patients, model-space tensors, cis tensors, input modalities)."""
        unknown = set(inputs) - set(BLOCKS)
        if unknown:
            raise ValueError(f"unknown input blocks {unknown}; use {BLOCKS}")
        if ("METH_promoter" in inputs) != ("METH_body" in inputs):
            raise ValueError("METH needs both METH_promoter and METH_body")
        pats = list(next(iter(inputs.values())).index)
        c, s = self.cfg["columns"], self.scal
        raw, x = {}, {}
        n = len(pats)
        if "EXPR" in inputs:
            lt = np.log2(inputs["EXPR"].reindex(pats).astype(float) + 1)
            raw["EXPR"] = lt
            x["EXPR"] = ((lt.reindex(columns=c["EXPR"]) - s["EXPR_mean"]) / s["EXPR_sd"]).fillna(0).to_numpy(np.float32)
        if "METH_promoter" in inputs:
            parts = []
            for reg, key in (("promoter", "PROM"), ("body", "BODY")):
                b = inputs[f"METH_{reg}"].reindex(pats).astype(float).clip(self.cfg["beta_clip"], 1 - self.cfg["beta_clip"])
                M = np.log2(b / (1 - b)); raw[key] = M
                parts.append(((M.reindex(columns=c[f"METH_{reg}"]) - s[f"METH_{reg}_mean"]) / s[f"METH_{reg}_sd"]).fillna(0).to_numpy(np.float32))
            x["METH"] = np.concatenate(parts, 1)
        if "CNV" in inputs:
            cn = inputs["CNV"].reindex(pats).astype(float); raw["CNV"] = cn
            x["CNV"] = (cn.reindex(columns=c["CNV"]).fillna(0) / 2.0).to_numpy(np.float32)
        if "GEN" in inputs:
            g = inputs["GEN"].reindex(pats).astype(float); raw["GEN"] = g
            self._gen_rows = np.asarray(pd.Index(pats).isin(inputs["GEN"].index))   # patients with mutation data
            x["GEN"] = g.reindex(columns=c["GEN"]).fillna(0).to_numpy(np.float32)
        X = {m: torch.tensor(x[m], device=self.device) if m in x else torch.zeros(n, self.dims[m], device=self.device) for m in MODS}
        cis = {}
        for t, chans in CHANNELS.items():
            cs = []
            for j, (rname, _) in enumerate(chans):
                z, f = self._channel(rname, raw.get(rname), pats, self._genes(t), self.cis_st[f"{t}_{j}_mu"], self.cis_st[f"{t}_{j}_sd"])
                cs += [z, f]
            cis[t] = torch.tensor(np.stack(cs, -1), device=self.device)
        mods = [m for m in MODS if m in x]
        return pats, X, cis, mods

    def _channel(self, rname, d, pats, genes, mu, sd):
        """identical to omicsbridge.cis._channel with fixed training statistics."""
        if d is None:
            a = np.full((len(pats), len(genes)), np.nan)
        else:
            a = d.loc[:, ~d.columns.duplicated()].reindex(columns=genes).to_numpy(np.float64)
            if rname == "GEN":
                cod = np.array([g in self.coding for g in genes]); has = self._gen_rows
                a[np.ix_(has, cod)] = np.nan_to_num(a[np.ix_(has, cod)], nan=0.0)   # assayed wild type
        okg = np.isfinite(mu)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (a - np.nan_to_num(mu)) / np.where(okg & (sd > 1e-6), sd, np.inf)
        flag = np.isfinite(z) & okg[None]
        return np.where(flag, z, 0.0).clip(-6, 6).astype(np.float32), flag.astype(np.float32)

    # ------------------------------------------------------------------ models
    def _net(self, run, m):
        key = (run, m)
        if key not in self._nets:
            d = self.path / "networks" / run
            c = json.loads((d / "config.json").read_text())
            net = build_model(c, c["dims"])
            sd = torch.load(d / f"{m}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            self._nets[key] = net.to(self.device).eval()
        return self._nets[key]

    @torch.no_grad()
    def _network_preds(self, X, cis, inputs, targets, batch=256):
        n = len(next(iter(X.values())))
        roles = torch.full((n, 4), ROLE_UNUSED, dtype=torch.long, device=self.device)
        for i, m in enumerate(MODS):
            if m in inputs: roles[:, i] = ROLE_INPUT
            if m in targets: roles[:, i] = ROLE_TARGET
        acc = {m: [] for m in targets}
        for run in self.runs:
            for m in targets:
                net, parts = self._net(run, m), []
                for s in range(0, n, batch):
                    sl = slice(s, s + batch)
                    x = {k: (X[k][sl] if k in inputs else torch.zeros_like(X[k][sl])) for k in MODS} | {f"cis_{t}": v[sl] for t, v in cis.items()}
                    o = net(x, roles[sl])[m]
                    parts.append(o.softmax(-1) if m == "CNV" else torch.sigmoid(o) if m == "GEN" else o.float())
                acc[m].append(torch.cat(parts).cpu().numpy())
        return {m: np.mean(v, 0) for m, v in acc.items()}

    @torch.no_grad()
    def _ridgecis(self, X, cis, inputs, targets, task, lam=10.0):
        """omicsbridge.ridge_cis.fit_predict on the shipped development patients (same folds, same alpha)."""
        Xtr = torch.cat([self.ref_x[s] for s in inputs], 1).double(); n = len(Xtr)
        Xq = torch.cat([X[s] for s in inputs], 1).double()
        folds = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(Xtr.device) % 5
        alpha, out = self.alpha[task], {}
        for m in targets:
            Y = torch.nn.functional.one_hot(self.ref_cnv, 5).double().reshape(n, -1) if m == "CNV" else self.ref_x[m].double()
            y = _ridge(Xtr, Y, Xq, alpha)
            P = torch.zeros_like(Y)
            for f in range(5):
                a, b = folds != f, folds == f
                P[b] = _ridge(Xtr[a], Y[a], Xtr[b], alpha)
            c = 5 if m == "CNV" else 1; G = Y.shape[1] // c
            R = (Y - P).view(n, G, c)
            Ct = _gate(self.ref_cis[m].double(), m, inputs)
            cm, rm = Ct.mean(0), R.mean(0); Cc, Rc = Ct - cm, R - rm
            W = torch.linalg.solve(torch.einsum("ngk,ngj->gkj", Cc, Cc) + lam * torch.eye(Ct.shape[-1], device=Ct.device, dtype=Ct.dtype),
                                   torch.einsum("ngk,ngc->gkc", Cc, Rc))
            Cq = _gate(cis[m].double(), m, inputs)
            y = (y + (torch.einsum("ngk,gkc->ngc", Cq - cm, W) + rm).reshape(len(Xq), -1)).float()
            if m == "CNV":
                p = y.view(len(Xq), -1, 5).clamp(min=1e-4); out[m] = (p / p.sum(-1, keepdim=True)).cpu().numpy()
            elif m == "GEN":
                out[m] = y.clamp(1e-4, 1 - 1e-4).cpu().numpy()
            else:
                out[m] = y.cpu().numpy()
        return out

    # ------------------------------------------------------------------ public API
    def predict_model_space(self, inputs, targets=None):
        pats, X, cis, ins = self.prepare(inputs)
        targets = [m for m in MODS if m in (targets or MODS) and m not in ins]
        if not ins or not targets:
            raise ValueError("need at least one input modality and one target modality not among the inputs")
        task = "+".join(ins) + "->" + "+".join(targets)
        tier = 1 if len(ins) + len(targets) == 4 else 2
        net = self._network_preds(X, cis, ins, targets)
        rc = self._ridgecis(X, cis, ins, targets, task)
        out = {}
        for m in targets:
            w = self.blend.get(f"{tier}:{m}", 0.0)
            out[m] = w * rc[m] + (1 - w) * net[m]
        return pats, out

    def predict(self, inputs, targets=None):
        """Native-format predictions, {block: DataFrame (patients x genes)}."""
        pats, out = self.predict_model_space(inputs, targets)
        D = SimpleNamespace(cfg=self.cfg, n_prom=self.n_prom)
        return inverse_transform(out, D, pats, self.scal, self.thr)

    @torch.no_grad()
    def embed(self, inputs):
        """Patient embeddings (mean of the input-modality tokens of the first ensemble member; 64-d)."""
        pats, X, cis, ins = self.prepare(inputs)
        if "embed" not in self._nets:
            d = self.path / "networks" / self.runs[0]; c = json.loads((d / "config.json").read_text())
            net = build_model(c, c["dims"]); sd = torch.load(d / "embed.pt", map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            self._nets["embed"] = net.to(self.device).eval()
        roles = torch.tensor([[ROLE_INPUT if m in ins else ROLE_TARGET for m in MODS]] * len(pats), device=self.device)
        x = {m: (X[m] if m in ins else torch.zeros_like(X[m])) for m in MODS} | {f"cis_{t}": v for t, v in cis.items()}
        e = self._nets["embed"].embed(x, roles).cpu().numpy()
        return pd.DataFrame(e, index=pd.Index(pats, name="patient"), columns=[f"emb_{i}" for i in range(e.shape[1])])
