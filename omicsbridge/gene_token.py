"""GeneTokenBridge: a gene-tokenised, weight-shared cross-omics model.

Why a different architecture
----------------------------
The transformer in `model.py` gives every gene its own input and output weight vector
(`Linear(5000, K*d)` and a `5000`-wide head per modality, ~45 M parameters). Those weights are
estimated from 340 patients, so each gene's parameters see 340 numbers. That is why plain deep
nets lose to ridge here, and why the fix so far has been to bolt closed-form linear parts
(ridge skip path, per-gene cis heads, RidgeCis) onto the network.

This model removes the cause instead of compensating for it. One **gene token** is built per gene
from that gene's own measurements across the four omics, and **every weight is shared across
genes**. Gene identity enters only through a learned embedding. The effective sample size for the
shared weights becomes patients x genes (~340 x 12,000), not patients, so the model can be trained
without relying on a closed-form crutch.

Three consequences matter here:

1. **Cis relations are structural, not bolted on.** A gene's own copy number, promoter and body
   methylation and mutation state sit inside its token, so the cis signal (the single largest gain
   in the current model, added through `cis.py` because top-variance selection hid it) is available
   by construction.
2. **Trans context is cheap.** Genes talk to each other only through a small set of latent tokens,
   Perceiver-style: genes -> latents -> genes. Cost is O(n_genes * n_latents), not O(n_genes^2), so
   all ~12,000 genes can be carried at once instead of being squeezed into 8 tokens per modality.
3. **Per-gene calibration is explicit.** Each gene has a scalar scale and offset applied to the
   shared head's output, initialised to identity. Combined with `calibrate.py` this is what keeps
   the across-gene profile (and therefore per-patient correlation) honest.

Parameter count at d=128 with ~12,000 union genes is ~2 M, against 45 M, almost all of it the gene
embedding table.

Training note: because the weights are shared, a random subset of genes can be used at each step
(`gene_sample`), which cuts activation memory and regularises. Inference runs all genes in chunks.

Interface matches `model.py`: `forward(x, roles) -> {m: (B, D_m)}`, CNV as (B, D, 5).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODS = ("GEN", "CNV", "METH", "EXPR")
ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED, ROLE_MASKED = 0, 1, 2, 3
# the five per-gene channels a token reads: METH is split into promoter and body
CHANNELS = ("GEN", "CNV", "METH_promoter", "METH_body", "EXPR")
CH_MOD = {"GEN": "GEN", "CNV": "CNV", "METH_promoter": "METH", "METH_body": "METH", "EXPR": "EXPR"}


def build_gene_index(columns, n_prom):
    """Map each modality's feature axis onto one union gene axis.

    columns: either {"GEN", "CNV", "METH_promoter", "METH_body", "EXPR"} (as artifacts/transform_config.json
             stores it) or {"GEN", "CNV", "METH", "EXPR"} with METH the promoter+body concatenation that
             OmicsData builds, whose first n_prom entries are the promoter block.
    Returns (genes, idx) where genes is the union vocabulary and
    idx[channel] = (gene_positions, feature_positions) as int64 arrays.
    """
    def clean(c):
        return [str(g).split("|")[0].strip() for g in c]

    if "METH_promoter" in columns:
        mp, mb = clean(columns["METH_promoter"]), clean(columns["METH_body"])
    else:
        meth = clean(columns["METH"]); mp, mb = meth[:n_prom], meth[n_prom:]
    per = {"GEN": clean(columns["GEN"]), "CNV": clean(columns["CNV"]),
           "METH_promoter": mp, "METH_body": mb, "EXPR": clean(columns["EXPR"])}
    genes = sorted({g for v in per.values() for g in v})
    pos = {g: i for i, g in enumerate(genes)}
    idx = {}
    for ch, names in per.items():
        gp, fp = [], []
        for j, g in enumerate(names):
            if g in pos:            # keep the first feature per gene on this channel
                gp.append(pos[g]); fp.append(j)
        idx[ch] = (np.asarray(gp, np.int64), np.asarray(fp, np.int64))
    return genes, idx


class CrossAttn(nn.Module):
    """Pre-norm cross-attention block (queries attend to a key/value set)."""

    def __init__(self, d, heads, p):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.nf = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))

    def forward(self, q, kv, key_padding_mask=None):
        h, _ = self.att(self.nq(q), self.nk(kv), self.nk(kv), key_padding_mask=key_padding_mask, need_weights=False)
        q = q + h
        return q + self.ff(self.nf(q))


class GeneTokenBridge(nn.Module):
    def __init__(self, dims, columns, n_prom, d=128, latents=64, layers=3, heads=8,
                 p_drop=0.1, p_in=0.2, gene_sample=2048, chunk=4096):
        super().__init__()
        self.dims, self.d, self.gene_sample, self.chunk = dims, d, gene_sample, chunk
        genes, idx = build_gene_index(columns, n_prom)
        self.genes, self.n_genes = genes, len(genes)
        for ch, (gp, fp) in idx.items():                      # buffers: move with .to(device)
            self.register_buffer(f"gp_{ch}", torch.from_numpy(gp), persistent=False)
            self.register_buffer(f"fp_{ch}", torch.from_numpy(fp), persistent=False)
        self.in_drop = nn.Dropout(p_in)

        # --- gene token: shared projection of (value, measured?, is-input?) over 5 channels -------
        self.tok = nn.Linear(3 * len(CHANNELS), d)
        self.gene_emb = nn.Embedding(self.n_genes, d)
        nn.init.normal_(self.gene_emb.weight, std=0.02)
        self.role_emb = nn.Embedding(4, d)                    # pooled over modalities, added to every gene
        self.tok_norm = nn.LayerNorm(d)

        # --- Perceiver trunk: genes -> latents -> latents -> genes -------------------------------
        self.latent = nn.Parameter(torch.randn(latents, d) * 0.02)
        self.read_in = CrossAttn(d, heads, p_drop)
        sl = nn.TransformerEncoderLayer(d, heads, 4 * d, p_drop, activation="gelu",
                                        batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(sl, layers, enable_nested_tensor=False)
        self.read_out = CrossAttn(d, heads, p_drop)
        self.norm = nn.LayerNorm(d)

        # --- shared output heads (one small head per channel, applied to every gene) --------------
        outw = {"GEN": 1, "CNV": 5, "METH_promoter": 1, "METH_body": 1, "EXPR": 1}
        self.head = nn.ModuleDict({ch: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
                                                     nn.Linear(d, outw[ch])) for ch in CHANNELS})
        # per-gene affine calibration of the shared head, identity at init (see calibrate.py)
        self.cal_a = nn.ParameterDict({ch: nn.Parameter(torch.ones(self.n_genes)) for ch in CHANNELS})
        self.cal_b = nn.ParameterDict({ch: nn.Parameter(torch.zeros(self.n_genes)) for ch in CHANNELS})

    # ---------------------------------------------------------------- token construction
    def _scatter(self, x, roles, gsel):
        """Build (B, G, 3*C) gene features on the selected genes."""
        B = roles.shape[0]; G = gsel.numel(); dev = gsel.device
        feats = x["GEN"].new_zeros(B, G, 3 * len(CHANNELS))
        inv = torch.full((self.n_genes,), -1, dtype=torch.long, device=dev)
        inv[gsel] = torch.arange(G, device=dev)
        for c, ch in enumerate(CHANNELS):
            gp, fp = getattr(self, f"gp_{ch}"), getattr(self, f"fp_{ch}")
            row = inv[gp]; keep = row >= 0
            if not torch.any(keep):
                continue
            row, col = row[keep], fp[keep]
            mi = MODS.index(CH_MOD[ch])
            r = roles[:, mi]
            is_in = ((r == ROLE_INPUT) | (r == ROLE_MASKED)).to(feats.dtype)[:, None]
            off = self.dims["METH"] // 2 if ch == "METH_body" else 0
            v = self.in_drop(x[CH_MOD[ch]])[:, col + off] * is_in
            feats[:, row, 3 * c + 0] = v
            feats[:, row, 3 * c + 1] = 1.0                      # measured on this channel
            feats[:, row, 3 * c + 2] = is_in.expand(B, row.numel())
        return feats

    def encode(self, x, roles, gsel):
        B = roles.shape[0]
        h = self.tok(self._scatter(x, roles, gsel))
        h = h + self.gene_emb(gsel)[None]
        h = h + self.role_emb(roles).mean(1)[:, None, :]        # task descriptor, broadcast to all genes
        h = self.tok_norm(h)
        z = self.latent[None].expand(B, -1, -1)
        z = self.read_in(z, h)
        z = self.trunk(z)
        return self.norm(self.read_out(h, z))

    def _decode(self, g, gsel, out, B):
        for ch in CHANNELS:
            gp, fp = getattr(self, f"gp_{ch}"), getattr(self, f"fp_{ch}")
            dev = gsel.device
            inv = torch.full((self.n_genes,), -1, dtype=torch.long, device=dev)
            inv[gsel] = torch.arange(gsel.numel(), device=dev)
            row = inv[gp]; keep = row >= 0
            if not torch.any(keep):
                continue
            row, col = row[keep], fp[keep]
            y = self.head[ch](g[:, row])                        # (B, k, outw)
            a = self.cal_a[ch][gp[keep]][None, :, None]; b = self.cal_b[ch][gp[keep]][None, :, None]
            y = y * a + b
            m = CH_MOD[ch]
            off = self.dims["METH"] // 2 if ch == "METH_body" else 0
            if m == "CNV":
                out[m][:, col + off] = y
            else:
                out[m][:, col + off] = y[..., 0]
        return out

    def forward(self, x, roles, gsel=None):
        B = roles.shape[0]; dev = roles.device
        out = {m: x["GEN"].new_zeros(B, self.dims[m], 5) if m == "CNV" else x["GEN"].new_zeros(B, self.dims[m])
               for m in MODS}
        if gsel is None and self.training and self.gene_sample and self.gene_sample < self.n_genes:
            gsel = torch.randperm(self.n_genes, device=dev)[:self.gene_sample]
        if gsel is not None:
            return self._decode(self.encode(x, roles, gsel), gsel, out, B)
        all_g = torch.arange(self.n_genes, device=dev)          # inference: all genes, in chunks
        for s in range(0, self.n_genes, self.chunk):
            sel = all_g[s:s + self.chunk]
            out = self._decode(self.encode(x, roles, sel), sel, out, B)
        return out

    @torch.no_grad()
    def embed(self, x, roles, n=4096):
        """Patient embedding: the mean latent state (B, d)."""
        dev = roles.device
        sel = torch.arange(min(n, self.n_genes), device=dev)
        B = roles.shape[0]
        h = self.tok(self._scatter(x, roles, sel)) + self.gene_emb(sel)[None]
        h = self.tok_norm(h + self.role_emb(roles).mean(1)[:, None, :])
        z = self.trunk(self.read_in(self.latent[None].expand(B, -1, -1), h))
        return z.mean(1)
