"""OmicsBridge: one shared, task-conditioned encoder/decoder for all 50 cross-modal tasks.

Each modality m is represented by K tokens of width d:
  * role = input (or masked-input): tokens = Linear(x_m) reshaped to K x d
  * role = target                  : tokens = learned query tokens for m
  * role = unused                  : tokens dropped from attention (key padding mask)
Every token also gets  modality-embedding + role-embedding + slot-embedding, so the task
descriptor (who is input / target / unused / masked) is visible to every layer.
A pre-norm Transformer mixes the 4K tokens; per-modality heads decode the K output tokens
of each target (and of masked inputs, for Tier-3 denoising reconstruction).
"""
import torch
import torch.nn as nn

MODS = ("GEN", "CNV", "METH", "EXPR")
ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED, ROLE_MASKED = 0, 1, 2, 3


class Head(nn.Module):
    def __init__(self, din, dout, hidden, p):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, dout))

    def forward(self, x):
        return self.net(x)


class OmicsBridge(nn.Module):
    def __init__(self, dims, d=128, K=8, layers=4, heads=8, p_drop=0.1, p_in=0.2, head_hidden=1024, p_head=None, skip_rank=0):
        """dims: {"GEN": D, "CNV": D, "METH": D, "EXPR": D} (model-space feature counts)."""
        super().__init__()
        self.dims, self.d, self.K = dims, d, K
        self.in_drop = nn.Dropout(p_in)  # feature dropout on inputs: anti-memorisation for n~340
        self.enc = nn.ModuleDict({m: nn.Sequential(nn.Linear(dims[m], K * d), nn.Dropout(p_drop)) for m in MODS})
        self.query = nn.ParameterDict({m: nn.Parameter(torch.randn(K, d) * 0.02) for m in MODS})
        self.mod_emb = nn.Parameter(torch.randn(len(MODS), d) * 0.02)
        self.role_emb = nn.Embedding(4, d)
        self.slot_emb = nn.Parameter(torch.randn(K, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p_drop, activation="gelu", batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        out = {"GEN": dims["GEN"], "CNV": 5 * dims["CNV"], "METH": dims["METH"], "EXPR": dims["EXPR"]}
        self.dec = nn.ModuleDict({m: Head(K * d, out[m], head_hidden, p_drop if p_head is None else p_head) for m in MODS})
        # Linear skip path (reduced-rank, ridge-like): out[t] += sum_{s in inputs} V_st(U_st(x_s)).
        # Keeps gene-specific linear relations (e.g. cis copy-number -> expression) that the token
        # bottleneck blurs; the transformer then models the non-linear, task-dependent residual.
        self.skip_rank = skip_rank
        if skip_rank:
            self.skip = nn.ModuleDict({f"{s_}2{t}": nn.Sequential(nn.Linear(dims[s_], skip_rank, bias=False),
                                                                   nn.Linear(skip_rank, out[t], bias=False))
                                       for s_ in MODS for t in MODS if s_ != t})
            for mod in self.skip.values():
                nn.init.zeros_(mod[1].weight)  # start as the pure transformer

    def encode(self, x, roles):
        """x: {m: (B, D_m)}; roles: (B, 4) long. Returns token states (B, 4K, d) and pad mask."""
        B = roles.shape[0]
        toks = []
        for i, m in enumerate(MODS):
            r = roles[:, i]
            is_in = ((r == ROLE_INPUT) | (r == ROLE_MASKED)).float()[:, None, None]
            t_in = self.enc[m](self.in_drop(x[m])).view(B, self.K, self.d)
            t = is_in * t_in + (1 - is_in) * self.query[m][None]
            t = t + self.mod_emb[i] + self.slot_emb[None] + self.role_emb(r)[:, None, :]
            toks.append(t)
        h = torch.cat(toks, 1)
        pad = (roles == ROLE_UNUSED).repeat_interleave(self.K, dim=1)
        h = self.norm(self.trunk(h, src_key_padding_mask=pad))
        return h, pad

    def forward(self, x, roles):
        h, _ = self.encode(x, roles)
        B = h.shape[0]
        out = {}
        if self.skip_rank:
            is_in = ((roles == ROLE_INPUT) | (roles == ROLE_MASKED)).float()
            xin = {s_: self.in_drop(x[s_]) * is_in[:, j:j + 1] for j, s_ in enumerate(MODS)}
        for i, m in enumerate(MODS):
            y = self.dec[m](h[:, i * self.K:(i + 1) * self.K].reshape(B, -1))
            if self.skip_rank:
                for s_ in MODS:
                    if s_ != m:
                        y = y + self.skip[f"{s_}2{m}"](xin[s_])
            out[m] = y.view(B, self.dims["CNV"], 5) if m == "CNV" else y
        return out

    @torch.no_grad()
    def embed(self, x, roles):
        """Patient embedding: mean of output tokens of the INPUT modalities (B, d)."""
        h, _ = self.encode(x, roles)
        w = ((roles == ROLE_INPUT) | (roles == ROLE_MASKED)).float().repeat_interleave(self.K, 1)[..., None]
        return (h * w).sum(1) / w.sum(1).clamp(min=1)
