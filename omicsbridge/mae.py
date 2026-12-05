"""OmicsBridge-MAE: multiple modality-specific (variational) autoencoders with product-of-experts fusion.

Same interface as OmicsBridge (forward(x, roles) -> {mod: prediction}, embed(x, roles)).

  encoder_m : x_m -> (mu_m, logvar_m)          one VAE encoder per omics (TMO-Net-style idea)
  fusion    : product of Gaussian experts over the INPUT modalities of each sample (+ N(0, I) prior),
              so any input subset maps into one shared latent space (no retraining per task)
  decoder_m : z -> x_m                         one decoder per omics; all targets are decoded from z
  skip      : optional reduced-rank linear map input -> target (as in the transformer model)
  aux loss  : beta * KL(q(z|inputs) || N(0,I)) + align_w * InfoNCE between unimodal posteriors of the
              same patient (cross-modal latent alignment), stored in self.aux after each training forward.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import MODS, ROLE_INPUT, ROLE_MASKED


def mlp(din, dh, dout, p):
    return nn.Sequential(nn.Linear(din, dh), nn.LayerNorm(dh), nn.GELU(), nn.Dropout(p), nn.Linear(dh, dout))


class OmicsBridgeMAE(nn.Module):
    def __init__(self, dims, latent=128, hidden=1024, p_drop=0.2, p_in=0.0, skip_rank=128, beta=1e-3,
                 align_w=0.1, tau=0.2, dec_hidden=None):
        super().__init__()
        self.dims, self.latent, self.beta, self.align_w, self.tau = dims, latent, beta, align_w, tau
        self.in_drop = nn.Dropout(p_in)
        out = {"GEN": dims["GEN"], "CNV": 5 * dims["CNV"], "METH": dims["METH"], "EXPR": dims["EXPR"]}
        self.enc = nn.ModuleDict({m: mlp(dims[m], hidden, 2 * latent, p_drop) for m in MODS})
        self.dec = nn.ModuleDict({m: mlp(latent, dec_hidden or hidden, out[m], p_drop) for m in MODS})
        self.skip_rank = skip_rank
        if skip_rank:
            self.skip = nn.ModuleDict({f"{s}2{t}": nn.Sequential(nn.Linear(dims[s], skip_rank, bias=False),
                                                                 nn.Linear(skip_rank, out[t], bias=False))
                                       for s in MODS for t in MODS if s != t})
            for mod in self.skip.values():
                nn.init.zeros_(mod[1].weight)
        self.aux = None

    def posterior(self, x, roles):
        is_in = ((roles == ROLE_INPUT) | (roles == ROLE_MASKED)).float()        # (B, 4)
        mus, lvs = [], []
        for m in MODS:
            h = self.enc[m](self.in_drop(x[m]))
            mus.append(h[:, :self.latent]); lvs.append(h[:, self.latent:].clamp(-6, 6))
        mu, lv = torch.stack(mus, 1), torch.stack(lvs, 1)                         # (B, 4, L)
        prec = torch.exp(-lv) * is_in[..., None]
        P = 1.0 + prec.sum(1)                                                     # prior expert precision 1
        mu_f = (mu * prec).sum(1) / P
        return mu_f, -torch.log(P), mu, is_in

    def forward(self, x, roles):
        mu_f, lv_f, mu, is_in = self.posterior(x, roles)
        z = mu_f + torch.randn_like(mu_f) * torch.exp(0.5 * lv_f) if self.training else mu_f
        B = z.shape[0]; out = {}
        if self.skip_rank:
            xin = {s: self.in_drop(x[s]) * is_in[:, j:j + 1] for j, s in enumerate(MODS)}
        for m in MODS:
            y = self.dec[m](z)
            if self.skip_rank:
                for s in MODS:
                    if s != m:
                        y = y + self.skip[f"{s}2{m}"](xin[s])
            out[m] = y.view(B, self.dims["CNV"], 5) if m == "CNV" else y
        if self.training:
            kl = -0.5 * (1 + lv_f - mu_f ** 2 - lv_f.exp()).sum(1).mean()
            al = torch.zeros((), device=z.device)
            n = 0
            for i in range(4):          # InfoNCE between each pair of input modalities' unimodal means
                for j in range(i + 1, 4):
                    s = (is_in[:, i] * is_in[:, j]) > 0
                    if s.sum() >= 4:
                        a = F.normalize(mu[s, i], dim=1); b = F.normalize(mu[s, j], dim=1)
                        lg = a @ b.T / self.tau; lab = torch.arange(len(a), device=z.device)
                        al = al + 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)); n += 1
            self.aux = self.beta * kl + self.align_w * (al / max(n, 1))
        return out

    @torch.no_grad()
    def embed(self, x, roles):
        return self.posterior(x, roles)[0]
