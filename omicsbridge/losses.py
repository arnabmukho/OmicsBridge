"""Losses in model space, computed per sample so they can be routed to tasks.

Gaussian blocks (EXPR, METH; z-scored):
  mse   : per-sample mean squared error
  corr  : 1 - per-GENE Pearson r across the samples in the batch that target this modality.
          A predictor that outputs the cohort mean has r ~ 0 here, so this term directly
          penalises mean-collapse (the failure mode of the previous attempt).
  var   : (log sd_pred - log sd_true)^2 per gene across the batch: variance preservation.
  gene weights (optional): w_g proportional to (EMA of per-gene MSE)^alpha, normalised to mean 1,
          so hard / under-fit genes are not ignored in favour of easy ones.
CNV : weighted 5-class cross-entropy + ordinal expected-value MSE.
GEN : BCE with per-gene positive weights (prevalence-balanced).
"""
import torch
import torch.nn.functional as F


def gene_corr(pred, true, eps=1e-6):
    p = pred - pred.mean(0, keepdim=True); t = true - true.mean(0, keepdim=True)
    return (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0) + eps)


class GeneWeights:
    def __init__(self, dim, alpha, device, momentum=0.99):
        self.ema = torch.ones(dim, device=device); self.alpha, self.mom = alpha, momentum

    def __call__(self, per_gene_mse=None):
        if per_gene_mse is not None:
            self.ema = self.mom * self.ema + (1 - self.mom) * per_gene_mse.detach()
        if self.alpha == 0:
            return None
        w = self.ema.clamp(min=1e-4) ** self.alpha
        return w / w.mean()


def gaussian_loss(pred, true, sel, cfg, gw=None):
    """pred/true (B,D); sel (B,) bool samples where this block is supervised.
    Returns per-sample loss (B,) (zeros where not sel) and per-gene corr (for logging)."""
    out = torch.zeros(pred.shape[0], device=pred.device)
    if sel.sum() < 2:
        return out
    p, t = pred[sel], true[sel]
    se = (p - t) ** 2
    w = gw(se.mean(0)) if gw is not None else None
    mse = (se * w).mean(1) if w is not None else se.mean(1)
    batch_terms = 0.0
    if cfg["corr"] > 0 and sel.sum() >= 8:
        batch_terms = batch_terms + cfg["corr"] * (1 - gene_corr(p, t)).mean()
    if cfg["var"] > 0 and sel.sum() >= 8:
        lv = torch.log(p.std(0) + 1e-3) - torch.log(t.std(0) + 1e-3)
        batch_terms = batch_terms + cfg["var"] * (lv ** 2).mean()
    out[sel] = mse + batch_terms  # batch-level terms shared equally by the contributing samples
    return out


def cnv_loss(logits, cls, sel, class_w, cfg):
    out = torch.zeros(logits.shape[0], device=logits.device)
    if sel.sum() == 0:
        return out
    lg, c = logits[sel], cls[sel]
    ce = F.cross_entropy(lg.reshape(-1, 5), c.reshape(-1), weight=class_w, reduction="none", label_smoothing=cfg.get("label_smooth", 0.0)).view(c.shape).mean(1)
    ev = (lg.softmax(-1) * torch.arange(-2, 3, device=lg.device)).sum(-1)
    ordinal = ((ev - (c - 2).float()) ** 2).mean(1)
    out[sel] = ce + cfg["cnv_ordinal"] * ordinal
    return out


def gen_loss(logits, y, sel, pos_weight):
    out = torch.zeros(logits.shape[0], device=logits.device)
    if sel.sum() == 0:
        return out
    out[sel] = F.binary_cross_entropy_with_logits(logits[sel], y[sel], pos_weight=pos_weight, reduction="none").mean(1)
    return out
