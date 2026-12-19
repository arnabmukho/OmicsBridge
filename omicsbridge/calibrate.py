"""Per-gene affine recalibration of model-space predictions.

Why this exists
---------------
Per-gene Pearson r asks whether a model ranks patients correctly for one gene. Per-patient r asks whether it
reproduces one patient's profile across genes. In native units that profile is dominated by the cohort-mean
expression level of each gene, so a small *systematic* per-gene offset barely touches per-gene r but distorts
every patient's profile and costs per-patient r. That is why a shrunken linear model (ridge, PLS), whose
per-gene means are exact by construction, can beat a network that has the better per-gene r.

A per-gene affine map  pred_g -> a_g * pred_g + b_g  leaves per-gene Pearson r **exactly** unchanged (Pearson r
is invariant to positive affine transforms of either variable). So this correction cannot cost per-gene accuracy;
it can only repair the across-gene profile.

The offsets are estimated on held-out *development* patients (validation, or train+val for a refit model) and
then applied unchanged to test / external cohorts. No test data is used.

mode="offset"  b_g = mean(true_z - pred_z), a_g = 1        -- removes systematic per-gene bias (default)
mode="affine"  a_g, b_g = per-gene least squares of true_z on pred_z
mode="varmatch" a_g rescales each gene's predicted SD to the observed SD, then b_g re-centres
                (restores spread; raises RMSE, use when variance matters more than error)
"""
import numpy as np

MODES = ("offset", "affine", "varmatch")


def fit(pred, obs, mode="offset", shrink=0.0):
    """pred, obs: (patients, genes) model-space arrays on the SAME held-out patients. -> (a, b), each (genes,)."""
    pred = np.asarray(pred, float); obs = np.asarray(obs, float)
    if pred.shape != obs.shape:
        raise ValueError(f"pred {pred.shape} and obs {obs.shape} must match")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    g = pred.shape[1]; pm = pred.mean(0); om = obs.mean(0)
    if mode == "offset":
        a = np.ones(g); b = om - pm
    elif mode == "affine":
        pc = pred - pm; oc = obs - om
        den = (pc * pc).sum(0)
        a = np.where(den > 0, (pc * oc).sum(0) / np.where(den > 0, den, 1), 1.0)
        b = om - a * pm
    else:  # varmatch
        ps = pred.std(0); os_ = obs.std(0)
        a = np.where(ps > 0, os_ / np.where(ps > 0, ps, 1), 1.0)
        b = om - a * pm
    if shrink:  # pull towards the identity map; shrink=1 disables the correction
        a = (1 - shrink) * a + shrink; b = (1 - shrink) * b
    return a.astype(np.float32), b.astype(np.float32)


def apply(pred, ab):
    a, b = ab
    return np.asarray(pred, float) * a + b


def fit_apply(pred_dev, obs_dev, pred_new, mode="offset", shrink=0.0):
    return apply(pred_new, fit(pred_dev, obs_dev, mode, shrink))
