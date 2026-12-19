"""Step 5: train ONE task-conditioned OmicsBridge model on all 50 tasks.

Sampler : every epoch, the active task set = all 14 Tier-1 tasks + a random rotation of 16
          Tier-2 tasks. Each training patient appears `repeats` times per epoch, each time with
          a task drawn uniformly from the active set -> equal expected samples per active task.
Tier-3  : with prob mask_prob per (sample, input modality), 25-50% of that modality's genes
          are zeroed, its role becomes MASKED, and the masked genes must be reconstructed.
Val     : every epoch, all 50 tasks x 60 val patients, no masking, deterministic.
Stopping: early stopping on mean val loss over all 50 tasks (patience 20).
Logs    : logs/<run>/epochs.csv, task_losses.csv (long format), TensorBoard; checkpoints in
          artifacts/checkpoints/<run>/ (best overall + best per Tier-1 task).

Usage: python -I scripts/06_train.py --run base [--corr 0.5 --var 0.1 --gene_alpha 0.5 ...]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS, MODALITIES  # noqa: E402
from omicsbridge.model import OmicsBridge, MODS, ROLE_INPUT, ROLE_TARGET, ROLE_UNUSED, ROLE_MASKED  # noqa: E402
from omicsbridge.data import OmicsData  # noqa: E402
from omicsbridge.build import build_model  # noqa: E402
from omicsbridge.losses import gaussian_loss, cnv_loss, gen_loss, GeneWeights, gene_corr  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

assert MODS == MODALITIES


def task_roles(device):
    R = torch.full((len(TASKS), 4), ROLE_UNUSED, dtype=torch.long)
    for t in TASKS:
        for i, m in enumerate(MODS):
            if m in t["inputs"]: R[t["id"], i] = ROLE_INPUT
            if m in t["targets"]: R[t["id"], i] = ROLE_TARGET
    return R.to(device)


def compute_loss(model, D, idx, roles, a, gws, masks=None):
    """Return per-sample total loss (B,) and per-modality target losses dict."""
    x = D.batch(idx)
    if masks:
        x = {k: x[k] * (1 - masks[k]) if k in masks else v for k, v in x.items()}
    out = model(x, roles)
    true = D.batch(idx)
    tot = torch.zeros(len(idx), device=idx.device); per = {}
    if model.training and getattr(model, "aux", None) is not None:
        tot = tot + model.aux  # MAE: KL + cross-modal latent alignment (scalar, shared by the batch)
    for i, m in enumerate(MODS):
        sel = roles[:, i] == ROLE_TARGET
        if m == "GEN":
            l = gen_loss(out[m], true[m], sel, D.gen_pos_weight)
        elif m == "CNV":
            l = cnv_loss(out[m], D.cnv_class[idx], sel, D.cnv_class_w, a)
        else:
            l = gaussian_loss(out[m], true[m], sel, a, gws.get(m) if model.training else None)
        tot = tot + l; per[m] = l
        if masks and m in masks:  # Tier-3 reconstruction of masked input genes
            mk = masks[m]; s = roles[:, i] == ROLE_MASKED
            if s.any():
                if m == "CNV":
                    ce = torch.nn.functional.cross_entropy(out[m].permute(0, 2, 1), D.cnv_class[idx], reduction="none")
                    r = (ce * mk).sum(1) / mk.sum(1).clamp(min=1)
                elif m == "GEN":
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(out[m], true[m], pos_weight=D.gen_pos_weight, reduction="none")
                    r = (bce * mk).sum(1) / mk.sum(1).clamp(min=1)
                else:
                    r = (((out[m] - true[m]) ** 2) * mk).sum(1) / mk.sum(1).clamp(min=1)
                tot = tot + a["recon_w"] * r * s.float()
    return tot, per, out


@torch.no_grad()
def validate(model, D, R, a, split="val"):
    model.eval()
    idx = D.idx[split]; res = {}
    for t in TASKS:
        roles = R[t["id"]].expand(len(idx), 4)
        tot, per, out = compute_loss(model, D, idx, roles, a, {})
        r = {"loss": tot.mean().item()}
        for m in t["targets"]:  # per-gene Pearson (GPU), comparable across modalities
            if m == "CNV":
                p = (out[m].softmax(-1) * torch.arange(-2, 3, device=idx.device)).sum(-1); y = D.cnv_class[idx].float() - 2
            elif m == "GEN":
                p = torch.sigmoid(out[m]); y = D.x[m][idx]
            else:
                p = out[m]; y = D.x[m][idx]
            gr = gene_corr(p, y); gr = gr[torch.isfinite(gr) & (y.std(0) > 0)]
            r[f"r_{m}"] = gr.median().item() if len(gr) else 0.0
        if "EXPR" in t["targets"]:
            r["expr_gene_r_median"] = r["r_EXPR"]
        res[t["id"]] = r
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--run", default="base"); A("--seed", type=int, default=0)
    A("--d", type=int, default=128); A("--K", type=int, default=8); A("--layers", type=int, default=4)
    A("--latents", type=int, default=64); A("--gene_sample", type=int, default=2048)
    A("--heads", type=int, default=8); A("--head_hidden", type=int, default=1024)
    A("--p_drop", type=float, default=0.1); A("--p_in", type=float, default=0.2)
    A("--lr", type=float, default=3e-4); A("--wd", type=float, default=0.05); A("--bs", type=int, default=64)
    A("--max_epochs", type=int, default=400); A("--patience", type=int, default=20); A("--repeats", type=int, default=8)
    A("--tier2_per_epoch", type=int, default=16); A("--mask_prob", type=float, default=0.5)
    A("--corr", type=float, default=0.5); A("--var", type=float, default=0.1); A("--gene_alpha", type=float, default=0.0)
    A("--cnv_ordinal", type=float, default=0.25); A("--recon_w", type=float, default=0.5)
    A("--arch", default="transformer", choices=["transformer", "mae", "genetoken"]); A("--stop_on", default="metric", choices=["metric", "loss"])
    A("--latent", type=int, default=128); A("--hidden", type=int, default=1024); A("--dec_hidden", type=int, default=None)
    A("--train_split", default="train", choices=["train", "trainval"])
    A("--save_epochs", default=None, help='JSON {"GEN":e,...}: refit mode, save best_mod_<M>.pt at these epochs, no early stopping')
    A("--beta", type=float, default=1e-3); A("--ridge_init", type=float, default=0.0); A("--align_w", type=float, default=0.1)
    A("--cis", type=int, default=0); A("--save_task_ckpt", type=int, default=0); A("--cis_lr_mult", type=float, default=10.0)
    A("--p_head", type=float, default=None); A("--skip_rank", type=int, default=0); A("--label_smooth", type=float, default=0.0); A("--pw_cap", type=float, default=30.0)
    a = vars(ap.parse_args())
    torch.manual_seed(a["seed"]); rng = np.random.default_rng(a["seed"])
    dev = "cuda"
    D = OmicsData(dev, pw_cap=a["pw_cap"]); R = task_roles(dev)
    if a["train_split"] == "trainval":  # refit on all 400 development patients (val metrics become in-sample)
        D.idx["train"] = torch.cat([D.idx["train"], D.idx["val"]])
    save_ep = json.loads(a["save_epochs"]) if a["save_epochs"] else None
    if save_ep:
        a["max_epochs"] = max(save_ep.values())
    if a["cis"]:
        from omicsbridge.cis import attach_cis
        attach_cis(D)
    model = build_model(a, D.dims).to(dev)
    if a["ridge_init"] > 0 and a["skip_rank"]:
        from omicsbridge.ridge_init import ridge_init_skip
        ridge_init_skip(getattr(model, "base", model), D, alpha=a["ridge_init"])
    if a["cis"]:
        from omicsbridge.cis import cis_init
        cis_init(model, D, alpha_ridge=a["ridge_init"] or 1e3)
    n_params = sum(p.numel() for p in model.parameters())
    cis_p = [p for n_, p in model.named_parameters() if n_.startswith("heads.")]
    base_p = [p for n_, p in model.named_parameters() if not n_.startswith("heads.")]
    opt = torch.optim.AdamW([{"params": base_p}, {"params": cis_p, "lr": a["lr"] * a["cis_lr_mult"]}] if cis_p else model.parameters(),
                            lr=a["lr"], weight_decay=a["wd"])
    gws = {m: GeneWeights(D.dims[m], a["gene_alpha"], dev) for m in ("METH", "EXPR")}
    logd = ROOT / "logs" / a["run"]; ckd = ROOT / "artifacts/checkpoints" / a["run"]
    logd.mkdir(parents=True, exist_ok=True); ckd.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(ROOT / "logs/tensorboard" / a["run"])
    (logd / "config.json").write_text(json.dumps(a | {"n_params": n_params, "dims": D.dims}, indent=1))
    print(f"params {n_params/1e6:.1f}M dims {D.dims}", flush=True)

    t1 = [t["id"] for t in TASKS if t["tier"] == 1]; t2 = [t["id"] for t in TASKS if t["tier"] == 2]
    ntr = len(D.idx["train"])
    steps = int(np.ceil(ntr * a["repeats"] / a["bs"]))
    warm = 5 * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    best, best_ep, bad = float("inf"), -1, 0
    best_mod = {m: -1.0 for m in MODS}; best_mod_ep = {m: -1 for m in MODS}
    best_task = {i: float("inf") for i in t1}
    ep_rows, task_rows = [], []
    for ep in range(1, a["max_epochs"] + 1):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        active = np.array(t1 + list(rng.choice(t2, a["tier2_per_epoch"], replace=False)))
        order = torch.cat([D.idx["train"][torch.randperm(ntr, device=dev)] for _ in range(a["repeats"])])
        tsum = torch.zeros(len(TASKS), device=dev); tcnt = torch.zeros(len(TASKS), device=dev)
        gn_sum, lsum = 0.0, 0.0
        for s in range(steps):
            idx = order[s * a["bs"]:(s + 1) * a["bs"]]
            tid = torch.tensor(rng.choice(active, len(idx)), device=dev)
            roles = R[tid].clone(); masks = {}
            for i, m in enumerate(MODS):
                is_in = roles[:, i] == ROLE_INPUT
                do = is_in & (torch.rand(len(idx), device=dev) < a["mask_prob"])
                if do.any():
                    frac = 0.25 + 0.25 * torch.rand(len(idx), 1, device=dev)
                    mk = (torch.rand(len(idx), D.dims[m], device=dev) < frac).float() * do[:, None].float()
                    masks[m] = mk; roles[do, i] = ROLE_MASKED
            tot, _, _ = compute_loss(model, D, idx, roles, a, gws, masks)
            loss = tot.mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            gn_sum += torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step(); sched.step(); lsum += loss.item()
            tsum.index_add_(0, tid, tot.detach()); tcnt.index_add_(0, tid, torch.ones_like(tot))
        v = validate(model, D, R, a)
        vl = float(np.mean([v[i]["loss"] for i in v])); vl1 = float(np.mean([v[i]["loss"] for i in t1]))
        plateau.step(vl)
        lr = opt.param_groups[0]["lr"]; vram = torch.cuda.max_memory_allocated() / 2 ** 30
        prim = next(t["id"] for t in TASKS if t["name"] == "GEN+CNV+METH->EXPR")
        row = {"epoch": ep, "train_loss": lsum / steps, "val_loss": vl, "val_loss_tier1": vl1, "lr": lr,
               "grad_norm": gn_sum / steps, "wall_s": time.time() - t0, "peak_vram_gb": vram,
               "val_primary_expr_gene_r": v[prim]["expr_gene_r_median"]}
        mod_score = {m: float(np.mean([v[i][f"r_{m}"] for i in t1 if f"r_{m}" in v[i]])) for m in MODS}
        row.update({f"val_r_{m}": mod_score[m] for m in MODS}); row["val_r_mean"] = float(np.mean(list(mod_score.values())))
        for m in MODS:  # per-target-modality checkpoint selection on the per-gene metric
            if save_ep:
                if ep == save_ep[m]:
                    torch.save({"state": model.state_dict(), "epoch": ep, "modality": m, "refit": True}, ckd / f"best_mod_{m}.pt")
                continue
            if mod_score[m] > best_mod[m]:
                best_mod[m], best_mod_ep[m] = mod_score[m], ep
                torch.save({"state": model.state_dict(), "epoch": ep, "modality": m}, ckd / f"best_mod_{m}.pt")
        ep_rows.append(row)
        for i in range(len(TASKS)):
            task_rows.append({"epoch": ep, "task": TASKS[i]["name"], "tier": TASKS[i]["tier"],
                              "train_loss": (tsum[i] / tcnt[i]).item() if tcnt[i] > 0 else np.nan,
                              "val_loss": v[i]["loss"], "val_expr_gene_r": v[i].get("expr_gene_r_median", np.nan)})
            tag = TASKS[i]["name"].replace("->", "_to_").replace("+", "_")
            tb.add_scalar(f"val_task/{tag}", v[i]["loss"], ep)
            if tcnt[i] > 0: tb.add_scalar(f"train_task/{tag}", task_rows[-1]["train_loss"], ep)
        for k, val in row.items():
            if k != "epoch": tb.add_scalar(f"epoch/{k}", val, ep)
        pd.DataFrame(ep_rows).to_csv(logd / "epochs.csv", index=False)
        pd.DataFrame(task_rows).to_csv(logd / "task_losses.csv", index=False)
        print(" ".join(f"{k}={val:.4g}" if isinstance(val, float) else f"{k}={val}" for k, val in row.items()), flush=True)
        for i in t1:
            if v[i]["loss"] < best_task[i]:
                best_task[i] = v[i]["loss"]
                if a["save_task_ckpt"]:  # per-task checkpoints are unused by the ensemble; off by default (disk)
                    torch.save({"state": model.state_dict(), "epoch": ep, "task": TASKS[i]["name"]}, ckd / f"best_task{i:02d}.pt")
        crit = vl if a["stop_on"] == "loss" else -row["val_r_mean"]
        if save_ep:
            if ep == a["max_epochs"]:
                torch.save({"state": model.state_dict(), "epoch": ep, "config": a, "dims": D.dims}, ckd / "best.pt")
            best_ep = ep
            continue
        if crit < best - 1e-4:
            best, best_ep, bad = crit, ep, 0
            torch.save({"state": model.state_dict(), "epoch": ep, "config": a, "dims": D.dims}, ckd / "best.pt")
        else:
            bad += 1
            if bad >= a["patience"]:
                break
    summ = {"best_criterion": best, "stop_on": a["stop_on"], "best_epoch": best_ep, "best_mod_epoch": best_mod_ep,
            "best_mod_val_r": best_mod, "stopped_epoch": ep, "n_params": n_params,
            "peak_vram_gb_max": max(r["peak_vram_gb"] for r in ep_rows)}
    (logd / "summary.json").write_text(json.dumps(summ, indent=1)); print(summ)


if __name__ == "__main__":
    main()
