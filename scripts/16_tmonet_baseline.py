"""TMO-Net baseline on the identical HNSC split (authors' model code, unmodified: ../external/TMO-Net).

Model     : TMO_Net(4 omics, latent 64, encoder [2048, 512], decoder [512, 2048], 'gaussian' reconstruction
            for every omics, KL weight 0.01) - the authors' pre-training configuration.
Training  : the authors' pre-training loop - per batch, a discriminator step (compute_dsc_loss, Adam 1e-4)
            then a generator step (compute_generate_loss, Adam). The pan-cancer contrastive term is dropped
            (one cancer type -> no labels to contrast). Batch 32, drop_last (BatchNorm).
            Trained from scratch on HNSC (the released pan-cancer weights use a different feature space).
Selection : generator lr in {1e-5 (authors' pre-training), 1e-4 (authors' fine-tuning)} and epoch (every 5,
            up to 300) chosen on VALIDATION by the same Tier-1 mean per-gene criterion as the other baselines.
Refit     : trained on all 400 development patients with the chosen lr/epochs; TEST scored on all 50 tasks
            via the authors' cross_modal_generation (PoE over input omics). At evaluation the PoE latent is
            its mean (no sampling noise) - this can only help TMO-Net.
Outputs   : EXPR/METH z-scores as is; GEN regression output clipped to a probability; CNV continuous output
            (state/2) -> 5-class probabilities with a Gaussian kernel (sd 0.5 states) around the predicted state.
Writes results/tmonet_val.json and adds "tmonet" to results/baselines_test_refit400.json.
"""
import importlib.util, json, sys, types
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
EXT = next((p for p in (ROOT / "external/TMO-Net", ROOT.parent / "external/TMO-Net") if p.exists()), ROOT / "external/TMO-Net")
sys.path.insert(0, str(ROOT))
# the authors' loss module imports lifelines only for survival C-index (unused here)
sys.modules.setdefault("lifelines", types.ModuleType("lifelines"))
lu = types.ModuleType("lifelines.utils"); lu.concordance_index = None; sys.modules.setdefault("lifelines.utils", lu)
sys.path.insert(0, str(EXT))
import model.TMO_Net_model as TM  # noqa: E402  (authors' code)

spec = importlib.util.spec_from_file_location("bl", ROOT / "scripts/07_baselines.py")
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline  # noqa: E402

D, dev, scal = bl.D, bl.dev, bl.scal
MODS = ("GEN", "CNV", "METH", "EXPR")
T1 = [t for t in TASKS if t["tier"] == 1]


def build():
    torch.manual_seed(0); np.random.seed(0)
    m = TM.TMO_Net(4, [D.dims[k] for k in MODS], 64, [2048, 512], [512, 2048], ["gaussian"] * 4, 0.01).to(dev)
    return m


def train(train_idx, lr, epochs, eval_every=None, eval_fn=None):
    model = build()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dsc_opt = torch.optim.Adam(list(model.discriminator.parameters()) + list(model.infer_discriminator.parameters()), lr=1e-4)
    omics = {k: i for i, k in enumerate(MODS)}
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx), device=dev)]
        for b in perm.split(32):
            if len(b) < 32: continue  # drop_last
            x = [D.x[k][b] for k in MODS]
            TM.un_dfs_freeze(model.discriminator); TM.un_dfs_freeze(model.infer_discriminator)
            cid, dl = model.compute_dsc_loss(x, len(b), omics)
            dsc_opt.zero_grad(); (cid + dl).backward(retain_graph=True); dsc_opt.step()
            TM.dfs_freeze(model.discriminator); TM.dfs_freeze(model.infer_discriminator)
            loss, *_ = model.compute_generate_loss(x, len(b), omics)
            opt.zero_grad(); loss.backward(); opt.step()
        if eval_every and ep % eval_every == 0:
            hist.append((ep, eval_fn(model)))
            print(f"lr={lr} ep={ep} val={hist[-1][1]:.4f}", flush=True)
    return model, hist


@torch.no_grad()
def predict(model, task, idx):
    model.eval()
    orig = TM.reparameterize; TM.reparameterize = lambda mu, logvar: mu   # PoE mean at evaluation
    try:
        ins = [k for k in MODS if k in task["inputs"]]
        out = model.cross_modal_generation([D.x[k][idx] for k in ins], {k: MODS.index(k) for k in ins})
    finally:
        TM.reparameterize = orig
    res = {}
    for m in task["targets"]:
        y = out[MODS.index(m)].float()
        if m == "CNV":
            s = (y * 2).clamp(-2, 2)[..., None]; k = torch.arange(-2, 3, device=dev, dtype=y.dtype)
            p = torch.exp(-((s - k) ** 2) / (2 * 0.5 ** 2)); res[m] = (p / p.sum(-1, keepdim=True)).cpu().numpy()
        elif m == "GEN":
            res[m] = y.clamp(1e-4, 1 - 1e-4).cpu().numpy()
        else:
            res[m] = y.cpu().numpy()
    return res


def val_score(model):
    return float(np.mean([bl.score_val(t, predict(model, t, D.idx["val"])) for t in T1]))


if __name__ == "__main__":
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    sel = {}
    for lr in (1e-5, 1e-4):
        _, h = train(tr, lr, 300, 5, val_score)
        ep, sc = max(h, key=lambda x: x[1]); sel[str(lr)] = {"best_epoch": ep, "val": sc, "curve": h}
    lr_best = max(sel, key=lambda k: sel[k]["val"]); ep_best = sel[lr_best]["best_epoch"]
    (ROOT / "results/tmonet_val.json").write_text(json.dumps({"chosen": {"lr": float(lr_best), "epochs": ep_best}, "runs": sel}, indent=1))
    print("chosen", lr_best, ep_best, flush=True)
    model, _ = train(torch.cat([tr, va]), float(lr_best), ep_best)        # refit on 400
    bf = ROOT / "results/baselines_test_refit400.json"; b = json.loads(bf.read_text())
    for t in TASKS:
        b[t["name"]]["tmonet"] = headline(evaluate_preds(predict(model, t, te), D, te, scal)) | {"lr": float(lr_best), "epochs": ep_best}
        print(t["name"], json.dumps(b[t["name"]]["tmonet"]), flush=True)
    bf.write_text(json.dumps(b, indent=1))
