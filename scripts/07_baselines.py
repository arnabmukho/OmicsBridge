"""Step 6: baselines on identical splits, all 50 tasks (vanilla AE: 14 Tier-1 tasks).

mean   : per-gene training-cohort mean (z=0; CNV = train class frequencies; GEN = prevalence).
         The critical sanity floor: high per-patient r, ~0 per-gene r.
ridge  : multi-output ridge on the concatenated input modalities (kernel/dual form, n=340);
         alpha chosen on validation per task from a grid.
knn    : k-nearest-neighbour regression (cosine on standardised inputs); k chosen on validation.
ae     : vanilla autoencoder-style MLP translator (inputs -> bottleneck 256 -> targets), MSE/BCE/CE,
         trained per Tier-1 task with early stopping on validation.
All predictions are evaluated with omicsbridge.evaluate on the TEST split (hyper-parameters
picked on VAL only). Output: results/baselines_<split>.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.data import OmicsData  # noqa: E402
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline  # noqa: E402
from omicsbridge.losses import gene_corr  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
D = OmicsData(dev)
scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]


def targets_tensor(m, idx):
    if m == "CNV":
        return torch.nn.functional.one_hot(D.cnv_class[idx], 5).float().reshape(len(idx), -1)
    return D.x[m][idx]


def to_pred(m, y):
    """Raw regression output -> model-space prediction format."""
    y = y.float()
    if m == "CNV":
        p = y.view(len(y), -1, 5).clamp(min=1e-4); return (p / p.sum(-1, keepdim=True)).cpu().numpy()
    if m == "GEN":
        return y.clamp(1e-4, 1 - 1e-4).cpu().numpy()
    return y.cpu().numpy()


def X(t, idx):
    return torch.cat([D.x[m][idx] for m in t["inputs"]], 1)


def score_val(t, preds_val):
    """Single model-selection score on VAL: mean over targets of a per-gene criterion (higher better)."""
    s = []
    for m in t["targets"]:
        y = targets_tensor(m, va); p = torch.tensor(preds_val[m], device=dev).reshape(len(va), -1)
        s.append(gene_corr(p, y).nan_to_num().mean().item())
    return float(np.mean(s))


def mean_baseline(t, idx):
    return {m: to_pred(m, targets_tensor(m, tr).mean(0, keepdim=True).expand(len(idx), -1)) for m in t["targets"]}


def ridge(t, alpha, idx):
    Xtr = X(t, tr).double(); mu = Xtr.mean(0)
    Kt = (Xtr - mu) @ (Xtr - mu).T
    A = torch.linalg.solve(Kt + alpha * torch.eye(len(tr), device=dev, dtype=torch.float64),
                           torch.eye(len(tr), device=dev, dtype=torch.float64))
    Kq = (X(t, idx).double() - mu) @ (Xtr - mu).T
    out = {}
    for m in t["targets"]:
        Y = targets_tensor(m, tr).double(); ym = Y.mean(0)
        out[m] = to_pred(m, Kq @ (A @ (Y - ym)) + ym)
    return out


def knn(t, k, idx):
    a = torch.nn.functional.normalize(X(t, idx), dim=1); b = torch.nn.functional.normalize(X(t, tr), dim=1)
    nn_idx = (a @ b.T).topk(k, dim=1).indices
    return {m: to_pred(m, targets_tensor(m, tr)[nn_idx].mean(1)) for m in t["targets"]}


def ae(t, idx_eval, epochs=300, patience=20, fixed_epochs=None):
    torch.manual_seed(0)
    din = sum(D.dims[m] for m in t["inputs"])
    douts = {m: (5 * D.dims[m] if m == "CNV" else D.dims[m]) for m in t["targets"]}
    enc = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(din, 1024), torch.nn.GELU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(1024, 256), torch.nn.GELU()).to(dev)
    dec = torch.nn.ModuleDict({m: torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, d)) for m, d in douts.items()}).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), 3e-4, weight_decay=0.05)

    def fwd(idx):
        h = enc(X(t, idx)); return {m: dec[m](h) for m in t["targets"]}

    def loss(o, idx):
        l = 0
        for m in t["targets"]:
            if m == "CNV": l = l + torch.nn.functional.cross_entropy(o[m].view(-1, 5), D.cnv_class[idx].reshape(-1))
            elif m == "GEN": l = l + torch.nn.functional.binary_cross_entropy_with_logits(o[m], D.x[m][idx], pos_weight=D.gen_pos_weight)
            else: l = l + ((o[m] - D.x[m][idx]) ** 2).mean()
        return l

    best, bad, state, best_ep = 1e9, 0, None, 0
    for ep in range(fixed_epochs or epochs):
        enc.train(); dec.train()
        for b in tr[torch.randperm(len(tr), device=dev)].split(64):
            opt.zero_grad(); loss(fwd(b), b).backward(); opt.step()
        enc.eval(); dec.eval()
        if fixed_epochs:  # refit mode: no validation-based stopping
            state = ({k: v.clone() for k, v in enc.state_dict().items()}, {k: v.clone() for k, v in dec.state_dict().items()}); best_ep = ep + 1
            continue
        with torch.no_grad():
            vl = loss(fwd(va), va).item()
        if vl < best - 1e-4:
            best, bad, best_ep = vl, 0, ep + 1; state = ({k: v.clone() for k, v in enc.state_dict().items()}, {k: v.clone() for k, v in dec.state_dict().items()})
        else:
            bad += 1
            if bad >= patience: break
    enc.load_state_dict(state[0]); dec.load_state_dict(state[1]); enc.eval(); dec.eval()
    with torch.no_grad():
        o = fwd(idx_eval)
    ae.last_best_epoch = best_ep
    return {m: (o[m].view(len(idx_eval), -1, 5).softmax(-1).cpu().numpy() if m == "CNV" else
                torch.sigmoid(o[m]).cpu().numpy() if m == "GEN" else o[m].cpu().numpy()) for m in t["targets"]}


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    refit = "--refit400" in sys.argv
    ev = D.idx[split]
    res = {}
    if refit:
        # hyper-parameters (alpha, k, AE epochs) chosen on VAL with 340-patient fits; then refit on 400
        prev = json.loads((ROOT / "results/baselines_test.json").read_text())
        ae_ep = {}
        for t in TASKS:
            if t["tier"] == 1:
                ae(t, va); ae_ep[t["name"]] = ae.last_best_epoch
        tr = torch.cat([D.idx["train"], D.idx["val"]])
        for t in TASKS:
            r = {"mean": headline(evaluate_preds(mean_baseline(t, ev), D, ev, scal))}
            a_ = prev[t["name"]]["ridge"]["alpha"]; k_ = prev[t["name"]]["knn"]["k"]
            r["ridge"] = headline(evaluate_preds(ridge(t, a_, ev), D, ev, scal)) | {"alpha": a_}
            r["knn"] = headline(evaluate_preds(knn(t, k_, ev), D, ev, scal)) | {"k": k_}
            if t["tier"] == 1:
                r["vanilla_ae"] = headline(evaluate_preds(ae(t, ev, fixed_epochs=ae_ep[t["name"]]), D, ev, scal)) | {"epochs": ae_ep[t["name"]]}
            res[t["name"]] = r; print(t["name"], json.dumps(r), flush=True)
        (ROOT / f"results/baselines_{split}_refit400.json").write_text(json.dumps(res, indent=1))
        sys.exit(0)
    for t in TASKS:
        r = {"mean": headline(evaluate_preds(mean_baseline(t, ev), D, ev, scal))}
        a_best = max([1e1, 1e2, 1e3, 1e4, 1e5], key=lambda a: score_val(t, ridge(t, a, va)))
        r["ridge"] = headline(evaluate_preds(ridge(t, a_best, ev), D, ev, scal)) | {"alpha": a_best}
        k_best = max([5, 10, 20, 40], key=lambda k: score_val(t, knn(t, k, va)))
        r["knn"] = headline(evaluate_preds(knn(t, k_best, ev), D, ev, scal)) | {"k": k_best}
        if t["tier"] == 1:
            r["vanilla_ae"] = headline(evaluate_preds(ae(t, ev), D, ev, scal))
        res[t["name"]] = r
        print(t["name"], json.dumps(r), flush=True)
    (ROOT / f"results/baselines_{split}.json").write_text(json.dumps(res, indent=1))
