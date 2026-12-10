"""Graph-based deep-learning baseline: GraphOmics-GNN, a patient-similarity graph neural network for cross-omics
translation, on the identical split and protocol as every other baseline (all 50 tasks).

Graph     : one node per patient (all 494: train, val and test; transductive like MOGONET). Edges = symmetric
            k-nearest neighbours by cosine similarity of the task's INPUT omics only (model space, each input block
            L2-normalised per patient so no block dominates). Target omics never enter the graph or the features.
            Normalised adjacency A_hat = D^-1/2 (A + I) D^-1/2.
Model     : input dropout 0.2 -> Linear(d_in, 512) -> 2 GraphSAGE-style layers
            h <- h + Dropout(GELU(LayerNorm(W_self h + W_nbr A_hat h)))  -> per-target heads
            (EXPR/METH regression, CNV 5-class logits, GEN logits), same losses as the vanilla AE baseline
            (MSE, cross-entropy, BCE with prevalence pos_weight). AdamW 1e-3, weight decay 0.05, full batch.
Selection : k in {10, 20} and the epoch (every 5, up to 300) chosen on VALIDATION (340 train labels) with the
            same per-gene criterion as the other baselines (07_baselines.score_val).
Refit     : labels of all 400 development patients, chosen k / epochs; TEST (94) scored once with
            omicsbridge.evaluate (native space). Test labels are never used.
Outputs   : results/gnn_val.json, results/gnn_test_refit400.json  (merged by scripts/11_benchmark_table.py)
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("bl", ROOT / "scripts/07_baselines.py")
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline  # noqa: E402

D, dev, scal = bl.D, bl.dev, bl.scal
N = len(D.patients)
ALL = torch.arange(N, device=dev)


def graph(t, k):
    X = torch.cat([F.normalize(D.x[m], dim=1) for m in t["inputs"]], 1)
    X = F.normalize(X - X.mean(0), dim=1)
    S = X @ X.T
    S.fill_diagonal_(-2)
    nb = S.topk(k, dim=1).indices
    A = torch.zeros(N, N, device=dev)
    A.scatter_(1, nb, 1.0)
    A = ((A + A.T) > 0).float() + torch.eye(N, device=dev)
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]


class GNN(nn.Module):
    def __init__(self, din, douts, h=512, layers=2, p=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, h), nn.GELU())
        self.self_ = nn.ModuleList(nn.Linear(h, h) for _ in range(layers))
        self.nbr = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        self.drop = nn.Dropout(p)
        self.heads = nn.ModuleDict({m: nn.Linear(h, d) for m, d in douts.items()})

    def forward(self, x, A):
        h = self.inp(x)
        for s, n, ln in zip(self.self_, self.nbr, self.ln):
            h = h + self.drop(F.gelu(ln(s(h) + n(A @ h))))
        return {m: hd(h) for m, hd in self.heads.items()}


def loss_fn(o, t, idx):
    l = 0
    for m in t["targets"]:
        if m == "CNV":
            l = l + F.cross_entropy(o[m][idx].view(-1, 5), D.cnv_class[idx].reshape(-1))
        elif m == "GEN":
            l = l + F.binary_cross_entropy_with_logits(o[m][idx], D.x[m][idx], pos_weight=D.gen_pos_weight)
        else:
            l = l + ((o[m][idx] - D.x[m][idx]) ** 2).mean()
    return l


def to_pred(o, t, idx):
    return {m: (o[m][idx].view(len(idx), -1, 5).softmax(-1).cpu().numpy() if m == "CNV" else
                torch.sigmoid(o[m][idx]).cpu().numpy() if m == "GEN" else o[m][idx].cpu().numpy()) for m in t["targets"]}


def train(t, k, lab_idx, epochs, eval_every=None, seed=0):
    torch.manual_seed(seed)
    A = graph(t, k)
    x = torch.cat([D.x[m] for m in t["inputs"]], 1)
    douts = {m: (5 * D.dims[m] if m == "CNV" else D.dims[m]) for m in t["targets"]}
    model = GNN(x.shape[1], douts).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(); loss_fn(model(x, A), t, lab_idx).backward(); opt.step()
        if eval_every and ep % eval_every == 0:
            model.eval()
            with torch.no_grad():
                hist.append((ep, bl.score_val(t, to_pred(model(x, A), t, D.idx["val"]))))
    model.eval()
    with torch.no_grad():
        o = model(x, A)
    return o, hist


if __name__ == "__main__":
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    dev_idx = torch.cat([tr, va])
    sel, res = {}, {}
    for t in TASKS:
        t0 = time.time(); best = (-9, None, None)
        for k in (10, 20):
            _, h = train(t, k, tr, 300, eval_every=5)
            ep, sc = max(h, key=lambda z: z[1])
            if sc > best[0]:
                best = (sc, k, ep)
        sc, k, ep = best
        sel[t["name"]] = {"k": k, "epochs": ep, "val_score": sc}
        o, _ = train(t, k, dev_idx, ep)                                   # refit on 400, test scored once
        res[t["name"]] = headline(evaluate_preds(to_pred(o, t, te), D, te, scal)) | {"k": k, "epochs": ep}
        print(t["name"], f"k={k} ep={ep} val={sc:.4f}", json.dumps({a: round(b, 3) for a, b in res[t["name"]].items() if isinstance(b, float)}),
              f"{time.time() - t0:.0f}s", flush=True)
    (ROOT / "results/gnn_val.json").write_text(json.dumps(sel, indent=1))
    (ROOT / "results/gnn_test_refit400.json").write_text(json.dumps(res, indent=1))
