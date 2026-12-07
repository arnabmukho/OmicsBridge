"""Architecture benchmark: which deep-learning family predicts one omics from the other three best?

Same data, splits (340 train / 60 val / 94 test), inputs, losses and selection rule for every model:
early stopping on the VAL mean per-gene correlation; TEST is scored once with omicsbridge.evaluate.
No per-model hyper-parameter search (fixed sensible defaults) - this compares families, not tuning.

Families
  ridge        closed-form multi-output ridge (alpha from the VAL-selected baseline) - reference
  krr_rbf      kernel ridge with an RBF kernel (non-linear, non-DL reference)
  mlp          plain MLP encoder-decoder (= vanilla AE baseline)
  resmlp       residual MLP: LayerNorm + pre-activation residual blocks, wide, dropout
  snn          self-normalising net (SELU + AlphaDropout), designed for small-n tabular data
  tabm         TabM-style BatchEnsemble MLP: k=8 weight-sharing members trained jointly, averaged
  moe          mixture of 8 low-rank linear experts with a learned patient-level gate
  stack_resmlp ridge (5-fold cross-fitted on train) + residual MLP learning only the non-linear
               correction (zero-initialised output, so it starts exactly at ridge)
  stack_tabm   same, with a TabM residual learner
Output: results/arch_bench.json, results/arch_bench.md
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
from omicsbridge.cis import build_cis  # noqa: E402
from omicsbridge import ridge_cis  # noqa: E402

D, dev, scal = bl.D, bl.dev, bl.scal
tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
PREV = json.loads((ROOT / "results/baselines_test.json").read_text())
TASK_NAMES = ["GEN+CNV+METH->EXPR", "GEN+CNV+EXPR->METH", "GEN+METH+EXPR->CNV", "CNV+METH+EXPR->GEN"]
if "--quick" in sys.argv: TASK_NAMES = TASK_NAMES[:1]


# ---------------------------------------------------------------- helpers
def Y(m, idx):
    return bl.targets_tensor(m, idx)


def ridge_raw(Xa, Ya, Xq, alpha):
    Xa, Ya, Xq = Xa.double(), Ya.double(), Xq.double(); mu, ym = Xa.mean(0), Ya.mean(0)
    K = (Xa - mu) @ (Xa - mu).T
    M = torch.linalg.solve(K + alpha * torch.eye(len(Xa), device=dev, dtype=torch.float64), Ya - ym)
    return ((Xq - mu) @ (Xa - mu).T @ M + ym).float()


def to_logit(m, raw):
    """ridge raw output -> the network's output space (logits for CNV / GEN)."""
    if m == "CNV":
        p = raw.view(len(raw), -1, 5).clamp(min=1e-3); return (p / p.sum(-1, keepdim=True)).log().reshape(len(raw), -1)
    if m == "GEN":
        return torch.logit(raw.clamp(1e-3, 1 - 1e-3))
    return raw


def ridge_bases(t, alpha):
    """cross-fitted ridge predictions for train (no leakage into residual learning), full fit for val/test."""
    m = t["targets"][0]; Xtr = bl.X(t, tr); Ytr = Y(m, tr)
    base = torch.zeros(len(tr), Ytr.shape[1], device=dev)
    folds = torch.arange(len(tr), device=dev) % 5
    g = torch.Generator(device="cpu").manual_seed(0); folds = folds[torch.randperm(len(tr), generator=g).to(dev)]
    for f in range(5):
        a, b = folds != f, folds == f
        base[b] = ridge_raw(Xtr[a], Ytr[a], Xtr[b], alpha)
    out = {"train": base}
    for k, idx in (("val", va), ("test", te)):
        out[k] = ridge_raw(Xtr, Ytr, bl.X(t, idx), alpha)
    return {k: to_logit(m, v) for k, v in out.items()}


def outputs_to_pred(m, o):
    if m == "CNV": return o.view(len(o), -1, 5).softmax(-1).cpu().numpy()
    if m == "GEN": return torch.sigmoid(o).cpu().numpy()
    return o.cpu().numpy()


def loss_fn(m, o, idx):
    if m == "CNV": return F.cross_entropy(o.view(-1, 5), D.cnv_class[idx].reshape(-1))
    if m == "GEN": return F.binary_cross_entropy_with_logits(o, D.x[m][idx], pos_weight=D.gen_pos_weight)
    return ((o - D.x[m][idx]) ** 2).mean()


# ---------------------------------------------------------------- architectures
class MLP(nn.Module):
    def __init__(s, din, dout, h=1024, z=256):
        super().__init__()
        s.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, z), nn.GELU(),
                            nn.Linear(z, h), nn.GELU(), nn.Linear(h, dout))
    def forward(s, x): return s.f(x)


class ResMLP(nn.Module):
    def __init__(s, din, dout, h=512, blocks=3, p=0.3, zero_out=False):
        super().__init__()
        s.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, h))
        s.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(p), nn.Linear(2 * h, h)) for _ in range(blocks)])
        s.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, dout))
        if zero_out: nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)
    def forward(s, x):
        h = s.inp(x)
        for b in s.blocks: h = h + b(h)
        return s.out(h)


class SNN(nn.Module):
    def __init__(s, din, dout, h=1024, layers=3):
        super().__init__(); L = []; d = din
        for _ in range(layers):
            lin = nn.Linear(d, h); nn.init.kaiming_normal_(lin.weight, nonlinearity="linear"); nn.init.zeros_(lin.bias)
            L += [lin, nn.SELU(), nn.AlphaDropout(0.1)]; d = h
        s.f = nn.Sequential(*L, nn.Linear(h, dout))
    def forward(s, x): return s.f(x)


class BELinear(nn.Module):
    """BatchEnsemble linear: shared W, per-member rank-1 multiplicative adapters r_i, s_i and bias b_i."""
    def __init__(s, din, dout, k):
        super().__init__(); s.lin = nn.Linear(din, dout, bias=False)
        s.r = nn.Parameter(torch.ones(k, din) + 0.1 * torch.randn(k, din).sign() * 0 + torch.randn(k, din) * 0.1)
        s.s = nn.Parameter(torch.ones(k, dout)); s.b = nn.Parameter(torch.zeros(k, dout))
    def forward(s, x):  # x: k,B,din
        return s.lin(x * s.r[:, None]) * s.s[:, None] + s.b[:, None]


class TabM(nn.Module):
    def __init__(s, din, dout, h=512, layers=3, k=8, p=0.3, zero_out=False):
        super().__init__(); s.k = k
        s.drop_in = nn.Dropout(0.2)
        s.layers = nn.ModuleList([BELinear(din if i == 0 else h, h, k) for i in range(layers)])
        s.drop = nn.Dropout(p); s.out = BELinear(h, dout, k)
        if zero_out: nn.init.zeros_(s.out.lin.weight); nn.init.zeros_(s.out.b)
    def forward(s, x):
        h = s.drop_in(x)[None].expand(s.k, -1, -1)
        for l in s.layers: h = s.drop(F.relu(l(h)))
        o = s.out(h)
        return o if s.training else o.mean(0)  # train: every member gets its own loss


class MoE(nn.Module):
    def __init__(s, din, dout, E=8, r=64):
        super().__init__()
        s.gate = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, 128), nn.GELU(), nn.Linear(128, E))
        s.A = nn.Parameter(torch.randn(E, din, r) / din ** 0.5); s.B = nn.Parameter(torch.zeros(E, r, dout))
        s.bias = nn.Parameter(torch.zeros(dout)); s.drop = nn.Dropout(0.2)
    def forward(s, x):
        g = s.gate(x).softmax(-1)                                # B,E
        z = torch.einsum("bd,edr->ber", s.drop(x), s.A)          # B,E,r
        z = z * g[..., None]
        return torch.einsum("ber,ero->bo", z, s.B) + s.bias


class DualAE(nn.Module):
    """Cross-modal dual autoencoder: encoder E_x (inputs) and E_y (target) map into one latent space;
    one decoder D_y. Training: D_y(E_x(x)) (translation) + D_y(E_y(y)) (target reconstruction) +
    ||E_x(x) - E_y(y)||^2 (latent alignment). Test: D_y(E_x(x)). With zero_out it predicts a residual."""
    def __init__(s, din, dout, h=1024, z=256, zero_out=False):
        super().__init__()
        s.ex = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, z))
        s.ey = nn.Sequential(nn.Dropout(0.2), nn.Linear(dout, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, z))
        s.dec = nn.Sequential(nn.GELU(), nn.Linear(z, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, dout))
        if zero_out: nn.init.zeros_(s.dec[4].weight); nn.init.zeros_(s.dec[4].bias)
        s.y_in, s.align = None, None
    def forward(s, x):
        zx = s.ex(x)
        if s.y_in is None:
            return s.dec(zx)
        zy = s.ey(s.y_in); s.align = ((zx - zy) ** 2).mean()
        return s.dec(zy)


class CisTrans(nn.Module):
    """o = trans(x) + per-gene linear cis term + shared non-linear cis network (gene embedding conditioned).
    trans: ResMLP (cis_resmlp), zero-initialised ResMLP on a ridge base (cis_stack), or nothing (cis_ridge)."""
    def __init__(s, din, n_genes, k, c, trans=None, emb=16, h=32):
        super().__init__(); s.trans, s.c = trans, c
        s.W = nn.Parameter(torch.zeros(n_genes, k, c)); s.b = nn.Parameter(torch.zeros(n_genes, c))
        s.emb = nn.Parameter(torch.randn(n_genes, emb) * 0.1)
        s.mlp = nn.Sequential(nn.Linear(k + emb, h), nn.GELU(), nn.Linear(h, c)); nn.init.zeros_(s.mlp[2].weight); nn.init.zeros_(s.mlp[2].bias)
    def forward(s, x, C):
        B, G, _ = C.shape
        cis = torch.einsum("bgk,gkc->bgc", C, s.W) + s.b + s.mlp(torch.cat([C, s.emb[None].expand(B, -1, -1)], -1))
        o = cis.reshape(B, G * s.c)
        return o if s.trans is None else o + s.trans(x)


def make(arch, din, dout, n_genes=0, k=0):
    if arch.startswith("cis"):
        c = dout // n_genes
        trans = {"cis_ridge": None, "cis_stack": ResMLP(din, dout, zero_out=True), "cis_resmlp": ResMLP(din, dout),
                 "cis_dual": DualAE(din, dout, zero_out=True)}[arch]
        return CisTrans(din, n_genes, k, c, trans)

    return {"mlp": lambda: MLP(din, dout), "resmlp": lambda: ResMLP(din, dout), "snn": lambda: SNN(din, dout),
            "tabm": lambda: TabM(din, dout), "moe": lambda: MoE(din, dout),
            "stack_resmlp": lambda: ResMLP(din, dout, zero_out=True),
            "stack_tabm": lambda: TabM(din, dout, zero_out=True), "dual_ae": lambda: DualAE(din, dout),
            "stack_dual": lambda: DualAE(din, dout, zero_out=True)}[arch]()


# ---------------------------------------------------------------- training
def train_nn(arch, t, seed=0, epochs=200, patience=25, lr=None):
    torch.manual_seed(seed); m = t["targets"][0]
    stack = arch.startswith("stack") or arch in ("cis_ridge", "cis_stack", "cis_dual")
    C = build_cis(D, m, t["inputs"]) if arch.startswith("cis") else None
    base = ridge_bases(t, PREV[t["name"]]["ridge"]["alpha"]) if stack else None
    Xs = {"train": bl.X(t, tr), "val": bl.X(t, va), "test": bl.X(t, te)}
    dout = 5 * D.dims[m] if m == "CNV" else D.dims[m]
    net = make(arch, Xs["train"].shape[1], dout, *(C.shape[1:] if C is not None else (0, 0))).to(dev)
    Cs = {"train": C[tr], "val": C[va], "test": C[te]} if C is not None else None
    lr = lr or (3e-4 if arch in ("mlp", "snn") else 1e-3 if arch != "moe" else 3e-4)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    pos = {int(i): j for j, i in enumerate(tr.tolist())}

    def fwd(split, rows=None):
        x = Xs[split] if rows is None else Xs[split][rows]
        o = net(x) if Cs is None else net(x, Cs[split] if rows is None else Cs[split][rows])
        if stack:
            b = base[split] if rows is None else base[split][rows]
            o = o + (b[None] if o.dim() == 3 else b)
        return o

    best, bad, state, best_ep = -1e9, 0, None, 0
    for ep in range(epochs):
        net.train()
        for rows in torch.randperm(len(tr), device=dev).split(32):
            idx = tr[rows]; o = fwd("train", rows)
            if o.dim() == 3: l = sum(loss_fn(m, oi, idx) for oi in o) / len(o)
            else: l = loss_fn(m, o, idx)
            dual = net if isinstance(net, DualAE) else getattr(net, "trans", None)
            if isinstance(dual, DualAE):   # second pass through the target encoder + latent alignment
                dual.y_in = Y(m, idx); o2 = fwd("train", rows); dual.y_in = None
                l = l + 0.5 * loss_fn(m, o2, idx) + dual.align
            opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            sc = bl.score_val(t, {m: outputs_to_pred(m, fwd("val"))})
        if sc > best + 1e-4:
            best, bad, best_ep = sc, 0, ep + 1; state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return {m: outputs_to_pred(m, fwd("test"))}, {m: outputs_to_pred(m, fwd("val"))}, best, best_ep


def blend(p1, p2, w):
    return {m: w * p1[m] + (1 - w) * p2[m] for m in p1}


def krr_rbf(t, idx_q):
    """RBF kernel ridge; gamma = 1/median sq-distance, lambda chosen on VAL."""
    m = t["targets"][0]; Xtr = bl.X(t, tr).double(); Ytr = Y(m, tr).double(); ym = Ytr.mean(0)
    d2 = torch.cdist(Xtr, Xtr) ** 2; g = 1.0 / d2.median()
    K = torch.exp(-g * d2)
    def pred(lam, idx):
        Kq = torch.exp(-g * torch.cdist(bl.X(t, idx).double(), Xtr) ** 2)
        a = torch.linalg.solve(K + lam * torch.eye(len(tr), device=dev, dtype=torch.float64), Ytr - ym)
        return {m: bl.to_pred(m, Kq @ a + ym)}
    lam = max([1e-2, 1e-1, 1, 10], key=lambda l_: bl.score_val(t, pred(l_, va)))
    return pred(lam, idx_q), lam


if __name__ == "__main__":
    ARCHS = ["mlp", "resmlp", "snn", "tabm", "moe", "stack_resmlp", "stack_tabm", "cis_ridge", "cis_stack", "cis_resmlp"]
    if "--archs" in sys.argv: ARCHS = sys.argv[sys.argv.index("--archs") + 1].split(",")
    out_p = ROOT / "results/arch_bench.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name in TASK_NAMES:
        t = next(x for x in TASKS if x["name"] == name); r = res.setdefault(name, {})
        a = PREV[name]["ridge"]["alpha"]
        if "ridge" not in r:
            r["ridge"] = headline(evaluate_preds(bl.ridge(t, a, te), D, te, scal)) | {"val": bl.score_val(t, bl.ridge(t, a, va))}
        if "krr_rbf" not in r:
            p, lam = krr_rbf(t, te); r["krr_rbf"] = headline(evaluate_preds(p, D, te, scal)) | {"lambda": lam, "val": bl.score_val(t, krr_rbf(t, va)[0])}
        rc = ridge_cis.fit_predict(D, t, tr, {"val": (D, va), "test": (D, te)})
        r["ridge_cis (closed form)"] = headline(evaluate_preds(rc["test"], D, te, scal)) | {"val": bl.score_val(t, rc["val"])}
        for arch in ARCHS:
            t0 = time.time()
            p, pv, vs, ep = train_nn(arch, t)
            r[arch] = headline(evaluate_preds(p, D, te, scal)) | {"val": vs, "epoch": ep, "sec": round(time.time() - t0)}
            print(name, arch, json.dumps(r[arch]), flush=True)
            # ridge-family blend: weight chosen on VAL only
            w = max([0, .25, .5, .75, 1], key=lambda w_: bl.score_val(t, blend(rc["val"], pv, w_)))
            r[f"blend ridge_cis+{arch}"] = headline(evaluate_preds(blend(rc["test"], p, w), D, te, scal)) | {
                "val": bl.score_val(t, blend(rc["val"], pv, w)), "w_ridge": w}
            out_p.write_text(json.dumps(res, indent=1))
        out_p.write_text(json.dumps(res, indent=1))
    # markdown table: VAL selection score + TEST headline per task
    lines = ["# Architecture benchmark (train 340 / select on val 60 / test 94)", ""]
    for name, r in res.items():
        keys = [k for k in next(iter(r.values())) if k not in ("val", "epoch", "sec", "lambda", "alpha", "k", "w_ridge") and "patient" not in k]
        lines += [f"## {name}", "", "| model | val score | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
        for a_, h in sorted(r.items(), key=lambda kv: -kv[1].get("val", 0)):
            lines.append(f"| {a_} | {h.get('val', float('nan')):.3f} | " + " | ".join(f"{h.get(k, float('nan')):.3f}" for k in keys) + " |")
        lines.append("")
    (ROOT / "results/arch_bench.md").write_text("\n".join(lines))
    print("\n".join(lines))
