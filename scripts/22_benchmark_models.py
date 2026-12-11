"""Step 22: test-set predictions of OmicsBridge and every comparison model, all 50 tasks, saved for paired statistics.

Protocol (identical for every model): hyper-parameters / epochs chosen on VALIDATION with 340-patient fits, then the
model is refitted on all 400 development patients and the 94 TEST patients are predicted once. Predictions are saved
in model space (artifacts/bench_preds/<model>.npz; EXPR/METH z-scores float16, GEN probabilities float16, CNV
5-class probabilities as uint8/255) and scored by scripts/23_benchmark_stats.py.

Usage: python scripts/22_benchmark_models.py <model> [<model> ...]
Models
  omicsbridge   final OmicsBridge (artifacts/final_spec.json: 10-network +cis ensemble blended with RidgeCis, refit 400)
  ob_net        ablation: the network ensemble alone (no RidgeCis blend)
  ob_tf, ob_mae ablation: 5 transformer (+cis) seeds alone / 5 multi-AE (+cis) seeds alone
  ob_ridgecis   ablation: RidgeCis alone
  mean          training-cohort mean (floor)
  ridge         multi-output kernel ridge, alpha from results/baselines_test.json (chosen on validation)
  knn           k nearest neighbours (cosine), k from results/baselines_test.json
  pls           PLS regression (NIPALS, sklearn); number of components in {2,5,10,20,40,80,120} chosen on validation
  rf            random forest on PCA-100 inputs -> PCA-32 targets (one-hot for CNV) and back; min_samples_leaf {3, 10}
                x max_features {0.1, 0.33} chosen on validation (200 trees; multi-output forests scale with outputs x features)
  vanilla_ae    bottleneck autoencoder translator (inputs -> 1024 -> 256 -> 1024 -> targets), scripts/07 architecture
  dae           denoising autoencoder: same architecture, inputs corrupted during training (25% masking + N(0, 0.5))
  mlp           MLP without bottleneck (inputs -> 1024 -> 1024 -> targets)
  vae           variational autoencoder translator (inputs -> 1024 -> mu/logvar 128 -> 1024 -> targets, + beta*KL;
                beta in {1e-3, 1e-2} chosen on validation; prediction from the posterior mean)
  tmonet        TMO-Net (authors' code, scripts/16), lr/epochs from results/tmonet_val.json
  gnn           patient-graph GNN (scripts/20), k/epochs from results/gnn_val.json
Deep baselines (ae/dae/mlp/vae): AdamW 3e-4, wd 0.05, batch 64, losses MSE / BCE (prevalence pos_weight) / CE;
epoch chosen every 5 epochs (max 300, patience 40) by the validation criterion of scripts/07 (score_val).
"""
import importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m


bl = _mod("bl", "07_baselines.py")
from omicsbridge.tasks import TASKS  # noqa: E402

D, dev = bl.D, bl.dev
TR, VA, TE = D.idx["train"], D.idx["val"], D.idx["test"]
DEV = torch.cat([TR, VA])
PRED = ROOT / "artifacts/bench_preds"; PRED.mkdir(parents=True, exist_ok=True)
HP = ROOT / "results/bench"; HP.mkdir(parents=True, exist_ok=True)
BASE = json.loads((ROOT / "results/baselines_test.json").read_text())


def save(model, preds, hp=None):
    z = {}
    for tn, d in preds.items():
        for m, a in d.items():
            z[f"{tn}|{m}"] = np.round(np.asarray(a) * 255).astype(np.uint8) if m == "CNV" else np.asarray(a, np.float16)
    np.savez_compressed(PRED / f"{model}.npz", **z)
    if hp is not None:
        (HP / f"hparams_{model}.json").write_text(json.dumps(hp, indent=1, default=float))
    print(f"[saved] {model}: {len(preds)} tasks", flush=True)


# ---------------------------------------------------------------- OmicsBridge (final + ablations)
def omicsbridge(which):
    from omicsbridge import ensemble as ENS, ridge_cis
    from omicsbridge.predict import load
    spec = ENS.final_spec(); runs = spec["runs"]
    _, Dob = load(runs[0]); coh = {"test": (Dob, Dob.idx["test"])}
    if which == "ob_ridgecis":
        dev_idx = torch.cat([Dob.idx["train"], Dob.idx["val"]])
        return {t["name"]: ridge_cis.fit_predict(Dob, t, dev_idx, coh)["test"] for t in TASKS}, {"fit": "train+val 400"}
    sub = {"omicsbridge": runs, "ob_net": runs, "ob_tf": [r for r in runs if r.startswith("r1")], "ob_mae": [r for r in runs if r.startswith("r3")]}[which]
    p = ENS.predict_all(TASKS, coh, runs=sub, blend=(which == "omicsbridge"))
    return {tn: d for (tn, _), d in p.items()}, {"runs": sub, "ridge_blend": spec.get("ridge_blend") if which == "omicsbridge" else None}


# ---------------------------------------------------------------- classical
def classical(which):
    bl.tr = DEV  # refit on 400 (bl.ridge / bl.knn / bl.mean_baseline read the module-level training index)
    out, hp = {}, {}
    for t in TASKS:
        if which == "mean": out[t["name"]] = bl.mean_baseline(t, TE)
        elif which == "ridge":
            a = BASE[t["name"]]["ridge"]["alpha"]; out[t["name"]] = bl.ridge(t, a, TE); hp[t["name"]] = {"alpha": a}
        elif which == "knn":
            k = BASE[t["name"]]["knn"]["k"]; out[t["name"]] = bl.knn(t, k, TE); hp[t["name"]] = {"k": k}
    bl.tr = TR
    return out, hp


def _np(x): return x.detach().cpu().numpy().astype(np.float64)


def _Y(t, idx):
    return {m: _np(bl.targets_tensor(m, idx)) for m in t["targets"]}


def pls(_):
    from sklearn.cross_decomposition import PLSRegression
    KS = (2, 5, 10, 20, 40, 80, 120); out, hp = {}, {}

    def fit(idx, kmax):
        Xa = _np(bl.X(t, idx)); Ya = np.concatenate(list(_Y(t, idx).values()), 1)
        return PLSRegression(kmax, scale=False, max_iter=1000).fit(Xa, Ya)

    def pred(p, idx, k):
        Xq = _np(bl.X(t, idx)) - p._x_mean
        Yh = Xq @ p.x_rotations_[:, :k] @ p.y_loadings_[:, :k].T + p._y_mean
        res, j = {}, 0
        for m in t["targets"]:
            d = 5 * D.dims[m] if m == "CNV" else D.dims[m]; res[m] = bl.to_pred(m, torch.tensor(Yh[:, j:j + d])); j += d
        return res
    for t in TASKS:
        t0 = time.time(); p = fit(TR, max(KS))
        sc = {k: bl.score_val(t, pred(p, VA, k)) for k in KS}; k = max(sc, key=sc.get)
        out[t["name"]] = pred(fit(DEV, k), TE, k); hp[t["name"]] = {"n_components": k, "val": sc}
        print(t["name"], "pls k =", k, f"{time.time() - t0:.0f}s", flush=True)
    return out, hp


def rf(_):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestRegressor
    GRID_ = [(3, 0.1), (10, 0.1), (3, 0.33), (10, 0.33)]; out, hp = {}, {}; nj = int(os.environ.get("NCPUS", "8"))

    def fit_pred(tr_idx, q_idx, leaf, mf):
        Xa, Xq = _np(bl.X(t, tr_idx)), _np(bl.X(t, q_idx))
        px = PCA(min(100, len(tr_idx) - 1), random_state=0).fit(Xa)
        Ya = _Y(t, tr_idx); pys = {m: PCA(min(32, len(tr_idx) - 1), random_state=0).fit(y) for m, y in Ya.items()}
        Z = np.concatenate([pys[m].transform(Ya[m]) for m in t["targets"]], 1)
        f = RandomForestRegressor(200, min_samples_leaf=leaf, max_features=mf, n_jobs=nj, random_state=0).fit(px.transform(Xa), Z)
        Zq = f.predict(px.transform(Xq)); res, j = {}, 0
        for m in t["targets"]:
            k = pys[m].n_components_; res[m] = bl.to_pred(m, torch.tensor(pys[m].inverse_transform(Zq[:, j:j + k]))); j += k
        return res
    for t in TASKS:
        t0 = time.time()
        sc = {g: bl.score_val(t, fit_pred(TR, VA, *g)) for g in GRID_}; g = max(sc, key=sc.get)
        out[t["name"]] = fit_pred(DEV, TE, *g); hp[t["name"]] = {"min_samples_leaf": g[0], "max_features": g[1], "val": {str(k): v for k, v in sc.items()}}
        print(t["name"], "rf", g, f"{time.time() - t0:.0f}s", flush=True)
    return out, hp


# ---------------------------------------------------------------- deep learning baselines
class Translator(nn.Module):
    def __init__(self, kind, din, douts, beta=0.0):
        super().__init__()
        self.kind, self.beta = kind, beta
        if kind in ("vanilla_ae", "dae"):
            self.enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, 256), nn.GELU()); h = 256
            self.dec = nn.ModuleDict({m: nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, d)) for m, d in douts.items()})
        elif kind == "mlp":
            self.enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, 1024), nn.GELU(), nn.Dropout(0.3))
            self.dec = nn.ModuleDict({m: nn.Linear(1024, d) for m, d in douts.items()})
        elif kind == "vae":
            self.enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(din, 1024), nn.GELU(), nn.Dropout(0.3)); h = 128
            self.mu, self.lv = nn.Linear(1024, h), nn.Linear(1024, h)
            self.dec = nn.ModuleDict({m: nn.Sequential(nn.Linear(h, 1024), nn.GELU(), nn.Linear(1024, d)) for m, d in douts.items()})

    def forward(self, x):
        if self.kind == "dae" and self.training:
            x = x * (torch.rand_like(x) > 0.25) + 0.5 * torch.randn_like(x)
        h = self.enc(x); self.kl = 0.0
        if self.kind == "vae":
            mu, lv = self.mu(h), self.lv(h).clamp(-8, 8)
            h = mu + torch.randn_like(mu) * (0.5 * lv).exp() if self.training else mu
            self.kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
        return {m: d(h) for m, d in self.dec.items()}


def _loss(o, t, idx):
    l = 0
    for m in t["targets"]:
        if m == "CNV": l = l + F.cross_entropy(o[m].view(-1, 5), D.cnv_class[idx].reshape(-1))
        elif m == "GEN": l = l + F.binary_cross_entropy_with_logits(o[m], D.x[m][idx], pos_weight=D.gen_pos_weight)
        else: l = l + ((o[m] - D.x[m][idx]) ** 2).mean()
    return l


def _out(o, t):
    return {m: (o[m].view(len(o[m]), -1, 5).softmax(-1).cpu().numpy() if m == "CNV" else
                torch.sigmoid(o[m]).cpu().numpy() if m == "GEN" else o[m].float().cpu().numpy()) for m in t["targets"]}


def train_deep(kind, t, tr_idx, epochs, beta=0.0, eval_every=None, patience=40, seed=0):
    torch.manual_seed(seed)
    din = sum(D.dims[m] for m in t["inputs"]); douts = {m: (5 * D.dims[m] if m == "CNV" else D.dims[m]) for m in t["targets"]}
    net = Translator(kind, din, douts, beta).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    hist, best = [], (-9, 0)
    for ep in range(1, epochs + 1):
        net.train()
        for b in tr_idx[torch.randperm(len(tr_idx), device=dev)].split(64):
            opt.zero_grad(); o = net(bl.X(t, b)); (_loss(o, t, b) + beta * net.kl).backward(); opt.step()
        if eval_every and ep % eval_every == 0:
            net.eval()
            with torch.no_grad():
                s = bl.score_val(t, _out(net(bl.X(t, VA)), t))
            hist.append((ep, s))
            if s > best[0]: best = (s, ep)
            elif ep - best[1] >= patience: break
    net.eval()
    return net, hist, best


def deep(kind):
    betas = (1e-3, 1e-2) if kind == "vae" else (0.0,)
    out, hp = {}, {}
    for t in TASKS:
        t0 = time.time(); cand = []
        for b in betas:
            _, h, (s, ep) = train_deep(kind, t, TR, 300, b, eval_every=5); cand.append((s, ep, b, h))
        s, ep, b, h = max(cand, key=lambda c: c[0])
        net, _, _ = train_deep(kind, t, DEV, ep, b)
        with torch.no_grad():
            out[t["name"]] = _out(net(bl.X(t, TE)), t)
        hp[t["name"]] = {"epochs": ep, "beta": b, "val": s, "curve": h}
        print(t["name"], kind, f"ep={ep} beta={b} val={s:.4f} {time.time() - t0:.0f}s", flush=True)
        del net; torch.cuda.empty_cache()
    return out, hp


# ---------------------------------------------------------------- published multi-omics deep models
def tmonet(_):
    tm = _mod("tm", "16_tmonet_baseline.py")
    ch = json.loads((ROOT / "results/tmonet_val.json").read_text())["chosen"]
    model, _ = tm.train(DEV, float(ch["lr"]), int(ch["epochs"]))
    torch.save(model.state_dict(), ROOT / "artifacts/bench_preds/tmonet_refit400.pt")
    return {t["name"]: tm.predict(model, t, TE) for t in TASKS}, ch


def gnn(_):
    g = _mod("gn", "20_gnn_baseline.py")
    sel = json.loads((ROOT / "results/gnn_val.json").read_text()); out = {}
    for t in TASKS:
        o, _ = g.train(t, sel[t["name"]]["k"], DEV, sel[t["name"]]["epochs"]); out[t["name"]] = g.to_pred(o, t, TE)
    return out, sel


RUN = {"omicsbridge": omicsbridge, "ob_net": omicsbridge, "ob_tf": omicsbridge, "ob_mae": omicsbridge, "ob_ridgecis": omicsbridge,
       "mean": classical, "ridge": classical, "knn": classical, "pls": pls, "rf": rf,
       "vanilla_ae": deep, "dae": deep, "mlp": deep, "vae": deep, "tmonet": tmonet, "gnn": gnn}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        t0 = time.time(); print(f"=== {name}", flush=True)
        preds, hp = RUN[name](name)
        save(name, preds, hp); print(f"=== {name} done in {time.time() - t0:.0f}s", flush=True)
