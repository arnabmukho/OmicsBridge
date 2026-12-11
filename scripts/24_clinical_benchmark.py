"""Step 24: clinical-endpoint benchmark (test AUROC): OmicsBridge embedding vs MOGONET, TMO-Net and VAE embeddings,
and classical classifiers on raw omics. One endpoint definition and one patient set for every method.

Endpoints (data/processed/clinical.csv, from GDC BCR XML; scripts/09): HPV status by p16 IHC, nodal N+ (N1-3 vs N0),
any new tumour event, death within 2 years (patients censored before 730 days excluded).
Training patients = the 400 development patients with a known endpoint; test = the 94 test patients with one.

Feature sets / models
  OmicsBridge embedding  + L2 logistic regression     (artifacts/embeddings_final.parquet)
  TMO-Net embedding      + L2 logistic regression     (joint PoE mean of the 4 omics, model from scripts/22, refit 400)
  VAE embedding          + L2 logistic regression     4-omics self-reconstruction VAE (latent 64; epochs chosen on
                                                      validation reconstruction loss, refit on 400; posterior mean)
  PCA-50 raw omics       + L2 logistic regression / random forest / RBF-SVM
  MOGONET                authors' GCN + VCDN (scripts/17 run(); adj_parameter and epochs chosen on validation)
Classifier hyper-parameters by 5-fold cross-validation inside the training patients (AUROC); PCA and scalers fitted
on training patients only. 95% CI: 1000 patient bootstraps; paired bootstrap p vs the OmicsBridge embedding.
Outputs: results/bench/clinical_benchmark.csv|md, figures/bench/10_clinical_auroc.png, 11_clinical_rank.png
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from omicsbridge.data import OmicsData  # noqa: E402
from omicsbridge.plotstyle import plt, INK, INK2, SLOTS, style_ax  # noqa: E402

OUT = ROOT / "results/bench"; FIG = ROOT / "figures/bench"; OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
MODS = ("GEN", "CNV", "METH", "EXPR")
D = OmicsData("cuda"); S = D.splits; pats = D.patients; pos = {p: i for i, p in enumerate(pats)}
FEAT_COL = {"OmicsBridge embedding + LR": SLOTS[0], "TMO-Net embedding + LR": SLOTS[4], "VAE embedding + LR": SLOTS[6],
            "PCA-50 + LR": SLOTS[1], "PCA-50 + random forest": SLOTS[1], "PCA-50 + RBF-SVM": SLOTS[1], "MOGONET": SLOTS[5]}
FEAT_MK = {"PCA-50 + LR": "s", "PCA-50 + random forest": "X", "PCA-50 + RBF-SVM": "P"}


def endpoints():
    clin = pd.read_csv(ROOT / "data/processed/clinical.csv", index_col=0)
    e = pd.DataFrame(index=clin.index)
    e["hpv_p16"] = clin.hpv_p16.map({"Positive": 1.0, "Negative": 0.0})
    e["nodal_N+"] = clin.pathologic_N.map(lambda s: np.nan if not isinstance(s, str) or s.startswith("NX") else float(not s.startswith("N0")))
    e["new_tumor_event"] = clin.nte_any.astype(str).map({"True": 1.0, "False": 0.0})
    dd = pd.to_numeric(clin.days_to_death, errors="coerce"); fu = pd.to_numeric(clin.days_to_last_followup, errors="coerce")
    e["death_2y"] = np.where(dd <= 730, 1.0, np.where(fu >= 730, 0.0, np.nan))
    return e


# ------------------------------------------------------------------ embeddings
def vae_embedding(latent=64, max_ep=300):
    X = torch.cat([D.x[m] for m in MODS], 1); dims = [D.dims[m] for m in MODS]

    class VAE(nn.Module):
        def __init__(s):
            super().__init__()
            s.enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], 1024), nn.GELU()); s.mu = nn.Linear(1024, latent); s.lv = nn.Linear(1024, latent)
            s.dec = nn.Sequential(nn.Linear(latent, 1024), nn.GELU(), nn.Linear(1024, X.shape[1]))

        def forward(s, x):
            h = s.enc(x); mu, lv = s.mu(h), s.lv(h).clamp(-8, 8)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if s.training else mu
            return s.dec(z), mu, lv

    def loss(net, idx):
        r, mu, lv = net(X[idx]); rec = 0; j = 0
        for d in dims: rec = rec + ((r[:, j:j + d] - X[idx][:, j:j + d]) ** 2).mean(); j += d  # each omics weighted equally
        return rec + 1e-3 * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()

    def fit(tr, epochs, va=None):
        torch.manual_seed(0); net = VAE().cuda(); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05); best = (9e9, 0)
        for ep in range(1, epochs + 1):
            net.train()
            for b in tr[torch.randperm(len(tr), device="cuda")].split(64):
                opt.zero_grad(); loss(net, b).backward(); opt.step()
            if va is not None and ep % 5 == 0:
                net.eval()
                with torch.no_grad(): vl = loss(net, va).item()
                if vl < best[0]: best = (vl, ep)
                elif ep - best[1] >= 40: break
        net.eval(); return net, best[1]
    _, ep = fit(D.idx["train"], max_ep, D.idx["val"])
    net, _ = fit(torch.cat([D.idx["train"], D.idx["val"]]), ep)
    with torch.no_grad():
        mu = net(X)[1].cpu().numpy()
    print("VAE embedding epochs", ep, flush=True)
    return pd.DataFrame(mu, index=pats)


def tmonet_embedding():
    s = importlib.util.spec_from_file_location("tm", ROOT / "scripts/16_tmonet_baseline.py"); tm = importlib.util.module_from_spec(s); s.loader.exec_module(tm)
    f = ROOT / "artifacts/bench_preds/tmonet_refit400.pt"
    model = tm.build(); model.load_state_dict(torch.load(f, map_location="cuda")); model.eval()
    with torch.no_grad():
        e = model.get_embedding([tm.D.x[m] for m in MODS], len(pats), {m: i for i, m in enumerate(MODS)}).cpu().numpy()
    return pd.DataFrame(e, index=tm.D.patients)


def boot(yt, p, rng, n=1000):
    return [roc_auc_score(yt[b], p[b]) for b in (rng.integers(0, len(yt), len(yt)) for _ in range(n)) if len(set(yt[b])) > 1]


if __name__ == "__main__":
    ends = endpoints()
    feats = {"OmicsBridge embedding + LR": pd.read_parquet(ROOT / "artifacts/embeddings_final.parquet").reindex(pats),
             "TMO-Net embedding + LR": tmonet_embedding(), "VAE embedding + LR": vae_embedding()}
    raw = pd.DataFrame(np.concatenate([D.x[m].cpu().numpy() for m in MODS], 1), index=pats)
    s_ = importlib.util.spec_from_file_location("mg", ROOT / "scripts/17_mogonet_baseline.py"); mg = importlib.util.module_from_spec(s_); s_.loader.exec_module(mg)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows, probs = [], {}
    for ep in ends.columns:
        y = ends[ep].dropna(); y = y[y.index.isin(pos)]
        dev = [p for p in S["train"] + S["val"] if p in y.index]; te = [p for p in S["test"] if p in y.index]
        if len(set(y.loc[te])) < 2: continue
        yt = y.loc[te].to_numpy(); ytr = y.loc[dev].to_numpy()
        pca = make_pipeline(StandardScaler(), PCA(50, random_state=0)).fit(raw.loc[dev]); R = pd.DataFrame(pca.transform(raw), index=pats)
        models = {k: (F, make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=cv, scoring="roc_auc", max_iter=5000))) for k, F in feats.items()}
        models["PCA-50 + LR"] = (R, make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=cv, scoring="roc_auc", max_iter=5000)))
        models["PCA-50 + random forest"] = (R, GridSearchCV(RandomForestClassifier(500, class_weight="balanced", random_state=0, n_jobs=-1),
                                                            {"min_samples_leaf": [1, 5, 10], "max_features": ["sqrt", 0.3]}, scoring="roc_auc", cv=cv))
        models["PCA-50 + RBF-SVM"] = (R, GridSearchCV(make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=0)),
                                                      {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]}, scoring="roc_auc", cv=cv))
        for name, (F, clf) in models.items():
            clf.fit(F.loc[dev], ytr); probs[(ep, name)] = clf.predict_proba(F.loc[te])[:, 1]
        # MOGONET: validation selection (train -> val) then refit on dev (authors' code via scripts/17)
        trn = [p for p in S["train"] if p in y.index]; va = [p for p in S["val"] if p in y.index]; best = (-1, None, None)
        if len(set(y.loc[va])) > 1:
            for adj in (2, 10):
                for e_, pv in mg.run(trn, va, y, adj, list(range(50, 2501, 50))).items():
                    a = roc_auc_score(y.loc[va].to_numpy(), pv)
                    if a > best[0]: best = (a, adj, e_)
            probs[(ep, "MOGONET")] = mg.run(dev, te, y, best[1], [best[2]])[best[2]]
        rng = np.random.default_rng(0); idxs = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
        idxs = [b for b in idxs if len(set(yt[b])) > 1]
        ref = np.array([roc_auc_score(yt[b], probs[(ep, "OmicsBridge embedding + LR")][b]) for b in idxs])
        for name in [k for (e2, k) in probs if e2 == ep]:
            p = probs[(ep, name)]; bs = np.array([roc_auc_score(yt[b], p[b]) for b in idxs])
            rows.append({"endpoint": ep, "method": name, "n_train": len(dev), "n_test": len(te), "pos_rate_test": float(yt.mean()),
                         "test_auroc": roc_auc_score(yt, p), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                         "p_vs_omicsbridge": float(np.mean(ref - bs <= 0)) if name != "OmicsBridge embedding + LR" else np.nan})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "clinical_benchmark.csv", index=False)
    piv = res.pivot(index="method", columns="endpoint", values="test_auroc"); piv["mean AUROC"] = piv.mean(1); piv = piv.sort_values("mean AUROC", ascending=False)
    md = ["# Clinical endpoints: test AUROC (n_test per endpoint in clinical_benchmark.csv)", "",
          "All methods trained on the 400 development patients with a known endpoint; 95% CIs and paired p-values "
          "(share of 1000 patient bootstraps in which the OmicsBridge embedding is not better) are in clinical_benchmark.csv.", "",
          piv.round(3).to_markdown(), ""]
    (OUT / "clinical_benchmark.md").write_text("\n".join(md)); print("\n".join(md))

    eps = list(res.endpoint.unique()); meth = list(piv.index)
    fig, axes = plt.subplots(1, len(eps), figsize=(3.4 * len(eps), 3.6), sharey=True)
    for ax, ep in zip(np.atleast_1d(axes), eps):
        s = res[res.endpoint == ep].set_index("method").reindex(meth[::-1]); y = np.arange(len(s))
        for yi, (m, r) in zip(y, s.iterrows()):
            if not np.isfinite(r.test_auroc): continue
            ax.hlines(yi, r.ci_low, r.ci_high, color=FEAT_COL[m], lw=2, alpha=0.6)
            ax.scatter(r.test_auroc, yi, s=40, color=FEAT_COL[m], marker=FEAT_MK.get(m, "o"), edgecolors="white", linewidths=1, zorder=3)
        ax.axvline(0.5, color=INK2, lw=0.8, ls="--"); ax.set_yticks(y, s.index, fontsize=7); style_ax(ax)
        n = int(s.n_test.dropna().iloc[0]); ax.set_title(f"{ep} (test n = {n})", fontsize=8); ax.set_xlim(0.15, 1.02)
    fig.supxlabel("Test AUROC with 95% bootstrap CI", fontsize=8)
    fig.suptitle("Clinical endpoints from multi-omics representations (dashed line: chance)", x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "10_clinical_auroc.png"); plt.close(fig)

    rk = res.assign(rank=res.groupby("endpoint").test_auroc.rank(ascending=False)).groupby("method")["rank"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 2.8)); y = np.arange(len(rk))[::-1]
    ax.scatter(rk.values, y, s=50, c=[FEAT_COL[m] for m in rk.index], edgecolors="white", zorder=3)
    for yi, (m, v) in zip(y, rk.items()): ax.text(v + 0.1, yi, f"{m}  {v:.2f}", va="center", fontsize=7)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); style_ax(ax); ax.set_xlim(0.5, len(rk) + 3.5)
    ax.set_xlabel(f"Average rank of test AUROC over {len(eps)} endpoints (1 = best)")
    ax.set_title("Clinical endpoints: average rank", loc="left"); fig.savefig(FIG / "11_clinical_rank.png"); plt.close(fig)
