"""Step 25: external check for overfitting - OmicsBridge vs baselines, zero-shot on CPTAC-HNSC (108 patients).

Every model is trained on the 400 TCGA development patients only (the same fits as scripts/22) and applied
unchanged to CPTAC, which played no part in any design or selection decision. If OmicsBridge's TCGA-test lead
came from tuning to TCGA, it should shrink or vanish here.

Models: OmicsBridge final (artifacts/final_spec.json), RidgeCis, ridge (alpha from validation), kNN (k from
validation), TMO-Net (refit-400 weights from scripts/22). Evaluation: omicsbridge.evaluate on all 108 patients;
paired gene-level Wilcoxon (OmicsBridge vs each model) per task and target block.
Outputs: results/bench/cptac_baselines_long.csv, results/bench/cptac_baselines.md, figures/bench/12_cptac_vs_tcga.png
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.tasks import TASKS  # noqa: E402
from omicsbridge.model import MODS  # noqa: E402
from omicsbridge import ensemble as ENS, ridge_cis  # noqa: E402
from omicsbridge.predict import load  # noqa: E402
from omicsbridge.evaluate import evaluate_preds, headline  # noqa: E402
from omicsbridge.plotstyle import plt, MODELS, INK2, label, style_ax  # noqa: E402

dev = "cuda"
OUT = ROOT / "results/bench"; FIG = ROOT / "figures/bench"
scal = dict(np.load(ROOT / "artifacts/scalers.npz"))
PLOT_ONLY = "--plot-only" in sys.argv
if not PLOT_ONLY:
    spec = ENS.final_spec(); _, D = load(spec["runs"][0])
BASE = json.loads((ROOT / "results/baselines_test.json").read_text())
GENE = {"EXPR": ("EXPR", "native_tpm", "_gene_r"), "METH_promoter": ("METH_promoter", "native_beta", "_gene_r"),
        "METH_body": ("METH_body", "native_beta", "_gene_r"), "CNV": ("CNV", "native_state", "_gene_rho"), "GEN": ("GEN", "native_binary", "_auroc")}


class CptacData:
    """Same interface as OmicsData (copied from scripts/10, which runs its whole pipeline on import)."""
    proc_dir = "data/processed_cptac"

    def __init__(self):
        z = np.load(ROOT / "data/processed_cptac/model_space.npz")
        self.cfg, self.n_prom, self.patients = D.cfg, D.n_prom, list(z["patients"])
        cnv = z["CNV"]
        self.x = {"GEN": torch.tensor(z["GEN"], device=dev), "CNV": torch.tensor(cnv / 2.0, device=dev),
                  "METH": torch.tensor(np.concatenate([z["METH_promoter"], z["METH_body"]], 1), device=dev),
                  "EXPR": torch.tensor(z["EXPR"], device=dev)}
        self.cnv_class = torch.tensor(cnv + 2, device=dev, dtype=torch.long)
        self.dims, self.gen_pos_weight, self.cnv_class_w = D.dims, D.gen_pos_weight, D.cnv_class_w
        self.idx = {"all": torch.arange(len(self.patients), device=dev)}

    def batch(self, idx):
        return {m: self.x[m][idx] for m in MODS} | {f"cis_{t}": v[idx] for t, v in (getattr(self, "cis", None) or {}).items()}


def knn(t, k, Dq, q):
    def X(Dx, idx): return torch.cat([Dx.x[m][idx] for m in t["inputs"]], 1)
    a = torch.nn.functional.normalize(X(Dq, q), dim=1); b = torch.nn.functional.normalize(X(D, DEV), dim=1)
    nn_idx = (a @ b.T).topk(k, dim=1).indices; out = {}
    for m in t["targets"]:
        y = torch.nn.functional.one_hot(D.cnv_class[DEV], 5).float() if m == "CNV" else D.x[m][DEV]
        y = y[nn_idx].mean(1)
        out[m] = y.cpu().numpy() if m != "GEN" else y.clamp(1e-4, 1 - 1e-4).cpu().numpy()
    return out


NAMES = {"omicsbridge": "OmicsBridge", "ob_ridgecis": "RidgeCis only", "ridge": "Ridge", "knn": "kNN", "tmonet": "TMO-Net"}
KEYS = ["EXPR_gene_r(TPM)", "METH_promoter_gene_r(beta)", "METH_body_gene_r(beta)", "CNV_gene_rho", "CNV_bacc5", "GEN_auroc"]


def tier1_tables(long, tcga):
    order = list(NAMES)
    return {coh: df[(df.tier == 1) & df.model.isin(order)].groupby(["model", "metric"]).value.median().unstack()[KEYS].reindex(order).rename(index=NAMES)
            for coh, df in (("CPTAC zero-shot (n = 108)", long), ("TCGA test (n = 94)", tcga))}


def plot(tabs):
    """Figure 12: Tier-1 medians on TCGA test vs zero-shot CPTAC."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, k, nm in zip(axes, KEYS[:4], ["EXPR per-gene r", "METH promoter r", "METH body r", "CNV per-gene ρ"]):
        for i, (cn, v) in enumerate(tabs.items()):
            col = ["#257de0", "#f47230"][i]
            ax.scatter(v[k], range(len(v)), s=40, color=col, edgecolors="white", label=cn, zorder=3)
        ax.set_yticks(range(len(v)), v.index); ax.invert_yaxis(); ax.set_title(nm, fontsize=8); style_ax(ax)
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Tier-1 medians: TCGA test vs zero-shot transfer to CPTAC-HNSC (all models trained on TCGA only)",
                 x=0.01, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "12_cptac_vs_tcga.png"); plt.close(fig)


if __name__ == "__main__" and PLOT_ONLY:   # redraw figure 12 from the saved CSVs
    plot(tier1_tables(pd.read_csv(OUT / "cptac_baselines_long.csv"), pd.read_csv(OUT / "benchmark_full_long.csv")))
elif __name__ == "__main__":
    C = CptacData(); q = C.idx["all"]; coh = {"c": (C, q)}
    DEV = torch.cat([D.idx["train"], D.idx["val"]])
    preds = {"omicsbridge": {tn: d for (tn, _), d in ENS.predict_all(TASKS, coh).items()}}
    preds["ob_ridgecis"] = {t["name"]: ridge_cis.fit_predict(D, t, DEV, coh)["c"] for t in TASKS}
    preds["ridge"] = {t["name"]: ridge_cis.fit_predict(D, t, DEV, coh, use_cis=False)["c"] for t in TASKS}
    preds["knn"] = {t["name"]: knn(t, BASE[t["name"]]["knn"]["k"], C, q) for t in TASKS}
    s = importlib.util.spec_from_file_location("tm", ROOT / "scripts/16_tmonet_baseline.py"); tm = importlib.util.module_from_spec(s); s.loader.exec_module(tm)
    mdl = tm.build(); mdl.load_state_dict(torch.load(ROOT / "artifacts/bench_preds/tmonet_refit400.pt", map_location=dev))
    tm.D = C   # tm.predict reads inputs from its module-level data object
    preds["tmonet"] = {t["name"]: tm.predict(mdl, t, q) for t in TASKS}

    rows, G = [], {}
    for m, P in preds.items():
        for t in TASKS:
            res = evaluate_preds(P[t["name"]], C, q, scal, keep_arrays=True)
            for k, v in headline(res).items():
                rows.append({"model": m, "task": t["name"], "tier": t["tier"], "metric": k, "value": v})
            for blk, (a, b, c) in GENE.items():
                if a in res: G[(m, t["name"], blk)] = np.asarray(res[a][b][c], float)
        print("scored", m, flush=True)
    long = pd.DataFrame(rows); long.to_csv(OUT / "cptac_baselines_long.csv", index=False)

    # TCGA test medians for the same models (scripts/23) side by side
    tcga = pd.read_csv(OUT / "benchmark_full_long.csv")
    tabs = tier1_tables(long, tcga)
    gt = []
    for m in preds:
        if m == "omicsbridge": continue
        for (mm, tn, blk), a in G.items():
            if mm != "omicsbridge" or (m, tn, blk) not in G: continue
            b = G[(m, tn, blk)]; ok = np.isfinite(a) & np.isfinite(b); d = a[ok] - b[ok]
            p = wilcoxon(a[ok], b[ok]).pvalue if (d != 0).any() else 1.0
            gt.append({"model": NAMES[m], "task": tn, "block": blk, "median_delta": float(np.median(d)), "p": p})
    gt = pd.DataFrame(gt); n = len(gt); o = np.argsort(gt.p.values)
    q_ = np.empty(n); q_[o] = np.minimum.accumulate((gt.p.values[o] * n / np.arange(1, n + 1))[::-1])[::-1]; gt["q"] = np.minimum(q_, 1)
    wtl = gt.assign(res=np.where(gt.q >= 0.05, "n.s.", np.where(gt.median_delta > 0, "OB better", "OB worse"))).groupby(["model", "res"]).size().unstack(fill_value=0)
    md = ["# External check: CPTAC-HNSC zero-shot vs TCGA test (Tier-1 medians)", "",
          "All models trained on the 400 TCGA development patients; CPTAC (108 patients) was never used for any decision.", ""]
    for k, v in tabs.items(): md += [f"## {k}", "", v.round(3).to_markdown(), ""]
    md += ["## Gene-level paired Wilcoxon on CPTAC (OmicsBridge vs each model; all 50 tasks; BH-FDR 5%)", "", wtl.to_markdown(), ""]
    (OUT / "cptac_baselines.md").write_text("\n".join(md)); print("\n".join(md))

    plot(tabs)
