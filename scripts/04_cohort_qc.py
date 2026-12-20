"""Step 3: cohort definition, train/val/test split, and deep QC (figures -> figures/qc/).

Cohort = patients with all four modalities (primary tumour 01, non-FFPE; enforced in step 2b).
Split : exactly 400 patients for training (340 train / 60 val), all remaining -> frozen test, so the
        held-out size is whatever the complete-case count leaves (494 complete -> 94; 486 -> 86).
        An existing data/splits.json is reused when all of its patients are still complete, for
        comparability; pass --resplit to force a fresh split from this release instead.
        Seed 20261205; patient-level, stratified by nothing (n too small); saved to data/splits.json.
Outputs: figures/qc/*.png, results/qc_summary.json (numbers quoted in QC_REPORT.md).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
P, FIG, RES = ROOT / "data/processed", ROOT / "figures/qc", ROOT / "results"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(exist_ok=True)
SEED = 20261205
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
C = {"GEN": "#4C72B0", "CNV": "#DD8452", "METH": "#55A868", "EXPR": "#C44E52"}
q = {}


def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png"); plt.close()


mut = pd.read_parquet(P / "mut_binary_hgnc.parquet")
mutc = pd.read_parquet(P / "mut_counts_hgnc.parquet")
cnv = pd.read_parquet(P / "cnv_gistic.parquet")
tpm = pd.read_parquet(P / "expr_tpm.parquet")
mp = pd.read_parquet(P / "meth_beta_promoter.parquet")
mb = pd.read_parquet(P / "meth_beta_body.parquet")
mods = {"GEN": mut, "CNV": cnv, "METH": mp, "EXPR": tpm}

# ---------------- sample QC: barcodes, overlap, missingness ----------------
for k, d in mods.items():
    assert d.index.str.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}").all(), k
    assert not d.index.duplicated().any(), k
sets = {k: set(d.index) for k, d in mods.items()}
assert set(mp.index) == set(mb.index)
allp = sorted(set.union(*sets.values()))
complete = sorted(set.intersection(*sets.values()))
q["patients_per_modality"] = {k: len(v) for k, v in sets.items()}
q["patients_any"] = len(allp); q["patients_complete"] = len(complete)
pres = pd.DataFrame({k: [p in v for p in allp] for k, v in sets.items()}, index=allp)
combo = pres.astype(int).astype(str).agg("".join, axis=1).value_counts()
q["modality_presence_patterns(GEN,CNV,METH,EXPR)"] = combo.to_dict()

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].bar(list(sets), [len(v) for v in sets.values()], color=[C[k] for k in sets])
ax[0].axhline(len(complete), ls="--", c="k", lw=1); ax[0].set_title(f"Patients per modality (dashed: all four = {len(complete)})")
ax[1].barh(combo.index[::-1], combo.values[::-1], color="grey"); ax[1].set_title("Presence pattern GEN|CNV|METH|EXPR")
savefig("01_modality_availability")

# within-matrix feature missingness
q["missing_fraction"] = {"METH_promoter": float(mp.isna().mean().mean()), "METH_body": float(mb.isna().mean().mean()),
                         "EXPR": float(tpm.isna().mean().mean()), "CNV": float(cnv.isna().mean().mean())}

# ---------------- split ----------------
sp_file = ROOT / "data/splits.json"
old = json.loads(sp_file.read_text()) if sp_file.exists() else None
# --resplit: ignore any existing split and re-derive it from this release's complete cases. Use it when the
# cohort definition has changed; the test set is then simply whatever is left after the 400 training patients.
if "--resplit" in sys.argv:
    old = None
    print("--resplit: deriving a fresh split from this release's complete cases", flush=True)
if old and set(old["train"] + old["val"] + old["test"]) <= set(complete):
    # keep the published split (comparability with earlier results); patients complete now but not in it stay out
    train, val, test = old["train"], old["val"], old["test"]
    q["split_source"] = "existing data/splits.json kept"
    q["complete_not_in_split"] = sorted(set(complete) - set(train + val + test))
    complete = sorted(train + val + test)
else:
    rng = np.random.default_rng(SEED)
    perm = list(rng.permutation(complete))
    train_all, test = sorted(perm[:400]), sorted(perm[400:])
    val = sorted(rng.choice(train_all, 60, replace=False).tolist()); train = sorted(set(train_all) - set(val))
    q["split_source"] = f"new split, seed {SEED}" + (" (published split had patients not complete in this release)" if old else "")
train_all = sorted(train + val)
splits = {"seed": SEED, "train": train, "val": val, "test": test}
assert not (set(train) & set(val)) and not (set(train_all) & set(test))
(ROOT / "data/splits.json").write_text(json.dumps(splits, indent=1))
q["split_counts"] = {k: len(v) for k, v in splits.items() if k != "seed"}

cohort = complete
mut, mutc, cnv, tpm, mp, mb = (d.loc[cohort] for d in (mut, mutc, cnv, tpm, mp, mb))

# ---------------- EXPR ----------------
lt = np.log2(tpm + 1)
q["tpm_column_sums_median"] = float(tpm.sum(1).median())   # TPM sanity: should be ~1e6
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].hist(tpm.values.ravel()[::50], bins=200, range=(0, 200), color=C["EXPR"]); ax[0].set_title("TPM (raw, 0-200, subsampled)")
ax[1].hist(lt.values.ravel()[::50], bins=100, color=C["EXPR"]); ax[1].set_title("log2(TPM+1)")
ax[2].hist(tpm.sum(1) / 1e6, bins=40, color="grey"); ax[2].set_title("Per-sample TPM sum (x1e6)")
savefig("02_expr_distribution")
zero_frac = (tpm < 0.1).mean()
q["expr_genes_total"] = tpm.shape[1]
q["expr_genes_zero_inflated_(TPM<0.1 in >=90%)"] = int((zero_frac >= 0.9).sum())
plt.figure(figsize=(4.5, 3.2)); plt.hist(zero_frac, bins=50, color=C["EXPR"])
plt.xlabel("fraction of patients with TPM < 0.1"); plt.ylabel("genes"); plt.title("Expression zero-inflation")
savefig("03_expr_zero_inflation")

# ---------------- METH ----------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, (nm, d) in zip(ax[:2], (("promoter", mp), ("body", mb))):
    a.hist(d.values.ravel()[~np.isnan(d.values.ravel())][::20], bins=100, color=C["METH"]); a.set_title(f"gene-level beta ({nm})")
b = np.clip(mp.values.ravel(), 1e-3, 1 - 1e-3); b = b[~np.isnan(b)][::20]
ax[2].hist(np.log2(b / (1 - b)), bins=100, color=C["METH"]); ax[2].set_title("promoter M-value")
savefig("04_meth_distribution")
common = mp.columns.intersection(mb.columns).intersection(lt.columns)
r_pr = mp[common].corrwith(lt[common], method="spearman"); r_bo = mb[common].corrwith(lt[common], method="spearman")
q["meth_expr_spearman_median"] = {"promoter": float(r_pr.median()), "body": float(r_bo.median())}
plt.figure(figsize=(5, 3.2))
plt.hist(r_pr.dropna(), bins=80, alpha=.6, label=f"promoter (median {r_pr.median():.2f})", color="#55A868")
plt.hist(r_bo.dropna(), bins=80, alpha=.6, label=f"body (median {r_bo.median():.2f})", color="#8172B3")
plt.axvline(0, c="k", lw=.8); plt.legend(frameon=False); plt.xlabel("per-gene Spearman(beta, log2TPM)")
plt.title("Why promoter and body are kept separate")
savefig("05_meth_region_vs_expr")

# ---------------- CNV ----------------
freq = cnv.apply(lambda s: s.value_counts(normalize=True)).T.reindex(columns=[-2, -1, 0, 1, 2]).fillna(0)
q["cnv_state_freq_overall"] = {int(k): float(v) for k, v in pd.Series(cnv.values.ravel()).value_counts(normalize=True).sort_index().items()}
hall = {g: {"amp(+2)": float((cnv[g] == 2).mean()), "gain(>=1)": float((cnv[g] >= 1).mean()),
            "deep_del(-2)": float((cnv[g] == -2).mean()), "loss(<=-1)": float((cnv[g] <= -1).mean())}
        for g in ["PIK3CA", "SOX2", "TP63", "CCND1", "FADD", "CDKN2A", "EGFR"] if g in cnv}
q["cnv_hallmarks"] = hall
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
pd.Series(q["cnv_state_freq_overall"]).plot.bar(ax=ax[0], color=C["CNV"]); ax[0].set_title("CNV state frequency (all genes)")
pd.DataFrame(hall).T[["amp(+2)", "gain(>=1)", "loss(<=-1)", "deep_del(-2)"]].plot.bar(ax=ax[1]); ax[1].set_title("HNSC hallmark CNVs")
ax[1].legend(frameon=False, fontsize=7)
savefig("06_cnv_states")

# ---------------- MUT ----------------
load = mutc.sum(axis=1); freqm = mut.mean().sort_values(ascending=False)
q["mut_load_median"] = float(load.median()); q["mut_load_max"] = int(load.max())
q["mut_top_genes"] = freqm.head(15).round(3).to_dict()
q["mut_sparsity_fraction_zero"] = float(1 - mut.values.mean())
q["mut_genes_mutated_ge_3pct"] = int((freqm >= 0.03).sum())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].hist(np.log10(load + 1), bins=40, color=C["GEN"]); ax[0].set_xlabel("log10(protein-altering mutations + 1)"); ax[0].set_title("Mutation load per patient")
freqm.head(20).plot.bar(ax=ax[1], color=C["GEN"]); ax[1].set_title("Top-20 mutated genes (fraction)")
savefig("07_mutation_load")

# ---------------- outliers: PCA + MAD ----------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
outl = {}
for a, (nm, d) in zip(ax, (("EXPR log2TPM", lt), ("METH promoter", mp), ("CNV", cnv))):
    x = d.loc[:, d.notna().all()]; x = x.loc[:, x.var().sort_values().index[-5000:]]
    pc = PCA(2, random_state=0).fit(x - x.mean()); z = pc.transform(x - x.mean())
    dist = np.sqrt((z ** 2).sum(1)); med = np.median(dist); mad = np.median(np.abs(dist - med))
    flag = dist > med + 5 * 1.4826 * mad
    outl[nm] = list(x.index[flag])
    a.scatter(z[:, 0], z[:, 1], s=6, c=np.where(flag, "red", "grey"))
    a.set_title(f"{nm}: PC1 {pc.explained_variance_ratio_[0]:.0%}, {flag.sum()} outliers")
savefig("08_pca_outliers")
q["pca_outliers_5MAD"] = outl

# ---------------- batch: tissue source site & plate ----------------
batch = pd.Series([p.split("-")[1] for p in cohort], index=cohort, name="TSS")
x = lt.loc[:, lt.var().sort_values().index[-5000:]]; z = PCA(5, random_state=0).fit_transform(x - x.mean())
from scipy.stats import kruskal
q["batch_TSS_kruskal_p_on_PC1-5"] = [float(kruskal(*[z[batch.values == b, i] for b in batch.unique() if (batch == b).sum() > 4]).pvalue) for i in range(5)]
plt.figure(figsize=(5, 3.4))
top = batch.value_counts().index[:8]
for b in top:
    plt.scatter(z[batch.values == b, 0], z[batch.values == b, 1], s=7, label=b)
plt.legend(frameon=False, fontsize=6, title="tissue source site"); plt.title("EXPR PCA by tissue source site (batch proxy)")
savefig("09_batch_tss")

(RES / "qc_summary.json").write_text(json.dumps(q, indent=2, default=str))
print(json.dumps({k: q[k] for k in ["patients_per_modality", "patients_complete", "split_counts", "mut_load_median",
                                      "meth_expr_spearman_median", "cnv_hallmarks", "tpm_column_sums_median"]}, indent=1))
