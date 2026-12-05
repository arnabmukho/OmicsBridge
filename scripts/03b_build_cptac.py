"""Step 2c: harmonise CPTAC-HNSC to the TCGA model space (external validation set).

Native matrices (data/processed_cptac/): mut_binary, cnv_state, expr_tpm, meth_beta_promoter/body,
using EXACTLY the TCGA rules (same variant filter, same HGNC mapping, same probe->gene table).
Differences that cannot be removed, reported in results/cptac_harmonisation.json:
  * CNV: CPTAC has no GISTIC2 calls. ASCAT absolute gene-level copy number is discretised with
    GISTIC-like rules relative to the tumour's ploidy (median gene CN):
      CN == 0 -> -2 ; CN < ploidy -> -1 ; CN > ploidy -> +1 ; CN >= 1.87*ploidy (log2 ratio > 0.9) -> +2
    (an approximation: GISTIC states are purity-uncorrected relative calls, ASCAT is absolute).
  * METH: EPIC (SeSAMe) instead of 450K; gene-level values use only probes present on both arrays.
Model-space: TCGA train scalers are applied; genes absent in CPTAC are set to the TCGA train mean
(z = 0 / prevalence 0) and their fraction is reported.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.genes import to_hgnc, harmonise_columns  # noqa: E402

RAW, OUT = ROOT / "data/raw_cptac", ROOT / "data/processed_cptac"
OUT.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(RAW / "gdc_manifest.csv")
st = man.groupby("file_id").sample_type.agg(lambda s: set(s.dropna()))
rep = {}
KEEP = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del",
        "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}


def tumour_files(mod, exclusive):
    m = man[man.modality == mod].drop_duplicates("file_id").copy()
    ok = m.file_id.map(lambda f: st[f] == {"Primary Tumor"} if exclusive else "Primary Tumor" in st[f])
    m = m[ok].sort_values(["case", "file_name"]).drop_duplicates("case")
    return m


def first(fid, pat):
    return next(iter(glob.glob(str(RAW / "*" / fid / pat))))


# ---- MUT
m = tumour_files("MUT", exclusive=False)
rows = []
for fid, case in zip(m.file_id, m.case):
    d = pd.read_csv(first(fid, "*.maf.gz"), sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification"])
    d = d[d.Variant_Classification.isin(KEEP)]
    rows += [(case, g) for g in d.Hugo_Symbol]
mb = pd.crosstab(*zip(*rows)).clip(upper=1).reindex(sorted(m.case), fill_value=0) if rows else None
mb, s = harmonise_columns(mb, how="max"); mb.index.name = "patient"
mb.astype("int8").to_parquet(OUT / "mut_binary.parquet"); rep["MUT"] = s | {"patients": len(mb), "TP53_freq": float(mb.get("TP53", pd.Series([0])).mean())}

# ---- EXPR
m = tumour_files("EXPR", exclusive=True)
cols, names, ens = {}, None, None
for fid, case in zip(m.file_id, m.case):
    d = pd.read_csv(first(fid, "*.tsv"), sep="\t", comment="#", usecols=["gene_id", "gene_name", "tpm_unstranded"])
    d = d[d.gene_id.str.startswith("ENSG")]
    if names is None: names, ens = d.gene_name.tolist(), d.gene_id.tolist()
    cols[case] = d.tpm_unstranded.to_numpy("float32")
hg = to_hgnc(names, ens)
taken = set(h for h in hg if h is not None)
final = [h if h is not None else (n if n not in taken else e.split(".")[0]) for h, n, e in zip(hg, names, ens)]
tpm = pd.DataFrame(cols, index=final).T
tpm = tpm.T.groupby(level=0).sum().T; tpm.index.name = "patient"
tpm.astype("float32").to_parquet(OUT / "expr_tpm.parquet"); rep["EXPR"] = {"patients": len(tpm), "genes": tpm.shape[1],
                                                                          "tpm_sum_median": float(tpm.sum(1).median())}

# ---- CNV (ASCAT -> GISTIC-like states)
m = tumour_files("CNV", exclusive=False)
states = {}
for fid, case in zip(m.file_id, m.case):
    d = pd.read_csv(first(fid, "*.tsv"), sep="\t", usecols=["gene_id", "gene_name", "copy_number"]).dropna()
    cn = d.copy_number.to_numpy(float); ploidy = max(np.median(cn), 1.0)
    s_ = np.where(cn == 0, -2, np.where(cn >= 1.87 * ploidy, 2, np.where(cn > ploidy, 1, np.where(cn < ploidy, -1, 0))))
    states[case] = pd.Series(s_, index=d.gene_name.to_numpy()).groupby(level=0).median()
cnv = pd.DataFrame(states).T
cnv, s = harmonise_columns(cnv, how="median"); cnv = cnv.round().clip(-2, 2).astype("Int8"); cnv.index.name = "patient"  # NA where ASCAT has no call
cnv.to_parquet(OUT / "cnv_state.parquet")
rep["CNV"] = s | {"patients": len(cnv), "state_freq": {int(k): float(v) for k, v in pd.Series(cnv.values.ravel()).value_counts(normalize=True).sort_index().items()}}

# ---- METH (EPIC, shared probes only)
ann = pd.read_csv(ROOT / "data/annotation/hm450_probe_gene_region.csv.gz")
m = tumour_files("METH", exclusive=True)
betas = {}
for fid, case in zip(m.file_id, m.case):
    f = [p for p in glob.glob(str(RAW / "METH" / fid / "*")) if p.endswith(".txt")][0]
    d = pd.read_csv(f, sep="\t", header=None, names=["probe", "beta"], index_col=0).beta
    d.index = d.index.str.split("_").str[0]  # EPIC v2-style suffixes, if any
    betas[case] = d[~d.index.duplicated()].astype("float32")
B = pd.DataFrame(betas)
shared = ann.probe.isin(B.index)
rep["METH"] = {"patients": B.shape[1], "epic_probes": int(B.shape[0]),
               "annotated_450k_probes_shared": int(ann.probe[shared].nunique()),
               "annotated_450k_probes_total": int(ann.probe.nunique())}
for region in ("promoter", "body"):
    a = ann[(ann.region == region) & ann.probe.isin(B.index)]
    G = B.loc[a.probe].set_axis(a.gene_refgene.to_numpy()).groupby(level=0).mean().T
    G, s = harmonise_columns(G, how="mean"); G.index.name = "patient"
    G.astype("float32").to_parquet(OUT / f"meth_beta_{region}.parquet"); rep["METH"][region] = s

# ---- model space with TCGA scalers
cfg = json.loads((ROOT / "artifacts/transform_config.json").read_text())
sc = dict(np.load(ROOT / "artifacts/scalers.npz"))
pats = sorted(set(mb.index) & set(tpm.index) & set(cnv.index) & set(B.columns))
rep["patients_all4"] = len(pats)
ms, cover = {}, {}
lt = np.log2(tpm.loc[pats] + 1).reindex(columns=cfg["columns"]["EXPR"])
cover["EXPR"] = float(lt.notna().all().mean())
ms["EXPR"] = ((lt - sc["EXPR_mean"]) / sc["EXPR_sd"]).fillna(0).to_numpy("float32")
for region in ("promoter", "body"):
    b = pd.read_parquet(OUT / f"meth_beta_{region}.parquet").loc[pats].reindex(columns=cfg["columns"][f"METH_{region}"])
    cover[f"METH_{region}"] = float(b.notna().mean().gt(0.5).mean())
    b = b.clip(cfg["beta_clip"], 1 - cfg["beta_clip"]); M = np.log2(b / (1 - b))
    ms[f"METH_{region}"] = ((M - sc[f"METH_{region}_mean"]) / sc[f"METH_{region}_sd"]).fillna(0).to_numpy("float32")
c = cnv.loc[pats].reindex(columns=cfg["columns"]["CNV"]); cover["CNV"] = float(c.notna().all().mean())
ms["CNV"] = c.astype("float32").fillna(0).to_numpy("float32")
g = mb.reindex(index=pats, columns=cfg["columns"]["GEN"]); cover["GEN"] = float(g.notna().all().mean())
ms["GEN"] = g.fillna(0).to_numpy("float32")
np.savez_compressed(OUT / "model_space.npz", patients=np.array(pats), **ms)
rep["model_gene_coverage"] = cover
(ROOT / "results/cptac_harmonisation.json").write_text(json.dumps(rep, indent=1, default=float))
print(json.dumps(rep, indent=1, default=float))
