"""Step 2b: build patient x gene matrices for EXPR, METH (promoter / body), CNV, and
HGNC-harmonise all four modalities (incl. the mutation matrix from step 2a).

Sample rule: primary tumour only (TCGA sample code 01). If a patient has several 01
samples/aliquots, the lexicographically first barcode (vial A first) is used; all choices
are recorded in data/processed/sample_choice_<MOD>.csv.

Usage: python -I scripts/03_build_matrices.py [EXPR METH CNV MUT]
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.genes import harmonise_columns  # noqa: E402

RAW, OUT, ANN = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/annotation"
OUT.mkdir(parents=True, exist_ok=True)
MAN = pd.read_csv(RAW / "gdc_manifest.csv")
PROMOTER = {"TSS1500", "TSS200", "5'UTR", "1stExon"}
BODY = {"Body"}
stats = json.loads((OUT / "harmonisation_stats.json").read_text()) if (OUT / "harmonisation_stats.json").exists() else {}


def pick_files(mod):
    m = MAN[(MAN.modality == mod) & (MAN["sample"].str[13:15] == "01")].copy()
    m["patient"] = m["sample"].str[:12]
    ffpe = pd.read_csv(OUT / "gdc_sample_ffpe.csv")           # from GDC /cases (preservation_method)
    ffpe = set(ffpe.loc[ffpe.preservation == "FFPE", "sample"])
    m = m[~m["sample"].isin(ffpe) & (m["sample"].str[15] != "Z")]  # exclude FFPE samples
    m = m.sort_values(["patient", "sample", "file_name"]).drop_duplicates("patient")
    m.to_csv(OUT / f"sample_choice_{mod}.csv", index=False)
    return m


def save(df, name, how="mean", ensembl=None):
    df.index.name = "patient"
    h, st = harmonise_columns(df, how=how, ensembl=ensembl)
    h.index.name = "patient"
    h.astype("float32").to_parquet(OUT / f"{name}.parquet")
    stats[name] = st | {"patients": h.shape[0]}
    print(name, h.shape, st, flush=True)


def build_expr():
    m = pick_files("EXPR")
    cols, ens = {}, None
    for fid, pat in zip(m.file_id, m.patient):
        f = next((RAW / "EXPR" / fid).glob("*.tsv"))
        d = pd.read_csv(f, sep="\t", comment="#", usecols=["gene_id", "gene_name", "gene_type", "tpm_unstranded"])
        d = d[d.gene_id.str.startswith("ENSG")]
        if ens is None:
            ens, names = d.gene_id.tolist(), d.gene_name.tolist()
            (OUT / "expr_gene_types.csv").write_text(d[["gene_id", "gene_name", "gene_type"]].to_csv(index=False))
        cols[pat] = d.tpm_unstranded.to_numpy("float32")
    # Keep ALL genes (incl. lncRNAs without an HGNC symbol). Name = HGNC symbol if mapped,
    # else GENCODE v36 gene_name, else Ensembl ID if that name collides with another gene.
    from omicsbridge.genes import to_hgnc
    hg = to_hgnc(names, ens)
    final = [h if h is not None else n for h, n in zip(hg, names)]
    taken = pd.Series([h for h in hg if h is not None]).value_counts()
    final = [f if (hg[i] is not None or f not in taken.index) else ens[i].split(".")[0] for i, f in enumerate(final)]
    tpm = pd.DataFrame(cols, index=final).T
    tpm = tpm.T.groupby(level=0).sum().T  # same-name genes (e.g. PAR_Y copies) summed in TPM space
    tpm.index.name = "patient"
    tpm.astype("float32").to_parquet(OUT / "expr_tpm.parquet")
    gt = pd.read_csv(OUT / "expr_gene_types.csv")
    stats["expr_tpm"] = {"input": len(names), "hgnc_mapped": int(sum(h is not None for h in hg)),
                         "kept_gencode_name_or_ensembl": int(sum(h is None for h in hg)),
                         "final_unique": tpm.shape[1], "patients": tpm.shape[0],
                         "gene_types": gt.gene_type.value_counts().head(8).to_dict()}
    print("expr_tpm", tpm.shape, stats["expr_tpm"], flush=True)


def methylation_annotation():
    """Probe -> (gene, region) table from the Illumina 450K manifest v1.1 (GEO GPL13534)."""
    p = ANN / "hm450_probe_gene_region.csv.gz"
    if p.exists():
        return pd.read_csv(p)
    a = pd.read_csv(ANN / "dl/gpl.csv.gz", skiprows=7, low_memory=False,
                    usecols=["IlmnID", "CHR", "Probe_SNPs_10", "UCSC_RefGene_Name", "UCSC_RefGene_Group"])
    a = a[a.IlmnID.str.startswith("cg", na=False)]
    n0 = len(a)
    a = a[~a.CHR.astype(str).isin(["X", "Y"])]              # sex chromosomes removed
    a = a[a.Probe_SNPs_10.isna()]                           # SNP within 10bp of CpG removed
    a = a.dropna(subset=["UCSC_RefGene_Name"])
    rows = []
    for pid, g, r in zip(a.IlmnID, a.UCSC_RefGene_Name, a.UCSC_RefGene_Group):
        for gg, rr in zip(g.split(";"), r.split(";")):
            reg = "promoter" if rr in PROMOTER else "body" if rr in BODY else None
            if reg:
                rows.append((pid, gg, reg, rr))
    t = pd.DataFrame(rows, columns=["probe", "gene_refgene", "region", "refgene_group"]).drop_duplicates()
    # rule: a probe that is promoter-annotated for a gene in ANY transcript counts as promoter only
    pr = set(zip(t.probe[t.region == "promoter"], t.gene_refgene[t.region == "promoter"]))
    t = t[(t.region == "promoter") | ~pd.Series(list(zip(t.probe, t.gene_refgene)), index=t.index).isin(pr)]
    t = t.groupby(["probe", "gene_refgene", "region"]).refgene_group.agg(lambda s: "|".join(sorted(set(s)))).reset_index()
    t.attrs = {}
    t.to_csv(p, index=False)
    (ANN / "hm450_mapping_rules.md").write_text(
        f"""# 450K probe -> gene/region mapping
Source: Illumina HumanMethylation450 manifest v1.1 (GEO GPL13534), hg19, UCSC RefGene annotation.
- cg probes only: {n0}; removed chrX/chrY and probes with SNPs within 10 bp (Probe_SNPs_10).
- Each (UCSC_RefGene_Name, UCSC_RefGene_Group) pair is one probe->gene link (multi-gene probes kept for each gene).
- promoter = TSS1500, TSS200, 5'UTR, 1stExon; body = Body; 3'UTR probes are not used.
- If a probe is promoter for a gene via any transcript, it is used only for that gene's promoter.
- Gene names are then mapped to current HGNC symbols (omicsbridge/genes.py).
- Final table: {len(t)} probe-gene-region links, {t.probe.nunique()} probes, {t.gene_refgene.nunique()} RefGene names.
""")
    return t


def build_meth():
    ann = methylation_annotation()
    m = pick_files("METH")
    betas = {}
    for fid, pat in zip(m.file_id, m.patient):
        f = next(p for p in (RAW / "METH" / fid).iterdir() if p.suffix == ".txt")
        d = pd.read_csv(f, sep="\t", header=None, names=["probe", "beta"], index_col=0)
        betas[pat] = d.beta.astype("float32")
    B = pd.DataFrame(betas)                                  # probes x patients
    B = B[B.isna().mean(1) <= 0.2]                           # probe-level missingness filter
    stats["meth_probes_after_na_filter"] = int(B.shape[0])
    for region in ("promoter", "body"):
        a = ann[(ann.region == region) & ann.probe.isin(B.index)]
        G = B.loc[a.probe].set_axis(a.gene_refgene.to_numpy()).groupby(level=0).mean()  # gene x patient, NaN-skipping
        save(G.T, f"meth_beta_{region}", how="mean")


def build_cnv():
    g = pd.read_csv(RAW / "CNV_GISTIC/g.gz", sep="\t", index_col=0)
    g = g.loc[:, [c for c in g.columns if c[13:15] == "01"]]
    g.columns = [c[:12] for c in g.columns]
    g = g.loc[:, ~g.columns.duplicated()]
    # duplicated symbols after HGNC mapping: take the median state, rounded
    df = g.T
    df.index.name = "patient"
    from omicsbridge.genes import harmonise_columns as hc
    h, st = hc(df, how="median")
    h = h.round().clip(-2, 2).astype("int8"); h.index.name = "patient"
    h.to_parquet(OUT / "cnv_gistic.parquet")
    stats["cnv_gistic"] = st | {"patients": h.shape[0]}
    print("cnv_gistic", h.shape, st)


def build_mut():
    for kind, how in (("binary", "max"), ("counts", "sum")):
        df = pd.read_parquet(OUT / f"mut_{kind}.parquet")
        h, st = harmonise_columns(df, how=how)
        h.index.name = "patient"
        h.astype("int16" if kind == "counts" else "int8").to_parquet(OUT / f"mut_{kind}_hgnc.parquet")
        stats[f"mut_{kind}"] = st | {"patients": h.shape[0]}
        print("mut", kind, h.shape, st)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["MUT", "CNV", "EXPR", "METH"]
    for t in todo:
        {"EXPR": build_expr, "METH": build_meth, "CNV": build_cnv, "MUT": build_mut, "ANNOT": methylation_annotation}[t]()
    (OUT / "harmonisation_stats.json").write_text(json.dumps(stats, indent=2))
