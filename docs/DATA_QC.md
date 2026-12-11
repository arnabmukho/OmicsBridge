# QC report: TCGA-HNSC multi-omics (OmicsBridge)

All numbers come from `results/qc_summary.json` and `results/preprocess_report.json`, which are produced by
`scripts/04_cohort_qc.py` and `scripts/05_preprocess.py`. Figures are in [`figures/qc/`](../figures/qc/).

## 1. Sample QC

| Check | Result |
|---|---|
| Patients with mutation (GEN) | 508 |
| Patients with CNV (GISTIC2) | 522 |
| Patients with 450K methylation | 528 |
| Patients with RNA-seq TPM | 520 |
| **Patients with all four** | **494** |
| Missing one modality | 20 lack GEN, 8 lack EXPR, 6 lack CNV |
| Sample type | Primary tumour (code `01`) only |
| FFPE | 450 FFPE sample records exist in GDC, all vial `Z` (slide/pathology placeholders). **No molecular file in the cohort comes from an FFPE sample.** The exclusion is also enforced in code. |
| Barcode consistency | Every matrix is indexed by a 12-character patient barcode (regex-checked). There are no duplicates. One `01` sample per patient: vial A first, otherwise the first barcode alphabetically (`data/processed/sample_choice_*.csv`). |
| Missing values inside matrices | METH promoter 0.09%, body 0.24%; EXPR and CNV 0% |

![availability](../figures/qc/01_modality_availability.png)

**Split** (seed 20261205, patient level): 400 training patients → **340 train / 60 validation**; all
remaining complete patients → **94 test** (frozen and never used for any decision). The split lists are
in `data/splits.json`.

**Outliers** (PCA, distance > median + 5×1.4826×MAD on PC1–2):

- Expression: 0.
- CNV: 0.
- Promoter methylation: 4 (TCGA-BB-7870, TCGA-CQ-6225, TCGA-KU-A66S, TCGA-QK-A6VB).

The 4 methylation outliers form a tight group on PC1, which looks like a hypermethylated (CIMP-like)
subgroup. They are normal in expression and CNV, so they are **flagged, not removed**.

![pca](../figures/qc/08_pca_outliers.png)

**Batch.** Tissue source site (TSS) is associated with expression PC1 (Kruskal p = 8×10⁻⁸) and PC3
(p = 2×10⁻⁵), but not with PC2, PC4 or PC5. In TCGA-HNSC, TSS is confounded with HPV status and
anatomic subsite, so correcting for it would remove real biology. No batch correction was applied, and
this is listed as a limitation.

![batch](../figures/qc/09_batch_tss.png)

## 2. Feature QC and gene harmonisation

- **Namespace:** current approved HGNC symbols, from the HGNC complete set (downloaded 2026-12-05). The
  mapping order is: Ensembl ID, then approved symbol, then unique previous symbol, then unique alias
  (`omicsbridge/genes.py`).
- **Expression:** **all 59,292 GENCODE v36 genes are kept, including 16,901 lncRNAs**. A gene is named by
  its HGNC symbol where one exists (42,608 genes), otherwise by its GENCODE name, otherwise by its Ensembl ID.
- **Mutation:** 15,093 symbols → 15,038 (55 unmapped).
- **CNV:** 24,776 → 23,149 (1,535 unmapped, mostly retired loci).
- **Methylation:** promoter 19,234 → 18,637; body 16,486 → 15,959.
- **Gene-set decision:** each modality keeps its **own** gene set (a union design, with no forced
  intersection). Every modality has its own encoder and decoder, so there is no need to force a shared
  gene list. An intersection would drop lncRNAs (expression only) and most genes that are rarely mutated.

### Methylation: region-aware gene-level aggregation

- **Probe annotation:** Illumina HumanMethylation450 manifest v1.1 (GEO GPL13534, hg19). The full rules
  are in `data/annotation/hm450_mapping_rules.md`; the probe→gene table is
  `data/annotation/hm450_probe_gene_region.csv.gz` (351,157 links from 315,560 probes).
- **Probe filtering:**
  - chrX/chrY probes removed.
  - Probes with a SNP within 10 bp removed.
  - Probes missing in more than 20% of samples removed.
- **Region definitions:**
  - promoter = TSS1500, TSS200, 5′UTR, 1stExon;
  - body = Body;
  - 3′UTR probes are not used.
  - A probe that is promoter for a gene through any transcript is counted only as promoter for that gene.
- **Why promoter and body stay separate:** the median per-gene Spearman correlation with expression is
  **−0.07 for promoter and −0.01 for gene body**. The promoter distribution is shifted negative and the
  body distribution has a clear positive tail. Pooling the two would cancel these opposite signals.

![meth vs expr](../figures/qc/05_meth_region_vs_expr.png)

- **Beta to M-values:** gene-level beta is clipped to [0.001, 0.999] and converted with
  M = log2(β/(1−β)). Beta values are bimodal and bounded; M-values are roughly Gaussian.

![meth](../figures/qc/04_meth_distribution.png)

### Expression

- **Source:** GDC STAR – Counts, `tpm_unstranded` column, GENCODE v36.
- **TPM check:** the median per-sample TPM sum is 999,997, which confirms the values really are TPM.
- **Transform:** log2(TPM+1).
- **Zero inflation:** 22,459 genes have TPM < 0.1 in at least 90% of patients.

![expr](../figures/qc/02_expr_distribution.png) ![zero](../figures/qc/03_expr_zero_inflation.png)

### CNV

GISTIC2 `all_thresholded.by_genes` (Broad Firehose, via UCSC Xena). Overall state frequencies:

| State | −2 | −1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| Frequency | 0.4% | 19.5% | 59.3% | 19.4% | 1.4% |

The known HNSC arm-level events are all recovered:

| Locus | Event | Frequency |
|---|---|---|
| 3q (PIK3CA / SOX2 / TP63) | gain (any) | 72–73% |
| 3q (PIK3CA / SOX2 / TP63) | amplification (+2) | ~21% |
| 11q13 (CCND1 / FADD) | amplification (+2) | 24–26% |
| 9p21 (CDKN2A) | loss (any) | 61% |
| 9p21 (CDKN2A) | deep deletion | 32% |
| EGFR | amplification (+2) | 11% |

![cnv](../figures/qc/06_cnv_states.png)

### Mutation

- **Filter:** protein-altering variants only (Missense, Nonsense, Frame_Shift_Del/Ins, In_Frame_Del/Ins,
  Splice_Site, Translation_Start_Site, Nonstop). Silent (21,140), intron, UTR, flank, RNA and
  splice-region variants are excluded; the full table is in `data/processed/mut_filter_summary.csv`.
- **Mutation load:** median 87 protein-altering mutations per patient.
- **TP53 sanity check:** **69.4%** mutated, as expected for HNSC (~60–70%).
- **Other frequently mutated genes:** TTN 37%, FAT1 21%, CDKN2A 20%, NOTCH1 17%, PIK3CA 16%, KMT2D 14%.

![mut](../figures/qc/07_mutation_load.png)

## 3. Model-space feature selection (fit on the 340 training patients only)

| Block | Rule | Kept |
|---|---|---|
| EXPR | drop genes with log2TPM < 1 in ≥ 90% of train (38,566 dropped); top-5,000 by train variance; z-score | 5,000 |
| METH promoter | M-values; top-5,000 by variance; z-score; NaN → train median | 5,000 |
| METH body | same as promoter | 5,000 |
| CNV | top-5,000 by train variance; 5-class target | 5,000 |
| GEN | mutated in ≥ 3% of train patients; binary | 371 |

## 4. Challenges of this dataset

1. **Small n.** There are 494 complete patients and only 340 to train on, against thousands of features
   per modality. Generalisation, not GPU memory, limits model size.
2. **Missing modalities.** 34 patients lack at least one modality and are excluded from the complete-case
   cohort. The model can still embed them, because any non-empty input subset is allowed.
3. **450K probes → gene level.** Averaging probes loses CpG-level detail: for example, a single
   regulatory CpG inside a long promoter gets diluted. Multi-gene probes count for several genes, and
   about 35% of probes have no RefGene annotation and are not used.
4. **Very sparse mutations.** 99.2% of the mutation matrix is zero, and only 371 genes reach 3% frequency.
   Most of these genes are, as expected, poorly predictable from other omics.
5. **CNV dominated by arm-level events.** Neighbouring genes share states (3q, 9p, 11q), so CNV has few
   effective degrees of freedom. The top-5,000 variable CNV genes are concentrated on recurrently altered
   arms, and the predictable signal is mostly arm-level.
6. **Expression range and zero inflation.** 38% of GENCODE genes are essentially unexpressed. Among the
   kept genes, low-expressed ones have noisier estimates.
7. **Per-gene vs per-patient correlation tension.** A predictor that outputs the cohort mean for every gene
   already scores a high per-patient r, because genes differ far more from each other than patients do.
   Yet its per-gene r is ≈ 0. Per-gene metrics are therefore the primary metrics here, and the loss
   includes explicit per-gene correlation and variance terms (see the README).
