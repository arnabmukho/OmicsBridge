# OmicsBridge

OmicsBridge is a cross-modal multi-omics model trained on **TCGA-HNSC only** (head and neck squamous cell
carcinoma). Given any one omics layer, or any combination of layers, it predicts the others:

- **GEN**: somatic mutations
- **CNV**: copy number
- **METH**: DNA methylation (promoter and gene body)
- **EXPR**: gene expression

It covers all 50 input→output tasks, and every prediction is returned in the original data format: TPM,
beta values, CNV states, and mutation probabilities or 0/1 calls.

The design was inspired by [TMO-Net](https://github.com/FengAoWang/TMO-Net), but nothing was copied.
Every design choice was made for a small, single-cancer cohort, where dataset size, not GPU memory, is
the limiting factor.

> **Headline (frozen test set, n = 94; every model, including the baselines, trained on the same 400 patients).**
>
> - **OmicsBridge beats ridge on every per-gene metric, in both tiers.** Tier-1 (14 tasks) medians:
>   - expression r 0.576 vs 0.563;
>   - methylation r: promoter 0.683 vs 0.672, body 0.644 vs 0.636;
>   - CNV: ρ 0.602 vs 0.565, balanced accuracy 0.397 vs 0.370;
>   - mutation AUROC 0.619 vs 0.597.
>
>   Tier-2 (36 tasks with fewer inputs): expression r 0.283 vs 0.238, promoter methylation r 0.415 vs 0.358.
> - **Primary task** (GEN+CNV+METH → EXPR): per-gene r is **0.667** in log2TPM, and 97% of genes have r > 0.3.
> - **Ridge still leads on per-patient expression correlation** (0.880 vs 0.861). That is a per-sample
>   profile-shape metric, which even the cohort mean scores 0.77 on.
> - **What changed.**
>   1. Cis-aware heads give each target gene its own multi-omic values, with an exome-aware mutation channel.
>   2. Final predictions blend the network ensemble with a closed-form RidgeCis model. One blend weight is
>      chosen per tier and target modality, on validation only.
>   3. Both ideas won the 25-model architecture benchmark (`results/arch_bench.md`).

---

## 00. Which OmicsBridge approach is best, and how it compares with TMO-Net, MOGONET and 10 other models (Dec 11, 2026)

Four new pipeline steps (`scripts/21`–`24`). Every model is trained on the same 400 development patients, every
choice is made on validation (340 / 60), and the 94 test patients are scored once by the same evaluation code.
Full tables: [results/variants/variant_selection.md](results/variants/variant_selection.md),
[results/bench/BENCHMARK_REPORT.md](results/bench/BENCHMARK_REPORT.md),
[results/bench/clinical_benchmark.md](results/bench/clinical_benchmark.md).

### 00.1 Step 21: choosing the best OmicsBridge approach (validation only; the test set is not used)

The comparison covers 14 variants, all trained on the same 340 patients and scored on all 50 tasks:
- transformer and multi-autoencoder, each as 1 seed or a 5-seed ensemble;
- each of those with or without per-gene cis heads;
- the 10-network ensembles;
- RidgeCis and plain ridge;
- two RidgeCis + network blends.

The blend weights are themselves tuned on validation, so every variant was scored by repeated 2-fold
**cross-fitting inside the validation set**: weights were chosen on one half and the variant was scored on the other,
over 10 random halvings.

| variant | overall criterion | Tier 1 | Tier 2 |
|---|---:|---:|---:|
| **Blend: Ensemble+cis ×10 + RidgeCis (final)** | **0.377** | **0.399** | **0.356** |
| Blend: Ensemble ×10 (no cis) + RidgeCis | 0.376 | 0.397 | 0.355 |
| Ensemble+cis ×10 (networks only) | 0.371 | 0.391 | 0.351 |
| Multi-AE+cis ×5 | 0.368 | 0.388 | 0.347 |
| Transformer+cis ×5 | 0.366 | 0.386 | 0.346 |
| RidgeCis (closed form) | 0.362 | 0.383 | 0.340 |
| Ridge | 0.355 | 0.375 | 0.336 |
| best single network (Transformer+cis ×1) | 0.355 | 0.376 | 0.333 |

Criterion: median per-gene Spearman, averaged over tasks and modalities.

**The published design is the best approach.** It scores higher than every other variant in 19–20 of the 20
validation halves and in 55–74 of the 76 (task, target) pairs (Wilcoxon p ≤ 1e-4 against every variant).
Each ingredient adds something:
- ensembling over single seeds: +0.01;
- cis heads: +0.006;
- the RidgeCis blend over networks alone: +0.006.

Figures: `figures/variants/01_variant_ranking.png`, `02_variant_by_modality.png`, `03_variant_task_heatmap.png`,
`04_blend_weight_curves.png`.

### 00.2 Steps 22–23: cross-omics benchmark, 50 tasks, test n = 94

The new models are VAE, denoising AE, MLP, PLS regression and random forest; the autoencoder now covers all 50
tasks. TMO-Net and the GNN were refitted with their validation-chosen settings, and all predictions were saved for
paired statistics.

Tier-1 medians (14 tasks):

| model | EXPR r | METH prom. r | METH body r | CNV ρ | CNV bal. acc. | GEN AUROC | avg. rank (95 blocks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **OmicsBridge (final)** | **0.576** | **0.684** | **0.646** | **0.597** | 0.381 | 0.620 | **2.26** |
| PLS regression | 0.551 | 0.670 | 0.633 | 0.565 | 0.374 | 0.592 | 4.11 |
| Ridge | 0.563 | 0.672 | 0.636 | 0.563 | 0.367 | 0.597 | 4.39 |
| MLP | 0.484 | 0.616 | 0.579 | 0.483 | 0.385 | **0.627** | 4.91 |
| VAE | 0.460 | 0.625 | 0.588 | 0.494 | **0.390** | 0.619 | 5.36 |
| Autoencoder | 0.454 | 0.602 | 0.560 | 0.412 | 0.347 | 0.612 | 5.81 |
| Denoising AE | 0.452 | 0.622 | 0.582 | 0.413 | 0.343 | 0.614 | 6.05 |
| GNN (patient graph) | 0.414 | 0.570 | 0.533 | 0.484 | 0.380 | 0.596 | 7.39 |
| TMO-Net | 0.504 | 0.642 | 0.596 | 0.497 | 0.316 | 0.500 | 7.68 |
| Random forest | 0.419 | 0.543 | 0.497 | 0.345 | 0.259 | 0.609 | 8.19 |
| kNN | 0.379 | 0.506 | 0.471 | 0.296 | 0.306 | 0.568 | 9.85 |

Statistics:
- **Ranks:** Friedman χ² = 399, p = 2e-79. The Nemenyi critical difference is 1.55, so OmicsBridge's rank of 2.26
  is significantly better than every other model's.
- **Gene by gene within each task** (paired Wilcoxon, BH-FDR 5%), OmicsBridge is significantly better in this many
  of 95 (task, target) comparisons:

  | vs | better | worse |
  |---|---:|---:|
  | TMO-Net | 95 | 0 |
  | kNN | 94 | 0 |
  | GNN | 85 | 4 |
  | Ridge | 81 | 9 |
  | VAE | 76 | 8 |
  | PLS | 74 | 19 |
  | Autoencoder | 73 | 5 |
  | Random forest | 71 | 10 |
  | Denoising AE | 70 | 9 |
  | MLP | 68 | 10 |

- **Paired patient bootstrap** (B = 500) of the Tier-1 expression median: the OmicsBridge lead is above zero for
  every model. It is smallest over Ridge (+0.016, 95% CI 0.012–0.019) and PLS (+0.020, 0.014–0.026); over TMO-Net
  it is +0.084 (0.068–0.098).

**Where OmicsBridge does not win:**
- the VAE and the MLP have slightly higher Tier-1 CNV balanced accuracy and mutation AUROC;
- PLS and the MLP predict mutations better from three input omics (`figures/bench/08_accuracy_vs_n_inputs.png`);
- ridge and PLS have the higher per-patient expression correlation.

**Ablation on test:** RidgeCis alone matches the final model on Tier-1 expression and methylation, but the blend
is clearly better on Tier 2 (expression r 0.282 vs 0.258) and on mutations.

Figures: `figures/bench/`
- `01_tier_medians_all_metrics.png`
- `02_bootstrap_ci_tier1.png`
- `03_per_task_heatmaps.png`
- `04_average_rank_cd.png`
- `05_gene_level_win_tie_loss.png`
- `06_per_gene_distributions.png`
- `07_primary_task_per_gene_scatter.png`
- `08_accuracy_vs_n_inputs.png`
- `09_omicsbridge_ablation_test.png`

### 00.3 Step 24: clinical endpoints (test AUROC)

One endpoint definition and one patient set were used for every method. MOGONET is a classifier, so it is
compared here.

| method | death ≤ 2 y (n = 35) | HPV p16 (n = 18) | new tumour event (n = 94) | nodal N+ (n = 79) | mean |
|---|---:|---:|---:|---:|---:|
| VAE embedding + LR | 0.738 | 1.000 | 0.570 | 0.573 | 0.720 |
| **OmicsBridge embedding + LR** | 0.697 | 0.987 | 0.510 | 0.597 | 0.698 |
| TMO-Net embedding + LR | 0.639 | 0.961 | 0.554 | 0.579 | 0.683 |
| PCA-50 + LR | 0.673 | 0.987 | 0.465 | 0.591 | 0.679 |
| PCA-50 + random forest | 0.680 | 0.948 | 0.544 | 0.488 | 0.665 |
| PCA-50 + RBF-SVM | 0.677 | 0.987 | 0.465 | 0.505 | 0.659 |
| MOGONET | 0.520 | 0.935 | 0.499 | 0.669 | 0.656 |

**No clinical difference is statistically significant.** In the paired bootstrap against the OmicsBridge
embedding, p ranges from 0.06 to 0.98, with only 18–94 test patients per endpoint. OmicsBridge is built for
cross-omics translation; for these endpoints its embedding is on par with PCA, TMO-Net, MOGONET and a VAE.

Figures: `figures/bench/10_clinical_auroc.png`, `11_clinical_rank.png`.

### 00.4 Is OmicsBridge over-performing? Overfitting and leakage checks

- **No leakage found.** Gene filters, top-variance selection, scalers, imputation and cis-channel statistics are
  all fitted on the 340 training patients only (`scripts/05_preprocess.py`, `omicsbridge/cis.py`).
- **No sign of tuning to the test set.** The test set was scored after earlier design rounds, so this was
  checked. On the validation criterion, OmicsBridge leads ridge by +0.021 on validation and by +0.018 on test.
  A test-tuned design would show the reverse.
- **External data (step 25, `results/bench/cptac_baselines.md`): the lead is real but small.** All models were
  trained on TCGA only and applied zero-shot to 108 CPTAC-HNSC patients, which no decision ever used. Tier-1
  medians:

| model | EXPR r (TCGA → CPTAC) | METH prom. r | CNV ρ | GEN AUROC |
|---|---|---|---|---|
| OmicsBridge (final) | 0.576 → **0.404** | 0.684 → **0.476** | 0.597 → **0.436** | 0.620 → **0.565** |
| RidgeCis only | 0.574 → 0.402 | 0.684 → 0.474 | 0.591 → 0.431 | 0.592 → 0.556 |
| Ridge | 0.563 → 0.396 | 0.672 → 0.467 | 0.563 → 0.432 | 0.597 → 0.556 |
| TMO-Net | 0.504 → 0.359 | 0.642 → 0.446 | 0.497 → 0.354 | 0.500 → 0.500 |
| kNN | 0.379 → 0.263 | 0.506 → 0.361 | 0.296 → 0.188 | 0.568 → 0.514 |

  - OmicsBridge still ranks first on CPTAC. Gene by gene, it is significantly better than ridge in 67 of 95
    task–target comparisons and worse in 15; against TMO-Net the counts are 84 and 8.
  - Its margin over ridge shrinks outside TCGA: expression +0.013 → +0.008, and CNV ρ +0.034 → +0.004.
  - On CPTAC, the final model is almost identical to RidgeCis alone, so the network ensemble adds little there.
  - **Conclusion:** the TCGA-test numbers are honest, but the advantage over a well-tuned linear model is modest
    and mostly comes from the cis features. Expect about +0.01 per-gene r over ridge on new cohorts, not the
    larger TCGA gap. Every model loses about 0.15–0.20 r on CPTAC, a cohort/platform shift that no method here
    corrects.

Figure: `figures/bench/12_cptac_vs_tcga.png`.

**Reproduce** (after the pipeline in [REPLICATE.md](REPLICATE.md)):

```
python scripts/21_variant_selection.py                       # GPU, ~20 min
python scripts/22_benchmark_models.py <model> [<model> ...]  # GPU (rf: CPU); see the docstring for the model list
python scripts/23_benchmark_stats.py                         # CPU, multi-process (NCPUS), cached per model
python scripts/24_clinical_benchmark.py                      # GPU (MOGONET), ~1 h
python scripts/25_cptac_baselines.py                         # GPU, ~40 min: external zero-shot check vs baselines
```

---

## 0. December 2026: rebuilt from scratch on a GPU cluster, with a full benchmark

The whole pipeline was re-run from an empty folder on a Linux PBS cluster (NVIDIA A100, PyTorch 2.7.1 + CUDA 11.8).
Setup and job order: [REPLICATE.md](REPLICATE.md#running-on-a-linux-hpc-pbs-pro-a100--this-rebuild).

- **Data:** everything was re-downloaded from GDC and UCSC Xena, and every GDC file was md5-checked.
- **Same cohort and split as before:** the 494 complete patients and the committed split (340 / 60 / 94) are unchanged.
- **Same recipe as before:** the 10-member cis ensemble (5 transformer + 5 multi-AE seeds), the RidgeCis blend
  chosen on validation, and a refit on 400 patients.
- **Test set:** scored once.

**The published results reproduce.**

- **On validation:**
  - Tier-1 mean per-gene Spearman is 0.3869 (published 0.3867);
  - without cis heads it is 0.3801 (published 0.3802).
- **On test:** the Tier-1 numbers are in the table below.
- **Primary task** (GEN+CNV+METH → EXPR):
  - per-gene r is 0.666 in log2TPM (published 0.667);
  - 96.8% of genes have r > 0.3;
  - median predicted/observed spread is 0.77.
- **CPTAC zero-shot:** expression r 0.404 (published 0.403), promoter methylation r 0.476 (published 0.476).
- **Blend weights chosen on validation:** EXPR 0.6 and METH 0.5 are identical to the published ones; CNV is 0.9
  (published 0.7) and GEN is 0.0 (published 0.1). The heavier CNV weight probably explains the slightly lower
  CNV balanced accuracy.
- **Tried and rejected:** a modified closed-form component (per-modality multiple-kernel ridge with per-gene
  leave-one-out penalties and an arm-local stage) was worse than the published RidgeCis on validation, so it was
  dropped and is not part of the code. The published design stays final.

### 0.1 Benchmark: OmicsBridge vs TMO-Net, MOGONET, classical ML and deep-learning models

**Protocol.** All models are compared on the same split and inputs, using each model's own code:

- **Classical ML:** ridge, kNN, cohort-mean floor.
- **Deep learning:** vanilla autoencoder, **TMO-Net** (authors' code), and the new **graph neural network**
  (§0.2).
- **Same protocol for every model:**
  - hyper-parameters and epochs are chosen on validation;
  - every model is refit on the same 400 patients;
  - the test set (n = 94) is scored once.
- **MOGONET** (authors' code) is a classifier, so it is compared on the clinical endpoints.

Full tables: [results/benchmark_summary.md](results/benchmark_summary.md) and [results/benchmark_table.md](results/benchmark_table.md).

**Tier 1, median over 14 tasks (test):**

| Model | EXPR gene r | METH prom. r | METH body r | CNV bal. acc | CNV gene ρ | GEN AUROC | EXPR patient r |
|---|---|---|---|---|---|---|---|
| **OmicsBridge (rebuilt)** | **0.576** | **0.684** | **0.646** | **0.381** | **0.597** | 0.620 | 0.861 |
| OmicsBridge (published) | 0.576 | 0.683 | 0.644 | 0.397 | 0.602 | 0.619 | 0.861 |
| Ridge | 0.563 | 0.672 | 0.636 | 0.370 | 0.566 | 0.597 | **0.880** |
| TMO-Net | 0.502 | 0.641 | 0.594 | 0.317 | 0.496 | 0.500 | 0.871 |
| GNN (patient graph) | 0.433 | 0.562 | 0.526 | 0.372 | 0.490 | 0.595 | 0.820 |
| Vanilla AE | 0.396 | 0.584 | 0.542 | 0.323 | 0.320 | **0.644** | 0.843 |
| kNN | 0.379 | 0.506 | 0.471 | 0.306 | 0.297 | 0.568 | 0.834 |
| Cohort mean (floor) | – | – | – | 0.250 | – | 0.500 | 0.768 |

**Tier 2, median over 36 tasks with fewer inputs (test):**

| Model | EXPR gene r | METH prom. r | METH body r | CNV bal. acc | CNV gene ρ | GEN AUROC |
|---|---|---|---|---|---|---|
| **OmicsBridge (rebuilt)** | **0.282** | **0.407** | **0.360** | **0.374** | **0.571** | **0.624** |
| Ridge | 0.238 | 0.358 | 0.321 | 0.368 | 0.563 | 0.607 |
| GNN (patient graph) | 0.211 | 0.341 | 0.299 | 0.370 | 0.461 | 0.599 |
| kNN | 0.209 | 0.349 | 0.300 | 0.290 | 0.292 | 0.571 |
| TMO-Net | 0.203 | 0.353 | 0.304 | 0.317 | 0.462 | 0.500 |

**Per-task wins.** Each target modality has 19 tasks (7 Tier-1 + 12 Tier-2).

- **vs TMO-Net and kNN:** OmicsBridge wins all 19 on every per-gene expression and methylation metric.
- **vs ridge:**
  - expression: 19/19;
  - methylation: promoter 18/19, body 15/19;
  - CNV: ρ 16/19, balanced accuracy 16/19;
  - mutations: 17/19.
- **Vanilla AE:** it has the best Tier-1 mutation AUROC (0.644 vs 0.620).

**What the benchmark shows.**

- **OmicsBridge is the best model on every per-gene metric in both tiers,** except the vanilla AE's Tier-1
  mutation AUROC.
- **Ridge keeps the per-patient expression lead.** That metric is dominated by the shared expression profile:
  even the cohort mean scores 0.77 on it.
- **TMO-Net's mutation AUROC is exactly 0.500 in every task.** Its Gaussian decoder outputs one near-constant
  value for every gene.

![cross-omics benchmark](figures/benchmark/cross_omics_benchmark.png)

![per-task comparison](figures/benchmark/per_task_vs_baselines.png)

**Clinical endpoints (test AUROC, 95% bootstrap CI).**

- **What is compared:**
  - OmicsBridge: the label-agnostic patient embedding plus a logistic-regression probe;
  - PCA-50 of the raw omics, with the same probe;
  - MOGONET, a 4-omics GCN + VCDN classifier trained end to end on each label.
- **Protocol:** every method is fitted on the 400 development patients and scored on test.

| Endpoint | OmicsBridge embedding | PCA-50 raw omics | MOGONET |
|---|---|---|---|
| HPV p16 (n_test = 18) | 0.948 | 1.000 | 0.935 |
| Nodal N+ (85; MOGONET 79) | 0.602 | 0.603 | **0.695** |
| Death within 2 years (35) | 0.697 | **0.707** | 0.388 |
| New tumour event (94) | 0.510 | 0.465 | 0.499 |

- **MOGONET wins on nodal N+ only.** The published run gave 0.77; this run gives 0.695.
- **The embedding and PCA beat MOGONET on 2-year death.**
- **New tumour event is at chance level for all three methods.**
- **The test sets are small,** so the confidence intervals are wide: see the figure.

![clinical endpoints](figures/benchmark/clinical_endpoints.png)

**Architecture benchmark (25 models on the 3→1 tasks; train 340 / val 60 / test 94).** This was re-run on the
rebuilt data.

- **Cis-aware models and RidgeCis blends lead on expression, methylation and CNV.**
- **Generic deep families are below ridge:** MLP, self-normalising net, mixture of experts, TabM and dual
  autoencoders.

![architecture benchmark](figures/benchmark/architecture_benchmark.png)

### 0.2 New: graph-based deep-learning model (`scripts/20_gnn_baseline.py`)

**GraphOmics-GNN** is a graph neural network for cross-omics translation, trained once per task on all 50 tasks.

- **Graph:**
  - one node per patient (all 494, transductive like MOGONET);
  - each patient is joined to its k nearest neighbours by cosine similarity of the task's **input** omics;
  - target omics never enter the graph or the node features, and test labels are never used.
- **Model:** a 512-d input layer, then two GraphSAGE-style message-passing layers
  (self + normalised-neighbour transform, LayerNorm, residual, dropout), then per-modality output heads.
- **Losses:** the same as the vanilla autoencoder.
- **Protocol:**
  - k ∈ {10, 20} and the epoch are chosen on validation;
  - the model is refit on 400 patients and scored once on test.
- **Choices and results:** `results/gnn_val.json`, `results/gnn_test_refit400.json`.

**Results.**

- **vs vanilla AE and kNN:**
  - better on expression, methylation and CNV;
  - CNV balanced accuracy 0.372, level with ridge.
- **Below ridge and OmicsBridge on per-gene correlations.**
- **Why:** with n = 400, neighbourhood smoothing over similar patients mostly recovers the shared
  (cohort-level) signal. Gene-specific linear and cis relations, which ridge and OmicsBridge's cis heads
  capture, carry most of the per-gene accuracy.

> The numbers in sections 7.1–7.6 below are those of the **published** run (commit 89f6b8b). The figures under
> `figures/final/` and the result files under `results/` now come from this rebuild. The two agree to within the
> differences listed above.

---

## 1. What changed from the original specification (and why)

| Spec | What was done | Why |
|---|---|---|
| TensorFlow/Keras | **PyTorch 2.14 (CUDA 12.6)** | TensorFlow has not supported GPUs on native Windows since 2.10, and 2.10 does not run on Python 3.13. The user chose PyTorch. |
| "3⁴ − 3 = 78 tasks" | **50 tasks** (14 Tier-1 + 36 Tier-2) | The stated rule (S ≠ ∅, O ≠ ∅, S ∩ O = ∅) gives 3⁴ − 2·2⁴ + 1 = 50. The code builds the list with `itertools` and checks the count. |
| Train on 340, select on 60 | **All choices made on 340/60, then every model refitted on all 400** (user request) | More training data at n ≈ 400. The 94 test patients stay frozen; CPTAC is external validation only. |
| CPTAC "limited or no methylation" | **Methylation is available**: EPIC array, 108 patients | Verified through the GDC API. External validation uses probes shared by EPIC and 450K (93%). |
| Keep lncRNAs (user request) | All 59,292 GENCODE v36 genes are kept in the expression matrix | lncRNAs compete for the top-5,000 variable genes on equal terms. |
| TMO-Net / MOGONET benchmarks | **Run on the identical split** (§7.4, §7.6) using the authors' code | TMO-Net was trained from scratch on HNSC; its released pan-cancer weights use a different feature space. MOGONET is a classifier, so it is compared on the clinical endpoints. |

## 2. Data (TCGA-HNSC only)

| Layer | Source | Processing |
|---|---|---|
| Mutation | GDC *Masked Somatic Mutation* (ensemble MAF) | Protein-altering classes only: Missense, Nonsense, Frame_Shift_Del/Ins, In_Frame_Del/Ins, Splice_Site, Translation_Start_Site, Nonstop. Produces a binary matrix plus a variant-count matrix. |
| CNV | GISTIC2 `all_thresholded.by_genes` (Broad Firehose via UCSC Xena) | States −2…+2 |
| Methylation | GDC *Methylation Beta Value*, Illumina **450K** | Region-aware gene level (below) |
| Expression | GDC *STAR – Counts*, `tpm_unstranded`, GENCODE v36 | log2(TPM+1); per-sample TPM sums checked (median 999,997) |

- **Sample rules:** primary tumour (`01`) only, one sample per patient, FFPE excluded. (All 450 FFPE
  records are vial-Z placeholders; none were used.)
- **Gene names:** current HGNC symbols (`omicsbridge/genes.py`).
- **Methylation, region-aware.** Probe annotation comes from the Illumina 450K manifest v1.1 (GEO
  GPL13534); the probe→gene table is in `data/annotation/`. For each gene:
  - *promoter* = mean beta of probes annotated TSS1500, TSS200, 5′UTR or 1stExon;
  - *gene body* = mean beta of Body probes.

  They are kept as **two separate matrices**, because promoter methylation correlates negatively with
  expression while body methylation has a positive tail; pooling them would cancel the signal. Beta is
  converted to **M-values**, M = log2(β/(1−β)), with β clipped to [0.001, 0.999].

**Cohort and split.**

| Group | Patients | Role |
|---|---|---|
| Complete patients (all four layers) | 494 | |
| Development set | **400** (340 train + 60 validation) | All decisions made on the 340/60 split; the final models are trained on all 400. |
| Test set | **94** | Frozen; never used for any decision. |
| CPTAC-HNSC | **108** | External validation only. |

The patient lists are in `data/splits.json`. QC details and figures: **[QC_REPORT.md](QC_REPORT.md)**.

## 3. Model space

Filters and scalers are fitted on the 340 training patients (`scripts/05_preprocess.py`) and saved in
`artifacts/scalers.npz` and `artifacts/transform_config.json`.

| Block | Features | Transform |
|---|---|---|
| EXPR | top-5,000 variable genes after removing genes with log2TPM < 1 in ≥ 90% of patients | z-score of log2(TPM+1) |
| METH promoter / body | top-5,000 each | z-score of M-value |
| CNV | top-5,000 variable | input: state / 2; target: 5 classes |
| GEN | 371 genes mutated in ≥ 3% of patients | 0/1 |

## 4. Architecture

OmicsBridge is an **ensemble of two task-conditioned architectures** that share one interface:
`model(x, roles)`, where `roles` marks each modality as input / target / unused / masked.

```
 (A) Transformer bridge (omicsbridge/model.py)        (B) Multi-autoencoder bridge (omicsbridge/mae.py)
 each omics → linear → 8 tokens × 64-d                each omics → its own VAE encoder → (μ_m, σ_m)
 + modality / role / slot embeddings                  product-of-experts over the INPUT modalities
 2-layer Transformer mixes the tokens                 → one shared latent z (128-d)
 per-omics decoder heads                              per-omics decoders z → omics
                                                      + KL + cross-modal InfoNCE latent alignment
                    \                                   /
                     +  linear skip path (both models): Σ_inputs rank-128 linear map,
                        INITIALISED FROM CLOSED-FORM RIDGE (omicsbridge/ridge_init.py)
                     +  CIS HEADS (omicsbridge/cis.py): for target gene g, g's own values in the
                        INPUT omics → per-gene linear map + small shared MLP (gene-embedding conditioned)
```

**Cis heads (`omicsbridge/cis.py`, `CisBridge`).**

- **Inputs per target gene g.** g's own values in the other omics, taken from the full processed
  matrices rather than only the top-5000 model-space columns:
  - EXPR target: CNV_g, promoter and body M-values, mutation;
  - METH target: CNV_g, log2TPM_g, mutation;
  - CNV target: log2TPM_g, promoter and body M, mutation;
  - GEN target: log2TPM_g, CNV_g, promoter and body M.
- **Task gating.** A channel is used only if its source omics is an input of the current task, so one
  model still serves all 50 tasks. Missing genes are flagged rather than imputed.
- **Initialisation.** Each gene's cis weights start from a closed-form ridge fit to 5-fold out-of-fold
  ridge residuals, on the training split only. They are trained at 10× the base learning rate.
- **Statistics.** Feature means and SDs come from the 340 TCGA training patients
  (`artifacts/cis_stats_v2.npz`) and are reused unchanged for CPTAC.
- **Mutation channel (exome-aware).** The MAF is whole-exome, so only protein-coding genes are assayed.
  - A coding gene with no mutation in the MAF is treated as *assayed wild-type* (0, flag 1).
  - lncRNA, miRNA, pseudogene and other non-coding targets are *not assayed* (flag 0), never "wild-type".
  - About 20% of coding targets had been wrongly flagged as missing before this fix.
  - lncRNAs remain as targets and inputs. Only the mutation channel treats them as unmeasured.

**Final prediction = ridge blend (`omicsbridge/ridge_cis.py`, `ensemble.blend_ridge`).**

- **RidgeCis (closed form, any of the 50 tasks).**
  - Dual ridge on the task's inputs, with the validation-chosen alpha.
  - Plus a per-gene cis correction, fit on 5-fold out-of-fold ridge residuals.
- **The final output** is `w · RidgeCis + (1 − w) · network ensemble`.
  - One weight per (tier, target modality), chosen on validation (`results/blend_val.json`).
  - Weights: CNV 0.7, expression 0.6, methylation 0.5 (Tier 1) / 0.3 (Tier 2), mutation 0.1 / 0.3.
- **On validation the blend beats both parts in all 8 (tier, modality) cells.** For example, Tier-1
  expression scores 0.507, vs 0.496 for the networks alone and 0.498 for RidgeCis alone.
- **This is how ridge is adopted.** Ridge's linear accuracy and the networks' non-linear and few-input
  strengths are complementary, so their errors partly cancel.

**Why cis heads and the blend.** A benchmark of 12 model families (25 models including dual AEs and blends) (`scripts/13_arch_bench.py`,
`results/arch_bench.md`) tested which design predicts best. All families got the same split and
inputs, with no tuning.

- **Families tested:**
  - ridge and RBF kernel ridge;
  - MLP, residual MLP, self-normalising net;
  - TabM BatchEnsemble, mixture of low-rank experts;
  - ridge + residual networks;
  - three cis-aware variants;
  - **dual autoencoders**: input and target encoders sharing one latent space, with cross-reconstruction
    and latent alignment. Tested standalone, as a residual on ridge, and as a residual on ridge+cis;
  - closed-form RidgeCis, and validation-weighted blends of RidgeCis with every network.
- **Dual AEs on their own are the weakest family** (expression r 0.399). As a residual on ridge+cis they
  are competitive (0.569).
- **The best models are RidgeCis + cis-network blends.** Test results vs ridge:
  - expression 0.584 vs 0.556;
  - promoter methylation 0.680 vs 0.661;
  - CNV ρ up to 0.612 vs 0.592.
- **Flexible networks did not help at n = 340.** Plain deep networks were worse than ridge, and
  residual networks on top of ridge stopped improving after 2–3 epochs.
- **Only cis-aware models beat ridge.** They won on expression, methylation and CNV:
  - test expression r 0.576 vs 0.556;
  - promoter methylation 0.675 vs 0.661;
  - CNV ρ 0.609 vs 0.592.
- **Conclusion.** What limited accuracy was missing biological structure: top-5000 selection hides a
  gene's own CNV and methylation from its expression. Depth was not the limit.

- **Final model.** 5 seeds of (A) plus 5 seeds of (B), each refitted on 400 patients.
- **Per-target checkpoints.** For each target modality, each member uses the checkpoint whose epoch
  was best for that modality on validation.
- **Combining members.** Predictions are averaged: z-scores for EXPR and METH, probabilities for CNV
  and GEN. The member list is in `artifacts/final_spec.json`.
- **Size and memory.** Each member has 45–87M parameters and uses at most 1.7 GB of GPU memory on the
  RTX 4060 (8 GB).
- **Masked denoising (Tier 3).** With probability 0.5, 25–50% of each input modality's genes are
  zeroed and must be reconstructed.

### Where the first version fell short, and what fixed it (all measured on validation, n = 60)

Score: mean per-gene Spearman over the 14 Tier-1 tasks. The ridge reference is 0.376.

| Step | Diagnosis | Fix | Val Tier-1 | Primary gene r |
|---|---|---|---|---|
| v1 | Bottleneck blurs gene-specific (cis) relations; mutation and CNV heads overfit by epoch 4 | smaller model, head dropout, label smoothing, linear skip path | 0.347 | 0.591 |
| v2 | **One global checkpoint** (epoch 8), while targets peak between epoch 2 (GEN) and epoch 18 (EXPR) | stop on the per-gene *metric*; save a checkpoint **per target modality** | 0.363 | 0.602 |
| v3 | Skip path starts from zero and SGD never reaches the ridge optimum at n = 340 | **ridge-initialised skip** (starts at ridge level), lr 1e-4 | 0.368 | 0.643 |
| v4 | Single-seed variance; transformer and multi-AE make different errors | **ensemble of 5 transformer + 5 multi-AE seeds** | **0.380** | 0.643 |
| v5 | Only 340 of 400 development patients used for weights | **refit on all 400** at the validation-chosen epochs | (test only) | |
| v6 | Top-5000 feature selection hides each gene's own cis signal | **cis heads** on all 10 members (same configs and seeds) | 0.387 | 0.657 |
| v7 | Networks still trail ridge on linear signal | exome-aware mutation channel; **validation-weighted blend with closed-form RidgeCis** | **beats both parts in all 8 cells** | |

On its own, the multi-autoencoder (B) is slightly weaker than (A) (0.344–0.363). It preserves variance
best (spread ratio up to 0.98), and it improves the ensemble.

## 5. The 50 tasks

Each modality is an *input*, a *target* or *unused*. A task needs at least one input and at least one
target. `omicsbridge/tasks.py` generates all valid role assignments with `itertools.product` and checks
there are 50.

- **Tier 1** (14 tasks, every modality used): 4× 1→3, 4× 3→1, 6× 2→2. The primary task is
  **GEN+CNV+METH → EXPR**.
- **Tier 2** (36 tasks, one or two modalities unused): auxiliary results.
- **Sampler:** each epoch uses all 14 Tier-1 tasks plus a rotating random 16 of the Tier-2 tasks, with
  the same expected number of samples per active task.

## 6. Predictions in native formats: `predict_native()`

```python
from omicsbridge.predict import predict_native          # uses the final ensemble (artifacts/final_spec.json)
out = predict_native("GEN+CNV+METH->EXPR", ["TCGA-BA-4074", "TCGA-CV-5966"])
out["EXPR_tpm"]                    # patients × genes, TPM (also "EXPR_log2tpm")
predict_native("GEN+CNV+EXPR->METH", ids)["METH_promoter_beta"]   # beta; also "METH_body_beta"
predict_native("GEN+METH+EXPR->CNV", ids)["CNV_state"]            # integers −2…+2; "CNV_prob" = 5-class probs
predict_native("CNV+METH+EXPR->GEN", ids)["GEN_binary"]           # 0/1; "GEN_prob"
```

How each modality is converted back, using only saved artifacts:

| Modality | Inverse transform |
|---|---|
| EXPR | z → log2TPM = z·sd + mean → TPM = 2^x − 1, clipped at ≥ 0 |
| METH | z → M → β = 2^M / (1 + 2^M) |
| CNV | state = argmax over 5 classes − 2 |
| GEN | p ≥ per-gene threshold |

GEN thresholds are chosen per gene on out-of-sample validation predictions (Youden's J) and stored in
`artifacts/gen_thresholds.json`. Native prediction matrices for the four 3→1 tasks are in
`results/predictions/tcga_test/` and `results/predictions/cptac_hnsc/`.

## 7. Results

**Which space each figure uses:** loss curves are in model space. Per-gene and per-patient metrics,
heatmaps and benchmarks are in native space (TPM, log2TPM or beta). Modality importance uses
model-space per-gene Spearman.

### 7.1 Training

Training details:

- **Settings:** AdamW (learning rate 1e-4, weight decay 0.05), 5-epoch warm-up.
- **Losses (model space):**
  - EXPR/METH: MSE plus 0.5 × (1 − per-gene Pearson);
  - CNV: class-weighted cross-entropy with 0.1 label smoothing, plus an ordinal term;
  - GEN: BCE with prevalence-balanced positive weights, capped at 5.
- **Per-target best epochs on validation:**
  - GEN 5–7 (the mutation head saturates first and then overfits);
  - EXPR and METH about 12–16;
  - CNV up to about 29.

Logs:

- **Representative member:** `logs/r1_tf_ridge_lr1e4/` (validation-based). Its 400-patient refit is in
  `logs/final/`, but that refit's "val" columns are in-sample.
- **Other files:** per-run `epochs.csv` and `task_losses.csv`, TensorBoard in `logs/tensorboard/`.
- **Loss-curve figures** for every task, with saturation epochs: `figures/final_340ref/` (out-of-sample).

### 7.2 The per-gene vs per-patient problem (previous attempt's failure mode)

Primary task, test, native log2TPM (`figures/final/primary_task_diagnostics.png`):

| | Per-gene Pearson r (median) | Per-patient r | Genes with r > 0.3 |
|---|---|---|---|
| Cohort-mean predictor | undefined (≈ 0) | 0.835 | 0% |
| OmicsBridge (first version) | 0.571 | 0.885 | 92.9% |
| OmicsBridge (ensemble, no cis) | 0.631 | 0.894 | 96.2% |
| OmicsBridge (cis heads) | 0.649 | 0.896 | 96.6% |
| **OmicsBridge (final: cis + RidgeCis blend)** | **0.667** | **0.906** | **96.9%** |

- **No mean collapse:** the predicted/observed spread has a median of **0.77**. That is lower than the 0.88 of
  the networks alone: blending with ridge shrinks spread a little in exchange for higher per-gene
  correlation.
- **Low-expressed genes are handled:** per-gene r is flat across expression quartiles (0.63 / 0.66 /
  0.65 / 0.65 from lowest to highest).
- **Why per-patient r misleads:** the cohort-mean predictor already scores 0.835 per patient.

![diagnostics](figures/final/primary_task_diagnostics.png)

### 7.3 Modality importance (test, `figures/final/modality_importance.png`)

| Rank | Predictability (as target) | Informativeness (gain when added as input) |
|---|---|---|
| 1 | CNV 0.456 | **EXPR +0.184** |
| 2 | METH 0.450 | METH +0.179 |
| 3 | EXPR 0.448 | CNV +0.026 |
| 4 | GEN 0.080 | GEN −0.008 |

- **EXPR carries the most cross-modal information in HNSC, with METH a close second.** Adding EXPR
  improves METH by +0.328, and adding METH improves EXPR by +0.339. Together they explain CNV through
  gene dosage (+0.18 to +0.21).
- **CNV is the most predictable target** (recurrent 3q / 9p / 11q arm events), but adds little as input.
- **Mutations are barely predictable and add nothing as input** (about 99% sparse).

![importance](figures/final/modality_importance.png)

### 7.4 Benchmark (test, n = 94; all models trained on the same 400 patients)

Full tables: **[results/benchmark_table.md](results/benchmark_table.md)**. The 340-patient reference
is in `results/ref340/`.

**Tier 1, median over 14 tasks:**

| Model | EXPR gene r (TPM) | EXPR patient r | METH prom. gene r | METH body gene r | CNV bal. acc | CNV gene ρ | GEN AUROC |
|---|---|---|---|---|---|---|---|
| Cohort mean (floor) | – | 0.768 | – | – | 0.250 | – | 0.500 |
| kNN | 0.379 | 0.834 | 0.506 | 0.471 | 0.306 | 0.297 | 0.568 |
| Vanilla AE | 0.395 | 0.837 | 0.561 | 0.518 | 0.323 | 0.321 | **0.641** |
| Ridge | 0.563 | **0.880** | 0.672 | 0.636 | 0.370 | 0.565 | 0.597 |
| **OmicsBridge** | **0.576** | 0.861 | **0.683** | **0.644** | **0.397** | **0.602** | 0.619 |

**Tier 2, median over 36 tasks** (fewer inputs; the vanilla AE was trained for Tier 1 only):

| Model | EXPR gene r | METH prom. gene r | METH body gene r | CNV bal. acc | CNV gene ρ | GEN AUROC |
|---|---|---|---|---|---|---|
| Ridge | 0.238 | 0.358 | 0.320 | 0.368 | **0.563** | 0.607 |
| **OmicsBridge** | **0.283** | **0.415** | **0.368** | **0.378** | **0.571** | **0.622** |

**Effect of each improvement on the test set** (Tier-1 medians; the 340-patient models were evaluated
for reference only and were not used for any decision):

| | EXPR gene r | METH prom. r | CNV bal. acc | CNV ρ | GEN AUROC |
|---|---|---|---|---|---|
| First version (single model, 340) | 0.470 | 0.631 | 0.388 | 0.481 | 0.583 |
| Ensemble (340) | 0.526 | 0.637 | 0.399 | 0.549 | 0.623 |
| Ensemble refit (400) | 0.534 | 0.648 | 0.406 | 0.556 | 0.622 |
| + cis heads, refit (400) | 0.550 | 0.663 | **0.410** | 0.570 | 0.619 |
| **+ RidgeCis blend, exome-aware cis (final)** | **0.576** | **0.683** | 0.397 | **0.602** | 0.619 |

**TMO-Net on the identical split** (`scripts/16_tmonet_baseline.py`). This uses the authors' unmodified model
and training loop (`external/TMO-Net`). It was trained from scratch on the 400 development patients; lr and
epochs were chosen on validation (lr 1e-4, 70 epochs). Test, Tier-1:

| | EXPR gene r | METH prom. / body r | CNV bal. acc | CNV ρ | GEN AUROC |
|---|---|---|---|---|---|
| TMO-Net | 0.504 | 0.638 / 0.594 | 0.319 | 0.535 | 0.500 |
| Ridge | 0.565 | 0.672 / 0.636 | 0.386 | 0.597 | 0.616 |
| **OmicsBridge** | **0.576** | **0.683 / 0.644** | **0.412** | **0.613** | 0.619 |

TMO-Net's Gaussian decoder produces a near-constant mutation output (AUROC 0.50). Caveat: TMO-Net is
designed for pan-cancer pretraining, so it is disadvantaged at n = 400. See `results/benchmark_table.md` for all 50 tasks.

### 7.5 External validation: CPTAC-HNSC (108 patients, zero-shot)

Harmonised with the TCGA rules (`scripts/03b_build_cptac.py`):

- **CNV:** ASCAT copy number → GISTIC-like states (an approximation).
- **Methylation:** EPIC array, shared probes only.
- **TP53:** mutated in 85% (the cohort is enriched for HPV-negative tumours).

Tier-1 medians:

| Setting | EXPR gene r | METH prom. r | METH body r | CNV bal. acc | CNV ρ | GEN AUROC |
|---|---|---|---|---|---|---|
| Zero-shot | 0.403 | 0.476 | 0.443 | 0.368 | 0.444 | 0.570 |
| Zero-shot + CPTAC input re-standardisation (label-free) | **0.410** | **0.495** | **0.461** | **0.394** | **0.460** | 0.572 |
| Single member, zero-shot (eval half, 54) | 0.338 | 0.365 | 0.334 | 0.391 | 0.408 | 0.558 |
| Single member, light fine-tune on the other 54 | 0.267 | 0.318 | 0.308 | 0.413 | 0.379 | 0.574 |

Zero-shot CPTAC per-gene r, compared with the ensemble without cis heads (`results/nocis400/`):

- **Expression** improved from 0.375 to **0.403**.
- **Promoter methylation** improved from 0.423 to **0.476**.
- **CNV balanced accuracy** fell from 0.393 to 0.368. CPTAC's CNV states are approximated from ASCAT,
  which probably makes the cis CNV channel noisier there. CNV ρ still improved (0.407 → 0.444).

The single-member rows use one network only, without the blend.

- **Per-gene signal transfers** to an independent cohort at roughly 65–75% of the TCGA level.
- **Per-patient TPM correlation does not transfer** (≈ 0.12), because absolute expression levels
  differ between cohorts.
- **Fine-tuning on 54 patients overfits.** It was not retuned on the evaluation half, to avoid leakage.

### 7.6 Embeddings carry clinical signal (minimal demo)

Logistic regression on the 64-d embedding of the first ensemble member, fitted on the 400 development
patients and scored on test (`results/clinical_demo_final.csv`, 95% bootstrap CI):

| Endpoint | Embedding AUROC | PCA-50 of raw omics | MOGONET (end-to-end) |
|---|---|---|---|
| HPV p16 (n_test = 18) | 0.99 [0.93–1.00] | 1.00 | 0.90 [0.66–1.00] |
| Nodal metastasis N+ (79–85) | 0.60 [0.46–0.73] | 0.61 | **0.77** [0.64–0.88] |
| Death within 2 years (35) | 0.67 [0.47–0.86] | 0.71 | 0.47 [0.27–0.67] |
| New tumour event (94) | 0.53 [0.41–0.66] | 0.47 | 0.51 [0.38–0.65] |

MOGONET (`scripts/17_mogonet_baseline.py`) uses the authors' code, with adjacency and epochs chosen on
validation, then a refit on 400. Its test set for nodal N+ has 79 patients (versus 85) because of label
handling. MOGONET is trained end-to-end on each label, whereas the embedding is label-agnostic plus a
linear probe. MOGONET wins on nodal N+; on the other endpoints the wide CIs overlap.

**Embedding interface:**

```python
from omicsbridge.embed import extract_embeddings
E = extract_embeddings(patient_ids, inputs=("GEN", "CNV", "METH", "EXPR"))  # any non-empty subset → DataFrame (n × 64)
```

Embeddings for all 494 patients are in `artifacts/embeddings_final.parquet`.

## 8. Short summary

- **Best omics combinations:** any input set containing **EXPR or METH**. Their mutual prediction is
  the strongest link in HNSC (per-gene r 0.63–0.65). Adding GEN or CNV on top changes results by less
  than 0.04.
- **Most important omic layer:** **EXPR**, the most informative input, closely followed by **METH**.
  CNV is the most predictable target, and GEN is the least useful layer.
- **Why per-gene correlation improved** from about 0 for a mean-collapsed model, to 0.571 in the first
  version, to **0.667** in the final model:
  1. biological filtering and per-gene z-scoring;
  2. a per-gene correlation loss;
  3. masked denoising;
  4. a ridge-initialised linear skip path;
  5. per-target checkpoint selection;
  6. a transformer + multi-autoencoder seed ensemble;
  7. refitting on all 400 development patients;
  8. cis-aware heads that give each target gene its own multi-omic values;
  9. a validation-weighted blend with closed-form RidgeCis.

## 9. Limitations

- Training n is only 400. OmicsBridge now leads ridge on every per-gene metric, but the margins are
  0.01–0.04, and ridge still has the higher per-patient expression r (0.880 vs 0.861).
- On this split OmicsBridge beats TMO-Net (authors' code, trained from scratch) on every
  cross-omics metric. For clinical prediction, a supervised MOGONET beats the linear probe on
  the embedding for nodal N+. Other published methods have not been run.
- The blend lowers the predicted/observed spread (0.77). Use the network-only ensemble
  (`ensemble.predict_all(..., blend=False)`) when variance preservation matters more than correlation. OmicsBridge's gains are in CNV and GEN, in few-input (Tier-2) tasks, and in
  flexibility.
- The final model is a 10-member ensemble, so prediction loads 10 checkpoints per target modality,
  one at a time.
- Refitted models have no held-out validation set. Their epochs and thresholds come from the 340/60
  phase.
- Gene-level methylation loses CpG-level detail, and about 35% of 450K probes are unannotated.
- CNV targets are dominated by correlated arm-level events, and CPTAC CNV states are approximated from
  ASCAT.
- Tissue source site is associated with expression PC1; it was not corrected (it is confounded with HPV
  status and subsite).

## 10. Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install numpy pandas pyarrow scipy scikit-learn matplotlib umap-learn tensorboard requests tabulate
python -I scripts/01_download_gdc.py --only MUT CLIN EXPR METH        # + GISTIC2 from tcga.xenahubs.net (see QC_REPORT)
python -I scripts/01b_sample_metadata.py && python -I scripts/01c_download_cptac.py
python -I scripts/02_build_mutation.py && python -I scripts/03_build_matrices.py
python -I scripts/04_cohort_qc.py && python -I scripts/05_preprocess.py 5000 && python -I scripts/03b_build_cptac.py
bash scripts/sweep_v7_seeds.sh        # + r1_tf_ridge_lr1e4 / r3_mae_ridge_lr1e4 from sweep_v6_ridgeinit.sh (seed 0)
python -I scripts/12_refit_400.py && cp artifacts/final_spec_400.json artifacts/final_spec.json
python -I scripts/07_baselines.py test && python -I scripts/07_baselines.py test --refit400
python -I scripts/08_evaluate.py --run final && python -I scripts/10_external_and_export.py final
python -I scripts/09_embeddings_demo.py final && python -I scripts/11_benchmark_table.py final --refit400
```

Model development history (all scored on validation): `scripts/sweep_v1.sh` … `sweep_v7_seeds.sh`,
`scripts/select_run.py` and `results/sel_*.csv`.
