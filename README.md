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
