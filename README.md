# OmicsBridge

OmicsBridge is a cross-modal multi-omics model trained on **TCGA-HNSC only** (head and neck squamous cell
carcinoma). Given any one omics layer, or any combination of layers, it predicts the others:

- **GEN**: somatic mutations
- **CNV**: copy number
- **METH**: DNA methylation (promoter and gene body)
- **EXPR**: gene expression

There is one model for all tasks, and every prediction is returned in the original data format: TPM,
beta values, CNV states, and mutation probabilities or 0/1 calls.

The design was inspired by [TMO-Net](https://github.com/FengAoWang/TMO-Net), but nothing was copied.
Every design choice was made for a small, single-cancer cohort, where dataset size, not GPU memory, is
the limiting factor.

> **Honest headline.** On the frozen test set, a well-tuned **ridge regression still beats OmicsBridge on
> per-gene correlation for continuous targets** (expression 0.556 vs 0.473, promoter methylation
> 0.661 vs 0.633, CNV per-gene ρ 0.592 vs 0.529).
>
> OmicsBridge clearly beats the cohort-mean floor, kNN and a vanilla autoencoder on most targets, and
> leads on CNV state classification (balanced accuracy 0.414 vs 0.389). It also does things ridge
> cannot do: one model covers all 50 tasks, it accepts any subset of inputs, it learns patient
> embeddings, and it supports masked-input denoising.
>
> With 340 training patients, a strongly regularised linear map is very hard to beat. See
> [Results](#7-results) and [Limitations](#9-limitations).

---

## 1. What changed from the original specification (and why)

| Spec | What was done | Why |
|---|---|---|
| TensorFlow/Keras | **PyTorch 2.14 (CUDA 12.6)** | TensorFlow has not supported GPUs on native Windows since 2.10, and 2.10 does not run on Python 3.13. The user chose PyTorch on Windows. |
| "3⁴ − 3 = 78 tasks" | **50 tasks** (14 Tier-1 + 36 Tier-2) | The stated rule (S ≠ ∅, O ≠ ∅, S ∩ O = ∅) gives 3⁴ − 2·2⁴ + 1 = 50. The code builds the list with `itertools` and checks the count (`omicsbridge/tasks.py`). |
| CPTAC "limited or no methylation" | **Methylation *is* available**: EPIC array, 108 patients | Verified through the GDC API. External methylation validation uses the probes shared by EPIC and 450K (93% of annotated 450K probes). |
| Keep lncRNAs (user request) | All 59,292 GENCODE v36 genes are kept in the expression matrix | lncRNAs compete for the top-5,000 variable genes on equal terms. |
| TMO-Net / MOGONET benchmarks | **Not run** (see §7.4) | MOGONET is a supervised *classifier*, not a cross-omics translator. TMO-Net is pan-cancer pretrained and was not refitted in this time frame. |

## 2. Data (TCGA-HNSC only)

| Layer | Source | Processing |
|---|---|---|
| Mutation | GDC *Masked Somatic Mutation* (ensemble MAF) | Protein-altering classes only: Missense, Nonsense, Frame_Shift_Del/Ins, In_Frame_Del/Ins, Splice_Site, Translation_Start_Site, Nonstop. Produces a binary matrix plus a variant-count matrix. |
| CNV | GISTIC2 `all_thresholded.by_genes` (Broad Firehose via UCSC Xena) | States −2…+2 |
| Methylation | GDC *Methylation Beta Value*, Illumina **450K** (SeSAMe) | Region-aware gene level (below) |
| Expression | GDC *STAR – Counts*, `tpm_unstranded`, GENCODE v36 | log2(TPM+1); per-sample TPM sums checked (median 999,997) |

- **Sample rules:** primary tumour (`01`) only, one sample per patient, FFPE excluded. (All 450 FFPE
  records are vial-Z pathology placeholders; none were used.)
- **Gene names:** current HGNC symbols (`omicsbridge/genes.py`, HGNC complete set downloaded 2026-12-05).
- **Methylation, region-aware.** Probe annotation comes from the Illumina 450K manifest v1.1 (GEO
  GPL13534); the probe→gene table is in `data/annotation/`. For each gene:
  - *promoter* = mean beta of probes annotated TSS1500, TSS200, 5′UTR or 1stExon;
  - *gene body* = mean beta of Body probes.

  They are kept as **two separate matrices**. In this data, promoter methylation correlates negatively
  with expression and body methylation has a positive tail, so pooling them would cancel the signal
  (QC Fig. 5). For modelling, beta is converted to **M-values**, M = log2(β/(1−β)) with β clipped to
  [0.001, 0.999], because M-values are roughly Gaussian.

**Cohort and split.** 494 patients have all four layers, split with a fixed seed into
**340 train / 60 validation / 94 test**. Exactly 400 patients are used for train plus validation. The
test set was frozen and never used for any decision; the patient lists are in `data/splits.json`.

QC details and figures: **[QC_REPORT.md](QC_REPORT.md)**.

## 3. Model space

All filters and scalers are fitted on the **340 training patients only** (`scripts/05_preprocess.py`).

| Block | Features | Transform |
|---|---|---|
| EXPR | top-5,000 variable genes after removing genes with log2TPM < 1 in ≥ 90% of patients | z-score of log2(TPM+1) |
| METH promoter / body | top-5,000 each | z-score of M-value |
| CNV | top-5,000 variable | input: state / 2; target: 5 classes |
| GEN | 371 genes mutated in ≥ 3% of patients | 0/1 |

The scaler parameters are saved in `artifacts/scalers.npz` and `artifacts/transform_config.json`.

## 4. Architecture (plain words)

```
           role per modality:  input | target | unused | masked-input   (the "task descriptor")
 GEN  ─┐
 CNV  ─┤ per-modality linear projection → 8 tokens × 64-d   (target modalities use learned query tokens;
 METH ─┤                                                    unused modalities are hidden from attention)
 EXPR ─┘   + modality embedding + role embedding + slot embedding
                         │
              2-layer Transformer (8 heads)  ── mixes all tokens across modalities
                         │
         per-modality decoder heads (EXPR/METH: values, CNV: 5-class, GEN: logit)
                         +
         linear skip path: Σ over input modalities of a rank-128 linear map (ridge-like)
```

- **One shared model, 50 tasks.** Each patient in a batch gets a random task. The model is told which
  modalities are inputs, targets, unused or masked, so all tasks train together and regularise each other.
- **Linear skip path.** Every input reaches every target through a reduced-rank linear map. This
  restores gene-specific relationships, such as a gene's own copy number driving its expression, that
  the 8-token bottleneck otherwise blurs. On validation it raised the Tier-1 score from 0.325 to 0.347
  and CNV from 0.345 to 0.465.
- **Masked denoising (Tier 3).** With probability 0.5, each input modality has 25–50% of its genes
  zeroed, and the model must reconstruct them. Removing this lowered primary-task per-gene r on
  validation from 0.567 to 0.549.
- **Size.** 44.8M parameters, chosen on validation; a 67M model did worse. Peak GPU memory is
  **0.94 GB** on the RTX 4060 (8 GB). As the spec predicted, memory was never the constraint.
- **Patient embedding.** The mean of the output tokens of the input modalities (64-d).

## 5. The 50 tasks

Each modality is an *input*, a *target* or *unused*. A task needs at least one input and at least one
target. `omicsbridge/tasks.py` generates all 3⁴ role assignments with `itertools.product`, keeps the
valid ones and checks there are 50 (`python omicsbridge/tasks.py` lists them).

- **Tier 1** (14 tasks, every modality used): 4× 1→3, 4× 3→1, 6× 2→2. The primary task is
  **GEN+CNV+METH → EXPR**.
- **Tier 2** (36 tasks, one or two modalities unused): auxiliary results.
- **Sampler:** each epoch uses all 14 Tier-1 tasks plus a rotating random 16 of the Tier-2 tasks,
  sampled uniformly, so each active task gets the same expected number of samples.

## 6. Predictions in native formats: `predict_native()`

```python
from omicsbridge.predict import predict_native
out = predict_native("GEN+CNV+METH->EXPR", ["TCGA-BA-4074", "TCGA-CV-5966"])   # run="final"
out["EXPR_tpm"]        # patients × genes, TPM            (also out["EXPR_log2tpm"])
predict_native("GEN+CNV+EXPR->METH", ids)["METH_promoter_beta"]   # beta in [0,1]; also METH_body_beta
predict_native("GEN+METH+EXPR->CNV", ids)["CNV_state"]            # integers −2…+2; CNV_prob = 5-class probs
predict_native("CNV+METH+EXPR->GEN", ids)["GEN_binary"]           # 0/1 at per-gene calibrated thresholds; GEN_prob
```

How each modality is converted back, using only saved artifacts:

| Modality | Inverse transform |
|---|---|
| EXPR | z → log2TPM = z·sd + mean → TPM = 2^x − 1, clipped at ≥ 0 |
| METH | z → M = z·sd + mean → β = 2^M / (1 + 2^M) |
| CNV | state = argmax over 5 classes − 2 |
| GEN | p = sigmoid(logit); binary = p ≥ per-gene threshold |

GEN thresholds are chosen per gene on **validation** (Youden's J) and stored in
`artifacts/gen_thresholds.json`. Output DataFrames use the same orientation and gene names as the
observed matrices (`data/processed/*.parquet`), restricted to the modelled genes.

Ready-made native prediction matrices for the four 3→1 tasks are in `results/predictions/tcga_test/`
and `results/predictions/cptac_hnsc/`. `CNV_prob` is regenerable and kept out of git.

## 7. Results

**Which space each figure uses:** loss curves are in model space. Per-gene and per-patient metrics,
heatmaps and benchmark tables are in **native space** (TPM, log2TPM or beta). Modality-importance
scores use model-space per-gene Spearman, which is comparable across modalities.

### 7.1 Training

- **Saturation epoch:** total validation loss first comes within 1% of its best value at **epoch 5**.
- **Early stopping:** best epoch 8, stopped at epoch 28 (patience 20); about 2.1 s per epoch.
- **Settings:** AdamW (learning rate 3e-4, weight decay 0.05), 5-epoch warm-up, learning rate halved on plateau.
- **Losses (model space):**
  - EXPR/METH: MSE plus 0.5 × (1 − per-gene Pearson across the batch);
  - CNV: class-weighted cross-entropy with 0.1 label smoothing, plus an ordinal term;
  - GEN: BCE with prevalence-balanced positive weights, capped at 5.
- **Logs:** `logs/final/` (`epochs.csv`, `task_losses.csv`, TensorBoard in `logs/tensorboard/`).
- **Figures:** `figures/final/loss_curves_all_tasks.png` (every task, saturation epoch marked) and
  `loss_total.png`.

### 7.2 The per-gene vs per-patient problem (previous attempt's failure mode)

Primary task, test set, native log2TPM (`figures/final/primary_task_diagnostics.png`):

| | Per-gene Pearson r (median) | Per-patient r | Genes with r > 0.3 |
|---|---|---|---|
| Cohort-mean predictor | undefined (≈ 0) | **0.835** | 0% |
| OmicsBridge | **0.571** | 0.885 | **92.9%** |

- **Why per-patient r misleads:** the cohort-mean predictor already scores 0.835 per patient, because
  genes differ far more from one another than patients do.
- **No mean collapse:** the predicted/observed per-gene spread has a median of **0.76** (0 would mean
  every patient gets the mean).
- **Low-expressed genes are handled:** per-gene r is flat across expression quartiles (0.56 / 0.59 /
  0.57 / 0.56 from lowest to highest).

![diagnostics](figures/final/primary_task_diagnostics.png)

**What fixed it**, all measured on validation (`results/model_selection_val.csv`):

1. **Biological filtering:** remove unexpressed genes, keep the top-variable 5,000, z-score each gene.
   This removed the genes that cannot have a per-gene correlation.
2. **Per-gene correlation loss.** Plain MSE gave a spread ratio of 0.56; adding the correlation term
   raised it to 0.61–0.72. Its effect on per-gene r was small (±0.01, within the noise of 60
   validation patients).
3. **Linear skip path:** primary per-gene r on validation rose from 0.571 to 0.603.
4. **Masked denoising:** 0.549 without it vs 0.567 with it.

Gene-wise loss weighting and a variance-matching term were also tested and gave no reliable gain, so
they are off in the final model.

### 7.3 Modality importance (test, `figures/final/modality_importance.png`)

| Rank | Predictability (mean per-gene Spearman as target) | Informativeness (mean gain when added as input) |
|---|---|---|
| 1 | METH 0.415 | **EXPR +0.194** |
| 2 | CNV 0.399 | METH +0.177 |
| 3 | EXPR 0.388 | CNV +0.018 |
| 4 | GEN 0.057 | GEN +0.005 |

- **EXPR carries the most cross-modal information in HNSC, with METH a close second.** The two predict
  each other strongly: adding EXPR improves METH by +0.355, and adding METH improves EXPR by +0.338.
  Together they also explain much of CNV through gene dosage (+0.18 to +0.21).
- **Mutations are barely predictable from other omics, and add almost nothing as input.** This fits a
  ~99% sparse matrix where only a few drivers (TP53, CDKN2A, PIK3CA) leave a transcriptional footprint.
- **CNV is a useful target** (mostly recurrent 3q / 9p / 11q arm events) but adds little as an input
  once EXPR or METH is present.

![importance](figures/final/modality_importance.png)

### 7.4 Benchmark (test, n = 94)

Full tables: **[results/benchmark_table.md](results/benchmark_table.md)**. Tier-1 medians:

| Model | EXPR gene r (TPM) | EXPR patient r | METH promoter gene r (β) | METH body gene r (β) | CNV bal. acc (5-class) | CNV gene ρ | GEN AUROC |
|---|---|---|---|---|---|---|---|
| Cohort mean (floor) | – | 0.767 | – | – | 0.250 | – | 0.500 |
| kNN | 0.367 | 0.823 | 0.493 | 0.461 | 0.300 | 0.295 | 0.576 |
| Vanilla AE | 0.384 | 0.826 | 0.538 | 0.492 | 0.315 | 0.294 | **0.644** |
| **Ridge** | **0.556** | **0.871** | **0.661** | **0.626** | 0.370 | **0.559** | 0.586 |
| **OmicsBridge** | 0.470 | 0.787 | 0.631 | 0.591 | **0.388** | 0.481 | 0.583 |

How to read this table:

- **Native vs model space:** per-gene r for expression is 0.571 in log2TPM but 0.473 in raw TPM.
  Linear-scale TPM is dominated by outliers. Methylation is essentially the same in β and M space.
- **Blending:** averaging OmicsBridge with ridge on validation raised the Tier-1 score from 0.373
  (ridge alone) to only 0.378.
- **TMO-Net and MOGONET were not run.** MOGONET does supervised classification and has no cross-omics
  generation mode. TMO-Net would need re-pretraining or refitting to this gene space and was not done in
  this time frame. No published TMO-Net number exists for HNSC-only per-gene metrics, so none is quoted.
- **Single seed:** confidence intervals across seeds are not reported (limitation).

### 7.5 External validation: CPTAC-HNSC (108 patients, all four layers)

Harmonised with the TCGA rules (`scripts/03b_build_cptac.py`):

- **CNV:** ASCAT absolute copy number → GISTIC-like states relative to ploidy. This is an approximation:
  CPTAC shows 10% single-copy gains against 19% in TCGA.
- **Methylation:** EPIC array, using only probes shared with 450K.
- **TP53:** mutated in 85% (CPTAC-HNSC is enriched for HPV-negative tumours).

Tier-1 medians:

| Setting | EXPR gene r (TPM) | METH prom. gene r | METH body gene r | CNV bal. acc | CNV gene ρ | GEN AUROC |
|---|---|---|---|---|---|---|
| Zero-shot (108) | 0.321 | 0.442 | 0.412 | 0.381 | 0.342 | 0.560 |
| Zero-shot + CPTAC input re-standardisation | 0.324 | 0.460 | 0.428 | 0.388 | 0.354 | 0.562 |
| Zero-shot (eval half, 54) | 0.289 | 0.377 | 0.356 | 0.397 | 0.325 | 0.559 |
| Light fine-tune on the other 54 → eval half | 0.211 | 0.337 | 0.323 | 0.395 | 0.267 | 0.560 |

- **Per-gene signal transfers** at roughly 60–70% of the TCGA level.
- **Per-patient TPM correlation does not transfer** (≈ 0.12). The two cohorts' absolute expression
  profiles differ (per-gene mean r between cohorts is 0.86, and raw TPM is dominated by a few very
  high genes), so per-patient r is not meaningful across cohorts.
- **Light fine-tuning on 54 patients overfits.** It was not retuned against the evaluation half, which
  would have leaked.

### 7.6 Embeddings carry clinical signal (minimal demo, not fine-tuning)

Logistic regression on the 64-d full-input embedding, fitted on train+validation and scored on test
(`results/clinical_demo_final.csv`, 1,000-bootstrap 95% CI):

| Endpoint | Embedding AUROC | PCA-50 of raw omics |
|---|---|---|
| HPV p16 status (n_test = 18) | 0.99 [0.93–1.00] | 1.00 |
| Nodal metastasis N+ (85) | 0.62 [0.48–0.74] | 0.61 |
| Death within 2 years (35) | 0.69 [0.51–0.85] | 0.71 |
| New tumour event (94) | 0.47 [0.33–0.60] | 0.47 |

The embedding captures HPV biology and some outcome signal, at about the same level as a PCA of the raw
data. Recurrence is not predictable from either.

**Embedding interface:**

```python
from omicsbridge.embed import extract_embeddings
E = extract_embeddings(patient_ids, inputs=("GEN", "CNV", "METH", "EXPR"))  # any non-empty subset → DataFrame (n × 64)
```

Embeddings for all 494 patients are saved in `artifacts/embeddings_final.parquet`.

## 8. Short summary

- **Best omics combinations:** any input set containing **EXPR or METH**. Their mutual prediction is
  the strongest link in the data (per-gene r 0.57–0.63). Adding GEN or CNV to an input set that already
  contains EXPR or METH changes results by less than 0.04.
- **Most important omic layer:** **EXPR**, the most informative input, closely followed by **METH**.
  **GEN** is the least predictable and least informative layer.
- **Why per-gene correlation improved over the previous attempt:**
  - filtering out unexpressed and low-variance genes and z-scoring per gene;
  - a per-gene correlation loss that penalises mean collapse;
  - masked denoising;
  - a linear skip path.

  The result is a per-gene r of **0.571** (log2TPM, test) with no collapse (spread ratio 0.76),
  compared with ≈ 0 for a mean-collapsed model. A plain ridge regression is still stronger (0.65 on
  validation), so for maximum per-gene accuracy on a single task, ridge remains the reference.

## 9. Limitations

- n = 340 training patients. All differences under about 0.01–0.02 on validation (60 patients) are
  within noise. Only one seed was trained.
- Ridge beats OmicsBridge on continuous per-gene metrics, and the deep model's advantage is
  flexibility, not accuracy. Pan-cancer pre-training (TMO-Net style) would likely help but was out of
  scope (HNSC only).
- Gene-level methylation averages away CpG-level detail. About 35% of 450K probes are unannotated and
  not used.
- CNV targets are dominated by correlated arm-level events, so the effective number of independent
  targets is small. CPTAC CNV states are approximated from ASCAT.
- Tissue source site is associated with expression PC1; it was not corrected, because it is confounded
  with HPV status and subsite.
- TMO-Net and MOGONET were not benchmarked (see §7.4).

## 10. Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install numpy pandas pyarrow scipy scikit-learn matplotlib umap-learn tensorboard requests tabulate
python -I scripts/01_download_gdc.py --only MUT CLIN EXPR METH        # + GISTIC2 from tcga.xenahubs.net (see QC_REPORT)
python -I scripts/01b_sample_metadata.py && python -I scripts/01c_download_cptac.py
python -I scripts/02_build_mutation.py && python -I scripts/03_build_matrices.py
python -I scripts/04_cohort_qc.py && python -I scripts/05_preprocess.py 5000
python -I scripts/03b_build_cptac.py
python -I scripts/06_train.py --run final --d 64 --head_hidden 256 --layers 2 --p_head 0.3 --label_smooth 0.1 \
       --pw_cap 5 --corr 0.5 --var 0 --skip_rank 128 --p_in 0
python -I scripts/07_baselines.py test
python -I scripts/08_evaluate.py --run final && python -I scripts/10_external_and_export.py final
python -I scripts/09_embeddings_demo.py final && python -I scripts/11_benchmark_table.py final
```

Hyperparameter sweeps (all scored on validation): `scripts/sweep_v1.sh`, `sweep_v2_ablation.sh`,
`sweep_v3_skip.sh` and `sweep_v4_skip.sh`, with `scripts/select_run.py` for selection.
