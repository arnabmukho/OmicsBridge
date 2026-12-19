# OmicsBridge

**Cross-omics translation for head and neck cancer.** Give OmicsBridge any combination of somatic mutations,
copy number, DNA methylation and gene expression for a tumour, and it predicts the missing layers, returned in
their native units: TPM, β values, copy-number states, and mutation probabilities or calls.

One model covers all **50 input → output combinations** of the four omics. It was trained on TCGA-HNSC
(400 development patients) and evaluated on a frozen TCGA test set (94 patients) and on an external cohort,
CPTAC-HNSC (108 patients), which no modelling decision used.

<p align="center"><img src="figures/benchmark_headline.png" width="100%"></p>

**Benchmark summary** (TCGA test set: same patients, same training data and same evaluation code for every model)

- **Ranked first among 11 cross-omics models.** Its average rank over 95 task-and-metric blocks is 2.3. Next
  come PLS regression (4.1) and ridge (4.4). The deep baselines (MLP, VAE, autoencoders), a patient-graph GNN
  and TMO-Net rank 4.9–7.7. The Friedman test gives p = 2·10⁻⁷⁹.
- **Best per-gene accuracy on the main targets** (Tier-1 medians):
  - expression r 0.576;
  - promoter methylation r 0.684;
  - gene-body methylation r 0.646;
  - copy-number ρ 0.597.
- **Gene-level paired tests:** OmicsBridge is significantly better than TMO-Net in 95 of 95 task-and-target
  comparisons and better than ridge in 81 (worse in 9).
- **On CPTAC, with no retraining,** it stays first, but its lead over ridge shrinks to about +0.01 in
  correlation. [Benchmark](#benchmark) gives the details and where OmicsBridge does not win.

---

## Contents
1. [What OmicsBridge does](#what-omicsbridge-does)
2. [Architecture](#architecture)
3. [Choosing the final model](#choosing-the-final-model)
4. [Benchmark](#benchmark)
5. [Using the pretrained model](#using-the-pretrained-model)
6. [Reproducing the results](#reproducing-the-results)
7. [Repository layout](#repository-layout)
8. [Limitations](#limitations)
9. [Acknowledgements](#acknowledgements)
10. [License](#license)

---

## What OmicsBridge does

| Omics | Input / output format | Model space (internal) |
|---|---|---|
| **GEN**: somatic mutations | 0/1 per gene (protein-altering, whole exome) | 371 genes mutated in ≥ 3% of patients |
| **CNV**: copy number | gene state −2 … +2 (GISTIC-style) | 5,000 most variable genes; 5-class target |
| **METH**: DNA methylation | β value, **promoter** and **gene body** separately | 5,000 + 5,000 genes, z-scored M-values |
| **EXPR**: gene expression | TPM | 5,000 most variable genes, z-scored log2(TPM+1) |

Each omics layer is an **input**, a **target** or **unused**. That gives 50 valid tasks:
- **Tier 1** (14 tasks): every layer is used (for example GEN + CNV + METH → EXPR).
- **Tier 2** (36 tasks): one or two layers are left out (for example CNV → EXPR).

A single network handles all 50, because the task is passed in as a role for each modality.

Promoter and gene-body methylation are kept as separate blocks. Promoter methylation is mostly anti-correlated
with expression, while gene-body methylation is not, so averaging the two would cancel signal. All filters and
scalers are fitted on the 340 training patients only.

## Architecture

<p align="center"><img src="figures/architecture.png" width="100%"></p>
<p align="center"><sub>Editable PowerPoint version: <a href="docs/architecture.pptx">docs/architecture.pptx</a></sub></p>

The final prediction blends two complementary parts. Each blend weight is set separately per tier and target
modality, on validation data.

**1. Network ensemble (10 networks).** Five seeds of each of two architectures that share one interface,
`model(x, roles)`:

| | Task-conditioned transformer ([`model.py`](omicsbridge/model.py)) | Multi-omics VAE ([`mae.py`](omicsbridge/mae.py)) |
|---|---|---|
| Encoding | each omics → 8 tokens (d = 64), plus modality, role and slot embeddings | one VAE encoder per omics |
| Fusion | 2 pre-norm transformer layers, 8 heads; learned query tokens for the targets | product of experts over the input omics → shared latent (128-d); InfoNCE alignment between omics |
| Decoding | one head per omics | one decoder per omics |
| Parameters | 45 M | 88 M |

Both architectures carry two extra components:
- **Ridge-initialised linear skip path** (rank 128, [`ridge_init.py`](omicsbridge/ridge_init.py)). It starts
  training at the closed-form ridge solution. At n = 340, gradient descent alone never reached ridge-level
  accuracy.
- **Per-gene cis heads** ([`cis.py`](omicsbridge/cis.py)). For each target gene g, they read g's own values in
  the input omics: for an expression target, its copy number, promoter and body methylation and mutation
  status. Each gene gets its own linear map, initialised in closed form.
  - Top-variance feature selection hides most of these direct gene-to-gene links from the main encoder, and the
    cis heads put them back. This gave the largest single gain.
  - The mutation channel is exome-aware: a coding gene with no mutation counts as wild type, while a non-coding
    gene counts as not assayed.

Each network keeps a separate checkpoint for each target modality: the epoch that was best on validation for
that modality. The ten networks' outputs are averaged: z-scores for EXPR and METH, probabilities for CNV and GEN.

**2. RidgeCis** ([`ridge_cis.py`](omicsbridge/ridge_cis.py)). This is a closed-form model, fitted in seconds: a
dual ridge regression on the task's inputs, plus the same per-gene cis correction fitted on out-of-fold
residuals.

**Final output:** `w · RidgeCis + (1 − w) · network ensemble`. The weights are listed in
[`artifacts/final_spec.json`](artifacts/final_spec.json):

| Target | Tier 1 weight w | Tier 2 weight w |
|---|---|---|
| CNV | 0.9 | 0.8 |
| EXPR | 0.6 | 0.6 |
| METH | 0.5 | 0.4 |
| GEN | 0.0 | 0.0 |

After every choice was made on the 340 / 60 split, all ten networks were refit on the 400 development patients
at their selected epochs.

## Choosing the final model

Fourteen OmicsBridge variants were compared **on validation only** (60 patients; the test set was not used). To
keep the blends honest, every variant was scored by repeated 2-fold cross-fitting inside the validation set:
blend weights were chosen on one half and the variant was scored on the other half
([`scripts/21_variant_selection.py`](scripts/21_variant_selection.py)).

<p align="center"><img src="figures/variants/01_variant_ranking.png" width="80%"></p>

| Variant (validation, cross-fitted) | Overall | Tier 1 | Tier 2 |
|---|---|---|---|
| **OmicsBridge** (network ensemble with cis heads + RidgeCis) | **0.377** | **0.399** | **0.356** |
| OmicsBridge without cis heads | 0.376 | 0.397 | 0.355 |
| Network ensemble ×10, with cis (no RidgeCis) | 0.371 | 0.391 | 0.351 |
| Network ensemble ×10, no cis | 0.365 | 0.385 | 0.345 |
| RidgeCis only | 0.362 | 0.383 | 0.340 |
| Ridge (reference) | 0.355 | 0.375 | 0.336 |
| Transformer ×1, no cis | 0.350 | 0.370 | 0.331 |

The score is the median per-gene Spearman correlation, averaged over target modalities. Each component
contributes: ensembling beats a single network, cis heads add to both architectures, and blending with RidgeCis
adds again. OmicsBridge beat every other variant in all 20 cross-fitting halves; the only exception is
OmicsBridge without cis heads, which it beat in 19 of 20. The full table is in
[`results/variants/variant_selection.md`](results/variants/variant_selection.md).

## Benchmark

**Protocol**
- All 11 cross-omics models were trained on the same 400 patients.
- Their hyperparameters were tuned on the same 340 / 60 split; the grids are in
  [`results/bench/hparams/`](results/bench/hparams).
- Each model was scored **once** on the 94 test patients by the same evaluation code, in native data space.
- TMO-Net and MOGONET were run from the authors' code (commits in
  [`docs/external_upstream_commits.txt`](docs/external_upstream_commits.txt)).

The full report is [`results/bench/BENCHMARK_REPORT.md`](results/bench/BENCHMARK_REPORT.md).

### Tier-1 test results (n = 94; medians over the 14 tasks)

| Model | EXPR r | METH promoter r | METH body r | CNV ρ | CNV bal. acc. | GEN AUROC | Avg. rank ↓ |
|---|---|---|---|---|---|---|---|
| **OmicsBridge** | **0.576** | **0.684** | **0.646** | **0.597** | 0.381 | 0.620 | **2.26** |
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

`r` and `ρ` are per-gene correlations between predicted and observed values across test patients. The average
rank covers all 50 tasks and 95 task-and-metric blocks. Tier-2 results are in the full report.

### Per-patient expression correlation

Per-gene r (above) asks whether a model ranks *patients* correctly for each gene. Per-patient r asks whether it
reproduces each *patient's* expression profile: Pearson r between predicted and observed log TPM across the 5,000
genes of one patient, median over the 94 test patients ([`scripts/26_per_patient_report.py`](scripts/26_per_patient_report.py),
full table in [`results/bench/per_patient_expr.md`](results/bench/per_patient_expr.md)).

| Model | Tier-1 patient r | Tier-2 patient r | Primary task (GEN + CNV + METH → EXPR) | Tier-1 gene r |
|---|---|---|---|---|
| PLS regression | **0.882** | 0.779 | 0.882 | 0.551 |
| Ridge | 0.880 | 0.785 | 0.883 | 0.563 |
| RidgeCis only (OmicsBridge ablation) | 0.879 | 0.781 | **0.885** | 0.574 |
| TMO-Net | 0.869 | 0.798 | 0.871 | 0.504 |
| **OmicsBridge** | 0.861 | 0.804 | 0.862 | **0.576** |
| MLP | 0.858 | 0.782 | 0.858 | 0.484 |
| VAE | 0.853 | 0.787 | 0.853 | 0.460 |
| Autoencoder | 0.841 | **0.807** | 0.864 | 0.454 |
| Network ensemble only (OmicsBridge ablation) | 0.830 | 0.797 | 0.830 | 0.550 |
| Cohort mean (no inputs) | 0.768 | 0.768 | 0.768 | – |

<p align="center"><img src="figures/bench/13_per_patient_vs_per_gene.png" width="60%"></p>

- **On Tier 1, OmicsBridge is 5th** on this metric (0.861, against 0.882 for PLS and 0.880 for ridge). On Tier 2
  (one or two inputs) it is 2nd (0.804, against 0.807 for the autoencoder), ahead of ridge (0.785).
- **The deficit comes from the networks.** Alone, the network ensemble scores 0.830. Blending it with RidgeCis
  raises that to 0.861, still below RidgeCis alone (0.879).
- **Read this metric with care.** Most of an expression profile is the same in every tumour, so predicting the
  cohort mean already gives 0.768. Uncentred per-patient r therefore rewards getting the average profile right
  more than getting the patient right.
- From this version on, `08_evaluate.py` and `23_benchmark_stats.py` also report a **centred** per-patient r: the
  cohort mean is subtracted from both prediction and observation, so the score measures patient-specific signal
  only. The same scores are now produced for methylation. These centred and methylation numbers are not in this
  release, because computing them needs the saved test predictions.

### Statistical significance

<p align="center">
<img src="figures/bench/04_average_rank_cd.png" width="49%">
<img src="figures/bench/05_gene_level_win_tie_loss.png" width="49%">
</p>

- **Friedman test with Nemenyi post-hoc** (left): χ² = 398.6, p = 1.8·10⁻⁷⁹, critical difference = 1.55.
  OmicsBridge's rank is significantly better than every other model's.
- **Gene-level paired Wilcoxon tests with BH-FDR correction** (right). OmicsBridge is better in this many of the
  95 task-and-target comparisons (worse in the number in brackets):
  - TMO-Net 95 (0), kNN 94 (0), GNN 85 (4), ridge 81 (9);
  - VAE 76 (8), PLS 74 (19), autoencoder 73 (5), random forest 71 (10), denoising AE 70 (9), MLP 68 (10).
- **Patient bootstrap, Tier-1 expression r** (500 resamples): the lead over ridge is +0.016 (95% CI
  0.012–0.019). Over PLS it is +0.020 and over TMO-Net +0.084.

<p align="center"><img src="figures/bench/03_per_task_heatmaps.png" width="100%"></p>

### External cohort: CPTAC-HNSC (n = 108, no retraining)

Models trained on TCGA only were applied unchanged to CPTAC. No modelling decision used CPTAC.

<p align="center"><img src="figures/bench/12_cptac_vs_tcga.png" width="85%"></p>

| Tier-1 median (CPTAC) | EXPR r | METH promoter r | CNV ρ | Gene-level better / worse vs OmicsBridge |
|---|---|---|---|---|
| **OmicsBridge** | **0.404** | **0.476** | **0.436** | |
| RidgeCis only | 0.402 | 0.474 | 0.431 | OmicsBridge better 66 / worse 14 |
| Ridge | 0.396 | 0.467 | 0.432 | 67 / 15 |
| TMO-Net | 0.359 | 0.446 | 0.354 | 84 / 8 |
| kNN | 0.263 | 0.361 | 0.188 | 95 / 0 |

Every model loses 0.15–0.20 in correlation on CPTAC. This is a cohort and platform shift that none of them
corrects. OmicsBridge stays first, but its lead over ridge narrows to +0.008 on expression and +0.004 on CNV.
The safest expectation for a new cohort is a small but consistent gain over a well-tuned linear model, not the
larger margins seen on TCGA.

### Clinical endpoints (test AUROC)

Each model's patient embedding (or, for MOGONET, the authors' end-to-end classifier) was used to predict four
endpoints:
- HPV status (p16);
- 2-year death;
- a new tumour event;
- nodal involvement (N+).

| Method | HPV p16 | 2-y death | New tumour event | Nodal N+ | Mean |
|---|---|---|---|---|---|
| VAE embedding + LR | 1.000 | 0.738 | 0.570 | 0.573 | 0.720 |
| **OmicsBridge embedding + LR** | 0.987 | 0.697 | 0.510 | 0.597 | 0.698 |
| TMO-Net embedding + LR | 0.961 | 0.639 | 0.554 | 0.579 | 0.683 |
| PCA-50 + LR | 0.987 | 0.673 | 0.465 | 0.591 | 0.679 |
| MOGONET | 0.935 | 0.520 | 0.499 | 0.669 | 0.656 |

None of the differences is significant (paired bootstrap p = 0.06–0.98), because each endpoint has only 18–94
test patients. OmicsBridge is built for cross-omics translation, and these results do not show it to be a
better clinical classifier.

### Where OmicsBridge does not win

- **Mutation and 5-class CNV calls:** the MLP and VAE are slightly better at mutation AUROC and CNV balanced
  accuracy.
- **Per-patient expression correlation (Tier 1):** PLS, ridge, RidgeCis alone and TMO-Net are better (0.88 and
  0.87, against 0.86). See [Per-patient expression correlation](#per-patient-expression-correlation).
- **Tier-1 expression:** RidgeCis alone nearly ties the full model (0.574 vs 0.576), and on the primary task
  GEN + CNV + METH → EXPR it is slightly ahead (0.582 vs 0.580). The networks add most on Tier-2 tasks with few
  inputs, and on CNV.

## Using the pretrained model

### Install

```bash
git clone https://github.com/arnabmukho/OmicsBridge.git && cd OmicsBridge
pip install -r requirements.txt        # PyTorch >= 2.3; GPU optional
```

### Weights

The released model, **OmicsBridge v1.0**, is 5.2 GB in fp16. It contains:
- the 10 networks;
- the preprocessing parameters;
- the TCGA reference data that RidgeCis is fitted on when the model loads;
- `manifest.json`, with SHA-256 checksums.

The weights are not yet hosted publicly. To request them, open an issue on this repository. You can also rebuild
them from public data ([Reproducing the results](#reproducing-the-results)) and package them with
`python scripts/export_weights.py <out_dir>`.

```
omicsbridge-v1/
├── manifest.json                 # members, blend weights, checksums
├── networks/<member>/{GEN,CNV,METH,EXPR}.pt, config.json
├── preprocessing/                # gene lists, scalers, cis statistics, mutation thresholds
└── reference/                    # 400 TCGA-HNSC development patients in model space
```

### Predict missing omics

```python
import pandas as pd
from omicsbridge.pretrained import OmicsBridgePretrained

ob = OmicsBridgePretrained("omicsbridge-v1")          # uses the GPU if one is available

# patients (rows) x HGNC gene symbols (columns), in native units
inputs = {
    "GEN": mutations,                 # 0/1 protein-altering somatic mutation (whole exome)
    "CNV": cnv_states,                # integer state -2 ... +2 per gene
    "METH_promoter": promoter_beta,   # mean beta over TSS1500 / TSS200 / 5'UTR / 1st-exon probes
    "METH_body": body_beta,           # mean beta over gene-body probes (METH needs both blocks)
}
out = ob.predict(inputs, targets=["EXPR"])
out["EXPR_tpm"]          # patients x genes, TPM   (also "EXPR_log2tpm")

out = ob.predict({"EXPR": tpm}, targets=["CNV", "METH"])        # any input subset -> any targets
out["CNV_state"], out["CNV_prob"]                              # state -2 ... +2, 5-class probabilities
out["METH_promoter_beta"], out["METH_body_beta"]

emb = ob.embed(inputs)   # 64-d patient embedding (for clustering or clinical models)
```

| Output key | Content |
|---|---|
| `EXPR_tpm`, `EXPR_log2tpm` | predicted expression |
| `METH_promoter_beta`, `METH_body_beta` | predicted β values |
| `CNV_state`, `CNV_prob` | most likely state −2 … +2, and the probability of each state |
| `GEN_prob`, `GEN_binary` | mutation probability, and a call made with per-gene thresholds tuned on validation |

Missing genes and missing values in an input are set to the training-cohort mean. The packaged fp16 model
reproduces the benchmarked test predictions: they correlate at r ≥ 0.9999 with the full-precision model on all
50 tasks, and every test metric stays within 0.003.

## Reproducing the results

The pipeline is plain Python and starts from public GDC and UCSC Xena downloads. Run each step from the
repository root; [docs/REPRODUCE.md](docs/REPRODUCE.md) gives commands, run times and outputs for every step.

```bash
python -I scripts/00_fetch_annotations.py              # HGNC, 450K manifest, GISTIC2
python -I scripts/01_download_gdc.py                   # TCGA-HNSC (md5-checked)
python -I scripts/01b_sample_metadata.py
python -I scripts/01c_download_cptac.py                # CPTAC-HNSC (external cohort)
python -I scripts/02_build_mutation.py
python -I scripts/03_build_matrices.py
python -I scripts/04_cohort_qc.py                      # fixed 340 / 60 / 94 split (data/splits.json)
python -I scripts/05_preprocess.py
python -I scripts/03b_build_cptac.py
python -I scripts/07_baselines.py test                 # ridge alphas etc. (needed by RidgeCis)
python -I scripts/train_final.py                       # 10 networks, blend weights, refit on 400
python -I scripts/08_evaluate.py --run final           # test evaluation
python -I scripts/10_external_and_export.py final      # CPTAC zero-shot
# benchmark (steps 21-25): see docs/REPRODUCE.md
```

Training the ten networks and refitting them takes about 2.5 hours on one A100. The benchmark scripts cache their predictions
and scores, so the tables and figures can be regenerated in minutes.

## Repository layout

```
omicsbridge/            model code: transformer (model.py), multi-omics VAE (mae.py), cis heads (cis.py),
                        RidgeCis (ridge_cis.py), ensemble + blend (ensemble.py), data / tasks / metrics,
                        pretrained.py (load the released model)
scripts/                pipeline, in run order: 00-05 data, 06 training, 07 baselines, 08-10 evaluation,
                        15 blend weights, 16/17/20 TMO-Net, MOGONET and GNN baselines,
                        21-26 model selection and benchmark, train_final.py, export_weights.py
results/bench/          benchmark tables, statistics and BENCHMARK_REPORT.md
results/variants/       validation-only comparison of OmicsBridge variants
figures/                README figures; bench/ and variants/ hold all benchmark plots
data/splits.json        the fixed patient split
data/annotation/        450K probe → gene mapping
docs/                   reproduction guide, data QC report, versions of third-party code
artifacts/final_spec.json   ensemble members and blend weights of the released model
```

## Limitations

- **Small cohort, one cancer type.** The model is trained on 400 HNSC tumours and has not been tested on other
  cancers.
- **Modest gains over linear models outside TCGA.** On CPTAC the lead over ridge is about +0.01 in correlation.
- **Platform shift is not corrected.** Expect lower accuracy on data from other platforms or pipelines.
  Examples are EPIC methylation arrays, copy number not from GISTIC, and expression not from STAR/GENCODE v36.
- **Gene-level methylation.** Values are averaged over probes, so CpG-level detail is lost, and about 35% of
  450K probes have no gene annotation.
- **The blend narrows the spread of predictions** (predicted / observed SD ≈ 0.77). Where preserving variance
  matters more than correlation, use the network-only ensemble (`ensemble.predict_all(..., blend=False)`).
- **Unvalidated mutation thresholds after the refit.** Calls use thresholds calibrated on the 340 / 60 split,
  because the refit models have no held-out validation set.

## Acknowledgements

- **Data:** TCGA-HNSC (NCI Genomic Data Commons), GISTIC2 calls via UCSC Xena, and CPTAC-HNSC.
- **Baselines:** [TMO-Net](https://github.com/FengAoWang/TMO-Net) and [MOGONET](https://github.com/txWang/MOGONET)
  were run from their authors' code. OmicsBridge's design was inspired by TMO-Net, but no code was copied.

## License

The code is released under the [MIT License](LICENSE). TCGA and CPTAC data are subject to their own data-use
policies, and TMO-Net and MOGONET are covered by their authors' licenses.
