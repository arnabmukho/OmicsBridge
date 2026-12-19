# Reproducing OmicsBridge

Every step is a plain Python script, run from the repository root. Each one reads the outputs of earlier steps
and writes to `data/`, `artifacts/`, `logs/`, `results/` and `figures/`. Only the curated results are tracked in
git; everything else is rebuilt.

**Environment:** Python 3.11 and `pip install -r requirements.txt`. The timings below are measured wall-clock
times on one NVIDIA A100 (or an A100 slice). Every step also runs on a smaller GPU, and the data and statistics
steps run on CPU. Download times depend on the network, so they are not given.

**No test leakage:** all decisions (features, scalers, hyperparameters, epochs, blend weights, mutation
thresholds) are made on the 340 training / 60 validation patients. The 94 test patients and the CPTAC cohort are
scored only after the model is final.

## 1. Data

| Command | What it does |
|---|---|
| `python -I scripts/00_fetch_annotations.py` | Downloads the HGNC symbol table, the Illumina 450K manifest (GPL13534) and the GISTIC2 gene-level copy-number calls (UCSC Xena) |
| `python -I scripts/01_download_gdc.py` | Downloads TCGA-HNSC mutations, expression, methylation and clinical XML from the GDC, checking every file's md5 |
| `python -I scripts/01b_sample_metadata.py` | Downloads sample annotations, used to exclude FFPE samples |
| `python -I scripts/01c_download_cptac.py` | Downloads CPTAC-HNSC (the external cohort) |
| `python -I scripts/02_build_mutation.py` | Builds the protein-altering mutation matrix |
| `python -I scripts/03_build_matrices.py` | Builds gene-level expression, copy-number and methylation matrices (promoter and body separately) |
| `python -I scripts/04_cohort_qc.py` | Runs QC and fixes the 340 / 60 / 94 split. The committed `data/splits.json` is reused if all its patients are present. Figures go to `figures/qc/`; see [DATA_QC.md](DATA_QC.md). |
| `python -I scripts/05_preprocess.py` | Builds the model space: top-5,000 features per block and z-scores, with every statistic fitted on the 340 training patients |
| `python -I scripts/03b_build_cptac.py` | Maps CPTAC into the TCGA model space using the TCGA scalers |

## 2. OmicsBridge

| Command | What it does | Time |
|---|---|---|
| `python -I scripts/07_baselines.py test` | Fits ridge, kNN and the cohort-mean baselines, and chooses the ridge penalties (alphas) on validation. RidgeCis needs these alphas. | ~30 min |
| `python -I scripts/train_final.py` | Builds the final model (four stages, described below) | ~2.5 h |
| `python -I scripts/08_evaluate.py --run final` | Evaluates all 50 tasks on the test set | ~30 min |
| `python -I scripts/10_external_and_export.py final` | Applies the model to CPTAC with no retraining | ~20 min |
| `python -I scripts/09_embeddings_demo.py final` | Writes patient embeddings, a clinical demo and `data/processed/clinical.csv` (needed by step 24) | ~10 min |
| `python -I scripts/export_weights.py <out_dir>` | Packages the released model for [`omicsbridge.pretrained`](../omicsbridge/pretrained.py). Add `--fp32` to keep full precision. | minutes |

`train_final.py` runs four stages; `--stage N` runs only stage N:
1. **Train ten networks on the 340 training patients.** Five task-conditioned transformers and five multi-omics
   VAEs (seeds 0–4), all with per-gene cis heads. Each network keeps its validation-best checkpoint for each
   target modality.
2. **Choose the RidgeCis blend weights** for each tier and target modality on validation
   (`scripts/15_select_blend.py`).
3. **Calibrate the per-gene mutation thresholds** on validation, using the 340-patient ensemble.
4. **Refit every network on all 400 development patients** at its selected epochs. `artifacts/final_spec.json`
   then points at the refit networks.

`--stage ablation` trains the same ten networks without cis heads. They are needed only by step 21.

## 3. Model selection and benchmark

TMO-Net and MOGONET are run from their authors' code. Clone them into `external/` at the commits listed in
[external_upstream_commits.txt](external_upstream_commits.txt):

```bash
git clone https://github.com/FengAoWang/TMO-Net external/TMO-Net
git clone https://github.com/txWang/MOGONET external/MOGONET
```

| Command | What it does | Time |
|---|---|---|
| `python -I scripts/07_baselines.py test --refit400` | Refits the classical baselines on 400 patients | ~30 min |
| `python -I scripts/16_tmonet_baseline.py` | Tunes TMO-Net's learning rate and epochs on validation | ~20 min |
| `python -I scripts/20_gnn_baseline.py` | Tunes the patient-graph GNN on validation | ~35 min |
| `python -I scripts/21_variant_selection.py` | Compares 14 OmicsBridge variants, validation only, with cross-fitted blends → `results/variants/`, `figures/variants/` | ~20 min |
| `python -I scripts/22_benchmark_models.py omicsbridge ob_net ob_tf ob_mae ob_ridgecis mean ridge knn tmonet gnn` | Saves test predictions from OmicsBridge, its ablations and the baselines to `artifacts/bench_preds/` | ~10 min |
| `python -I scripts/22_benchmark_models.py vanilla_ae dae mlp vae pls` | Tunes the deep baselines and PLS on validation, refits them on 400 and predicts the test set | ~2 h |
| `python -I scripts/22_benchmark_models.py rf` | Does the same for the random forest (CPU, multi-core) | ~15 min |
| `python -I scripts/23_benchmark_stats.py` | Scores every model, runs Wilcoxon / Friedman–Nemenyi / bootstrap statistics, and writes tables and figures → `results/bench/`, `figures/bench/`. Scores are cached; `--cached-only` re-plots in seconds. | ~15 min |
| `python -I scripts/24_clinical_benchmark.py` | Compares clinical endpoints, including MOGONET | ~25 min |
| `python -I scripts/25_cptac_baselines.py` | Runs the zero-shot CPTAC comparison | ~40 min |
| `python -I scripts/26_per_patient_report.py` | Tabulates per-patient expression r for every model from the saved scores → `results/bench/per_patient_expr.{csv,md}`, `figures/bench/13_per_patient_vs_per_gene.png` | seconds |
| `python -I scripts/make_readme_figures.py` | Draws `figures/benchmark_headline.png` | seconds |
| `python -I scripts/architecture_figure.py` | Writes the architecture diagram as an editable PowerPoint slide (`docs/architecture.pptx`) and as `figures/architecture.png` (needs `python-pptx`) | seconds |

Each model's chosen hyperparameters and validation grid are saved in `results/bench/hparams/<model>.json`.
