# OmicsBridge — replicate and continue from scratch

## What this is
OmicsBridge is a pretrained cross-omics model for TCGA-HNSC.
- **Modalities:** GEN (mutation, from the MAF), CNV (5 states), METH (450K, gene promoter and body), EXPR (top-5000 variable genes, lncRNAs kept).
- **Tasks:** 50 input→target tasks (14 Tier-1, 36 Tier-2). Predictions come back in native units via `omicsbridge.predict.predict_native()`.
- **Final model:** `w·RidgeCis + (1−w)·network ensemble`.
  - The network ensemble has 10 members (transformer + MAE, ridge-initialised, with cis heads).
  - Blend weights are chosen per tier and modality on validation (`artifacts/final_spec.json`).

## Environment
- Windows, Python 3.13, `python -m venv .venv`.
- Install `torch` (cu126 wheels), `numpy pandas scikit-learn scipy pyarrow requests tabulate`.
- GPU used: RTX 4060 8 GB.
- Disk: about 250 GB if per-task checkpoints are saved. Keep `--save_task_ckpt 0`; ~30 GB is enough without them.
- Run every script from the repo root: `python -I -W ignore scripts/NN_x.py`.

## Pipeline (in order)
| Step | Script | Output |
|---|---|---|
| Download TCGA-HNSC from GDC (expr, CNV, 450K, MAF, clinical) | `01_download_gdc.py`, `01b_sample_metadata.py` | `data/raw` |
| Build matrices | `02_build_mutation.py`, `03_build_matrices.py` | |
| QC, preprocessing, fixed split | `04_cohort_qc.py`, `05_preprocess.py` | `data/processed`, `splits.json` (340 / 60 / 94, seeded) |
| CPTAC-HNSC (external validation only, zero-shot) | `01c_download_cptac.py`, `03b_build_cptac.py` | `data/processed_cptac` |
| Baselines: mean, ridge, kNN, vanilla AE | `07_baselines.py` | |
| Train base networks (sweeps v1–v7; final configs r1_s* = transformer, r3_s* = MAE, ridge-init, lr 1e-4) | `06_train.py`, `sweep_v*.sh` | |
| Add cis heads (exome-aware mutation channel; cis stats from the 340 training patients) | `14_train_cis.py` | |
| Choose the RidgeCis blend weights on validation | `15_select_blend.py` | |
| Refit every member on 400 patients at the chosen epochs | `12_refit_400.py` | |
| Evaluate, external validation, export, benchmark tables | `08_evaluate.py`, `10_external_and_export.py`, `11_benchmark_table.py --refit400` | |
| Embedding clinical demo | `09_embeddings_demo.py` | |
| Architecture benchmark (25 models) | `13_arch_bench.py` | |
| External baselines | `16_tmonet_baseline.py`, `17_mogonet_baseline.py` | |

**External baselines setup:** clone github.com/FengAoWang/TMO-Net and github.com/txWang/MOGONET into `../external/`.

## Key design decisions
- Choose everything on the 340/60 split, then refit on 400. The 94 test patients stay frozen.
- Cis features: a target gene's own values in the input omics, with an availability flag.
- Exome-aware mutation channel:
  - a protein-coding gene absent from the MAF is treated as wild-type;
  - a non-coding gene is treated as not assayed.
- Initialise the cis heads in closed form (`cis_init`) and give them a 10× learning rate.

## Final test results (Tier-1, all models refit on 400)
| Model | EXPR r | METH promoter / body r | CNV balanced accuracy | CNV ρ | GEN AUROC |
|---|---|---|---|---|---|
| OmicsBridge | 0.576 | 0.683 / 0.644 | 0.412 | 0.613 | 0.619 |
| Ridge | 0.565 | 0.672 / 0.636 | 0.386 | 0.597 | 0.616 |
| TMO-Net | 0.504 | 0.638 / 0.594 | 0.319 | 0.535 | 0.500 |

- CPTAC zero-shot: EXPR 0.403, METH promoter 0.476.
- MOGONET beats the embedding + logistic-regression probe on nodal N+ (0.77 vs 0.60).

## Open next steps
1. Fine-tune OmicsBridge on clinical labels directly (to close the nodal N+ gap to MOGONET).
2. Run TMO-Net with pan-cancer pretraining in a matched feature space.
3. Pan-cancer pretraining of OmicsBridge itself; n = 400 is the main limitation.
4. Correct the tissue-source-site batch effect.
5. Benchmark more published methods.

## Not in git (regenerate)
- `data/` (download scripts).
- `checkpoints/` and `artifacts/*.pt` (training).
- `logs/`.

## Running on a Linux HPC (PBS Pro, A100) — this rebuild
- **Environment:** `ob_torch` conda env, Python 3.11, `torch==2.7.1` from the cu118 index (the A100 nodes' driver
  515 cannot run CUDA-12 wheels), plus `numpy<2.3 pandas scikit-learn scipy pyarrow requests tabulate matplotlib
  umap-learn tensorboard`. `pbs/env.sh` activates it and pins one GPU.
- **Data from scratch:** `scripts/00_fetch_annotations.py` (HGNC, GPL13534 450K manifest, Xena GISTIC2 — previously
  undocumented manual downloads), then `01_download_gdc.py` / `01c_download_cptac.py`. Every GDC file is now
  md5-checked against the GDC manifest; `--seed-from MOD=DIR` reuses an earlier download only where the md5 matches.
- **Split:** `04_cohort_qc.py` keeps the committed `data/splits.json` when all its patients are complete in the
  current GDC release (they are: 494 → 340 / 60 / 94), so results compare directly with the published run.
- **Jobs:** `pbs/run.pbs` runs `pbs/jobs/<step>.sh` on one GPU (`qsub -q simulationq -v JOB=pbs/jobs/<step>.sh pbs/run.pbs`).
  Order: 01_build (CPU) → 12_baselines → 11_cis_r1/r3 + 10_base_r1/r3 → 16_arch_bench → 13_select_blend_ref340 →
  14_refit_baselines_tmonet → 20_gnn → 15_final_eval → 17_benchmark_plots. `pbs/driver*.sh` chain them from the
  login node instead of `-W depend` (finished jobs on this cluster can hang in state E and never release dependents);
  `pbs/reaper.sh` force-clears such jobs.
- **External baselines:** TMO-Net and MOGONET are cloned into `external/` (commits in `results/external_upstream_commits.txt`).
- **Fixes in this rebuild:** stale `artifacts/cis_stats*.npz` (statistics of the original data, silently reused by
  `omicsbridge/cis.py`) are no longer tracked and are regenerated; Windows-only paths in the baseline scripts replaced.
- **New baseline:** `scripts/20_gnn_baseline.py` — graph neural network on a patient-similarity graph, all 50 tasks,
  same validation-selection / 400-refit / single-test-evaluation protocol. Figures: `scripts/19_benchmark_plots.py`.

## Best-approach selection and extended benchmark (steps 21-24, Dec 11, 2026)

Run after the pipeline above (needs the 340 / 400 checkpoints, `results/baselines_test.json`, `tmonet_val.json`, `gnn_val.json`).

| Job (`pbs/jobs/`) | Script | Resource | What it does |
|---|---|---|---|
| `21_variant_selection.sh` | `scripts/21_variant_selection.py` | 1 GPU, ~20 min | 14 OmicsBridge variants on validation (cross-fitted blends) -> `results/variants/`, `figures/variants/` |
| `22a_bench_ob_classical.sh` | `scripts/22_benchmark_models.py mean ridge knn omicsbridge ob_* tmonet gnn` | 1 GPU, ~10 min | test predictions -> `artifacts/bench_preds/*.npz` (not in git) |
| `22c_bench_deep.sh` | `... vanilla_ae dae mlp vae pls` | 1 GPU, ~2 h (PLS ~75 min) | deep baselines + PLS |
| `22d_bench_rf.sh` | `... rf` | CPU (`run_cpu.pbs`, mediumq, 16 cores), ~15 min | random forest |
| `23_benchmark_stats.sh` | `scripts/23_benchmark_stats.py` | CPU, 8-16 cores, ~15 min | scoring, Wilcoxon / Friedman / bootstrap, figures -> `results/bench/`, `figures/bench/`; per-model cache in `artifacts/bench_scores/` (`--cached-only` re-plots in seconds) |
| `24_clinical.sh` | `scripts/24_clinical_benchmark.py` | 1 GPU, ~1 h | clinical endpoints incl. MOGONET -> `results/bench/clinical_benchmark.*` |

CPU job example: `qsub -q mediumq -l select=1:ncpus=16:mem=64gb -v JOB=pbs/jobs/22d_bench_rf.sh pbs/run_cpu.pbs`.
`scripts/07_baselines.py` now falls back to CPU when no GPU is visible (needed for the RF job).
