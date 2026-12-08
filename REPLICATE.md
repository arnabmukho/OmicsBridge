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
