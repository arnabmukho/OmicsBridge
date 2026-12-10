# matrices -> cohort QC + split -> model-space preprocessing -> CPTAC harmonisation (CPU)
python -I scripts/03_build_matrices.py MUT CNV EXPR METH
python -I scripts/04_cohort_qc.py
python -I scripts/05_preprocess.py
python -I scripts/03b_build_cptac.py
