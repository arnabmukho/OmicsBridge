"""Step 2a: per-patient x per-gene mutation matrices from GDC masked somatic MAFs.

Filter: protein-altering variants only (Variant_Classification in KEEP).
Outputs (data/processed): mut_binary.parquet (0/1), mut_counts.parquet (variant counts),
mut_filter_summary.csv (variants kept/dropped per class).
Only primary-tumour (sample code 01) aliquots are used; one tumour sample per patient.
"""
import glob, gzip, sys
from pathlib import Path
import pandas as pd

KEEP = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
        "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
COLS = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"]

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/MUT")
out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
frames = []
for f in glob.glob(str(raw / "*" / "*.maf.gz")):
    frames.append(pd.read_csv(f, sep="\t", comment="#", usecols=COLS, low_memory=False))
maf = pd.concat(frames, ignore_index=True)
maf["sample"] = maf.Tumor_Sample_Barcode.str[:15]
maf["patient"] = maf.Tumor_Sample_Barcode.str[:12]
maf = maf[maf["sample"].str[13:15] == "01"]
summary = maf.Variant_Classification.value_counts().rename("n").to_frame()
summary["kept"] = summary.index.isin(KEEP)
summary.to_csv(out / "mut_filter_summary.csv")

all_patients = sorted(maf.patient.unique())  # patients with a MAF (incl. zero kept variants)
k = maf[maf.Variant_Classification.isin(KEEP)]
counts = (k.groupby(["patient", "Hugo_Symbol"]).size().unstack(fill_value=0)
          .reindex(all_patients, fill_value=0).astype("int16"))
counts.columns.name = None; counts.index.name = "patient"
counts.to_parquet(out / "mut_counts.parquet")
(counts > 0).astype("int8").to_parquet(out / "mut_binary.parquet")

print(summary)
print("patients", counts.shape[0], "genes", counts.shape[1])
print("TP53 mutated fraction: %.3f" % (counts["TP53"] > 0).mean())
print("median protein-altering mutations/patient:", int(counts.sum(1).median()))
