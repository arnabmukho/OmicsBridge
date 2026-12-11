"""Package the final OmicsBridge model for release (used by omicsbridge.pretrained.OmicsBridgePretrained).

usage: python scripts/export_weights.py OUT_DIR [--fp32]

OUT_DIR/
  manifest.json                     runs, blend weights, test metrics, sha256 of every file
  networks/<run>/config.json        architecture / training config of each ensemble member (10)
  networks/<run>/{GEN,CNV,METH,EXPR}.pt   per-target-modality checkpoint (state dict; fp16 unless --fp32)
  networks/<first run>/embed.pt     checkpoint used for patient embeddings
  preprocessing/                    model-space definition (genes, scalers), cis statistics, GEN thresholds,
                                    RidgeCis penalties, protein-coding gene list
  reference/                        400 TCGA-HNSC development patients in model space + their cis channels
                                    (RidgeCis is refitted on them at load time; open-access-derived)
Source: artifacts/final_spec.json (10-member +cis ensemble refitted on 400 patients, RidgeCis blend weights).
"""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from omicsbridge.data import OmicsData  # noqa: E402
from omicsbridge.cis import attach_cis  # noqa: E402
from omicsbridge.model import MODS  # noqa: E402

out = Path(sys.argv[1]); fp32 = "--fp32" in sys.argv
spec = json.loads((ROOT / "artifacts/final_spec.json").read_text())
CK = ROOT / "artifacts/checkpoints"


def save_state(src, dst):
    sd = torch.load(src, map_location="cpu", weights_only=False)["state"]
    if not fp32:
        sd = {k: v.half() if v.is_floating_point() else v for k, v in sd.items()}
    torch.save(sd, dst)


for run in spec["runs"]:
    d = out / "networks" / run; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "logs" / run / "config.json", d / "config.json")
    for m in MODS:
        save_state(CK / run / f"best_mod_{m}.pt", d / f"{m}.pt")
    print("exported", run, flush=True)
save_state(CK / spec["runs"][0] / "best.pt", out / "networks" / spec["runs"][0] / "embed.pt")

pre = out / "preprocessing"; pre.mkdir(parents=True, exist_ok=True)
cfg = json.loads((ROOT / "artifacts/transform_config.json").read_text()); cfg.pop("patients", None)
(pre / "transform_config.json").write_text(json.dumps(cfg))
shutil.copy(ROOT / "artifacts/scalers.npz", pre / "scalers.npz")
shutil.copy(ROOT / "artifacts/cis_stats_v2.npz", pre / "cis_stats.npz")
shutil.copy(ROOT / "artifacts/gen_thresholds.json", pre / "gen_thresholds.json")
base = json.loads((ROOT / "results/baselines_test.json").read_text())
(pre / "ridge_alphas.json").write_text(json.dumps({t: v["ridge"]["alpha"] for t, v in base.items()}, indent=1))
gt = pd.read_csv(ROOT / "data/processed/expr_gene_types.csv")
(pre / "protein_coding_genes.txt").write_text("\n".join(sorted(set(gt.loc[gt.gene_type == "protein_coding", "gene_name"]))))

D = OmicsData("cpu"); attach_cis(D, device="cpu"); dev = torch.cat([D.idx["train"], D.idx["val"]])   # same order as the refit
ref = out / "reference"; ref.mkdir(parents=True, exist_ok=True)
np.savez_compressed(ref / "train_model_space.npz", **{m: D.x[m][dev].numpy() for m in MODS},
                    CNV_state=(D.cnv_class[dev] - 2).numpy().astype(np.int8), patients=np.array([D.patients[i] for i in dev.tolist()]))
np.savez_compressed(ref / "train_cis.npz", **{t: v[dev].numpy() for t, v in D.cis.items()})

files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
sha = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
man = {"name": "OmicsBridge", "version": "1.0", "cohort": "TCGA-HNSC (400 development patients)",
       "runs": spec["runs"], "ridge_blend": spec["ridge_blend"], "weights_dtype": "float32" if fp32 else "float16",
       "description": spec["description"], "files": sha,
       "size_bytes": sum(p.stat().st_size for p in files)}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print(f"done: {len(files)} files, {man['size_bytes'] / 1e9:.2f} GB -> {out}")
