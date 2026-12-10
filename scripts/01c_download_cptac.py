"""Step 1c: CPTAC-HNSC (GDC project CPTAC-3, head & neck squamous cases) open-access files.

Availability verified via the GDC API (see results/cptac_availability.json):
  MUT  : Masked Somatic Mutation (ensemble MAF)                      -> available
  EXPR : Gene Expression Quantification, STAR - Counts (TPM)          -> available
  CNV  : Gene Level Copy Number, AscatNGS (absolute CN; NO GISTIC)    -> available (discretised, see 03b)
  METH : Methylation Beta Value, Illumina Methylation EPIC (SeSAMe)   -> available (EPIC, not 450K;
         restricted to probes shared with the 450K annotation)
Usage: python -I scripts/01c_download_cptac.py --out data/raw_cptac
"""
import argparse, collections, json, sys
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module  # noqa: E402
dl = import_module("01_download_gdc")

HN_SITES = ["Other and ill-defined sites in lip, oral cavity and pharynx", "Larynx", "Floor of mouth", "Base of tongue",
            "Other and unspecified parts of tongue", "Gum", "Palate", "Tonsil", "Oropharynx",
            "Other and unspecified parts of mouth", "Lip", "Hypopharynx"]
Q = {"MUT": [("data_type", "Masked Somatic Mutation")],
     "EXPR": [("data_type", "Gene Expression Quantification"), ("analysis.workflow_type", "STAR - Counts")],
     "CNV": [("data_type", "Gene Level Copy Number"), ("analysis.workflow_type", "AscatNGS")],
     "METH": [("data_type", "Methylation Beta Value"), ("platform", "Illumina Methylation Epic")],
     "CLIN": [("data_type", "Clinical Supplement")]}


def query(mod):
    content = [{"op": "in", "content": {"field": "cases.project.project_id", "value": ["CPTAC-3"]}},
               {"op": "in", "content": {"field": "cases.disease_type", "value": ["Squamous Cell Neoplasms"]}},
               {"op": "in", "content": {"field": "cases.primary_site", "value": HN_SITES}},
               {"op": "in", "content": {"field": "access", "value": ["open"]}}]
    content += [{"op": "in", "content": {"field": f, "value": [v]}} for f, v in Q[mod]]
    r = requests.post(f"{dl.GDC}/files", json={"filters": {"op": "and", "content": content}, "fields": dl.FIELDS,
                                                "size": 5000}, timeout=120).json()
    rows = []
    for h in r["data"]["hits"]:
        for c in h.get("cases", [{}]):
            for s in c.get("samples") or [{}]:
                rows.append({"modality": mod, "file_id": h["file_id"], "file_name": h["file_name"],
                             "file_size": h.get("file_size"), "md5": h.get("md5sum"), "case": c.get("submitter_id"),
                             "sample": s.get("submitter_id"), "sample_type": s.get("sample_type")})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/raw_cptac"); ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--seed-from", nargs="*", default=[], metavar="MOD=DIR", help="reuse md5-verified files from an earlier download")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    man = pd.concat([query(m) for m in Q], ignore_index=True)
    man.to_csv(out / "gdc_manifest.csv", index=False)
    tum = man[man.sample_type.fillna("").str.contains("Primary Tumor")]
    av = {m: {"files": int(man[man.modality == m].file_id.nunique()), "cases": int(man[man.modality == m].case.nunique()),
              "tumor_cases": int(tum[tum.modality == m].case.nunique())} for m in Q}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/cptac_availability.json").write_text(json.dumps(av, indent=1))
    print(json.dumps(av, indent=1))
    if not a.manifest_only:
        for m in Q:
            for sf in a.seed_from:
                k, d = sf.split("=", 1)
                if k == m:
                    print(m, "seeded (md5-verified):", dl.seed_from_cache(man, m, out / m, Path(d)), flush=True)
            dl.download(sorted(man.loc[man.modality == m, "file_id"].unique()), out / m)
            bad = dl.verify(man, m, out / m)
            print(m, "md5 check:", "all OK" if not bad else f"{len(bad)} BAD", flush=True)
            if bad:
                raise SystemExit(f"md5 mismatch in {m}")
