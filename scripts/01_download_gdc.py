"""Step 1: download TCGA-HNSC open-access omics from the GDC API.

Modalities (all open access, GDC data release current at download time):
  MUT  : Masked Somatic Mutation (per-aliquot MAF, ensemble-merged)
  CNV  : Gene Level Copy Number Scores (GISTIC2 thresholded, -2..+2)  [project-level file]
         Gene Level Copy Number (ASCAT, per-sample)                    [backup]
  METH : Methylation Beta Value, Illumina Human Methylation 450
  EXPR : Gene Expression Quantification, STAR - Counts (contains tpm_unstranded)
  CLIN : Clinical supplement (BCR XML/TSV) for downstream demo

Usage: python -I scripts/01_download_gdc.py --out data/raw [--manifest-only]
"""
import argparse, json, os, shutil, tarfile, time
from pathlib import Path
import requests
import pandas as pd

GDC = "https://api.gdc.cancer.gov"
PROJECT = "TCGA-HNSC"
QUERIES = {
    "MUT": [("data_type", "Masked Somatic Mutation")],
    "CNV_GISTIC": [("data_type", "Gene Level Copy Number Scores")],
    "CNV_GENE": [("data_type", "Gene Level Copy Number")],
    "METH": [("data_type", "Methylation Beta Value"), ("platform", "Illumina Human Methylation 450")],
    "EXPR": [("data_type", "Gene Expression Quantification"), ("analysis.workflow_type", "STAR - Counts")],
    "CLIN": [("data_type", "Clinical Supplement"), ("data_format", "BCR XML")],
}
FIELDS = ",".join([
    "file_id", "file_name", "file_size", "data_type", "platform", "analysis.workflow_type",
    "cases.submitter_id", "cases.samples.submitter_id", "cases.samples.sample_type",
    "cases.samples.is_ffpe", "cases.samples.preservation_method",
])


def query(mod):
    content = [{"op": "in", "content": {"field": "cases.project.project_id", "value": [PROJECT]}},
               {"op": "in", "content": {"field": "access", "value": ["open"]}}]
    content += [{"op": "in", "content": {"field": f, "value": [v]}} for f, v in QUERIES[mod]]
    r = requests.post(f"{GDC}/files", json={"filters": {"op": "and", "content": content},
                                             "fields": FIELDS, "size": 5000, "format": "json"}, timeout=120)
    r.raise_for_status()
    rows = []
    for h in r.json()["data"]["hits"]:
        for c in h.get("cases", [{}]):
            samples = c.get("samples") or [{}]
            for s in samples:
                rows.append({"modality": mod, "file_id": h["file_id"], "file_name": h["file_name"],
                             "file_size": h.get("file_size"), "case": c.get("submitter_id"),
                             "sample": s.get("submitter_id"), "sample_type": s.get("sample_type"),
                             "is_ffpe": s.get("is_ffpe"), "preservation": s.get("preservation_method")})
    return pd.DataFrame(rows)


def download(ids, dest, chunk=10, tag=""):
    dest.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (dest / i).exists()]
    for k in range(0, len(todo), chunk):
        batch = todo[k:k + chunk]
        for attempt in range(8):
            tmp = dest.parent / f".tmp_{dest.name}{tag}"
            shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
            try:
                with requests.post(f"{GDC}/data", json={"ids": batch}, timeout=900, stream=True) as r:
                    r.raise_for_status()
                    blob = tmp / "payload"
                    with open(blob, "wb") as fh:
                        for part in r.iter_content(1 << 20):
                            fh.write(part)
                    cd = r.headers.get("Content-Disposition", "f=file")
                if len(batch) == 1:
                    (tmp / batch[0]).mkdir()
                    blob.rename(tmp / batch[0] / cd.split("filename=")[-1].strip('"'))
                else:
                    with tarfile.open(blob, mode="r:gz") as tf:
                        tf.extractall(tmp, filter="data")
                    blob.unlink()
                for i in batch:  # verify, then move complete folders into place
                    if not (tmp / i).is_dir():
                        raise IOError(f"missing {i} in archive")
                for i in batch:
                    shutil.move(str(tmp / i), str(dest / i))
                break
            except Exception as e:  # truncated archive / transient GDC error
                print("retry", attempt, repr(e)[:200], flush=True); time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("GDC download failed")
        print(f"{dest.name}: {min(k + chunk, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(QUERIES))
    ap.add_argument("--shard", default="0/1", help="i/n: download every n-th file starting at i (parallel runs)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = pd.concat([query(m) for m in QUERIES], ignore_index=True)
    man.to_csv(out / "gdc_manifest.csv", index=False)
    print(man.groupby("modality").agg(files=("file_id", "nunique"), cases=("case", "nunique"),
                                      GB=("file_size", lambda s: s.drop_duplicates().sum() / 1e9)))
    if not a.manifest_only:
        for m in a.only:
            i, n = map(int, a.shard.split("/"))
            ids = sorted(man.loc[man.modality == m, "file_id"].unique())[i::n]
            download(ids, out / m, tag=f"_{i}")
