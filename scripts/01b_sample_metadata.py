"""Step 1b: sample-level metadata (sample type, preservation method / FFPE) from GDC /cases.
The /files endpoint returns is_ffpe = null for HNSC; preservation_method on /cases is populated.
Output: data/processed/gdc_sample_ffpe.csv
"""
from pathlib import Path
import requests, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
r = requests.post("https://api.gdc.cancer.gov/cases", json={
    "filters": {"op": "in", "content": {"field": "project.project_id", "value": ["TCGA-HNSC"]}},
    "fields": "submitter_id,samples.submitter_id,samples.sample_type,samples.is_ffpe,"
              "samples.preservation_method,samples.portions.is_ffpe",
    "size": 2000, "format": "json"}, timeout=120).json()
rows = []
for c in r["data"]["hits"]:
    for s in c.get("samples", []):
        pf = [p.get("is_ffpe") for p in s.get("portions", []) or []]
        rows.append(dict(patient=c["submitter_id"], sample=s["submitter_id"], sample_type=s.get("sample_type"),
                         is_ffpe=s.get("is_ffpe"), portion_ffpe=any(x is True for x in pf),
                         preservation=s.get("preservation_method")))
out = ROOT / "data/processed/gdc_sample_ffpe.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out, len(rows))
