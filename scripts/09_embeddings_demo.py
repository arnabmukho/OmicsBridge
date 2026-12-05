"""Step 8: save per-patient embeddings and a minimal clinical-signal demo (NOT full fine-tuning).

Clinical endpoints parsed from GDC BCR XML (baseline record; any follow-up 'YES' counts for NTE):
  hpv_p16      : HPV status by p16 IHC (Positive vs Negative)
  nodal_N+     : pathologic N stage N1-N3 vs N0  (nodal metastasis)
  new_tumor_event : any new tumour event after initial treatment (recurrence/progression proxy)
  death_2y     : death within 730 days (patients censored before 730 d excluded)
Demo: L2 logistic regression fit on TRAIN+VAL embeddings, evaluated on TEST (AUROC), compared with
the same classifier on PCA(50) of the concatenated raw model-space inputs. Bootstrap 95% CI.
Outputs: artifacts/embeddings_<run>.parquet, results/clinical_demo_<run>.csv, data/processed/clinical.csv
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omicsbridge.embed import extract_embeddings  # noqa: E402
from omicsbridge.predict import load  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "final"


def tag(xml, name):
    m = re.search(rf"<[a-z_]+:{name}\b[^>]*>([^<]+)<", xml)
    return m.group(1).strip() if m else None


rows = []
for f in glob.glob(str(ROOT / "data/raw/CLIN/*/*.xml")):
    x = open(f, encoding="utf-8").read()
    pid = tag(x, "bcr_patient_barcode")
    if not pid: continue
    nte = re.findall(r"new_tumor_event_after_initial_treatment\b[^>]*>([^<]+)<", x)
    rows.append({"patient": pid, "vital_status": tag(x, "vital_status"), "days_to_death": tag(x, "days_to_death"),
                 "days_to_last_followup": tag(x, "days_to_last_followup"), "hpv_p16": tag(x, "hpv_status_by_p16_testing"),
                 "pathologic_N": tag(x, "pathologic_N"), "stage": tag(x, "pathologic_stage"),
                 "nte_any": ("YES" in nte) if nte else None})
clin = pd.DataFrame(rows).drop_duplicates("patient").set_index("patient")
clin.to_csv(ROOT / "data/processed/clinical.csv")

ends = pd.DataFrame(index=clin.index)
ends["hpv_p16"] = clin.hpv_p16.map({"Positive": 1, "Negative": 0})
ends["nodal_N+"] = clin.pathologic_N.map(lambda s: np.nan if not isinstance(s, str) or s.startswith("NX") else float(not s.startswith("N0")))
ends["new_tumor_event"] = clin.nte_any.map({True: 1.0, False: 0.0})
dd = pd.to_numeric(clin.days_to_death, errors="coerce"); fu = pd.to_numeric(clin.days_to_last_followup, errors="coerce")
ends["death_2y"] = np.where(dd <= 730, 1.0, np.where(fu >= 730, 0.0, np.nan))

model, D = load(run)
S = D.splits; dev_ids = S["train"] + S["val"]; test_ids = S["test"]
E = extract_embeddings(D.patients, run=run)
E.to_parquet(ROOT / f"artifacts/embeddings_{run}.parquet")
raw = np.concatenate([D.x[m].cpu().numpy() for m in ("GEN", "CNV", "METH", "EXPR")], 1)
R = pd.DataFrame(raw, index=D.patients)
pca = make_pipeline(StandardScaler(), PCA(50, random_state=0)).fit(R.loc[dev_ids])
Rp = pd.DataFrame(pca.transform(R), index=D.patients)

res, rng = [], np.random.default_rng(0)
for ep in ends.columns:
    y = ends[ep].dropna()
    tr = [p for p in dev_ids if p in y.index]; te = [p for p in test_ids if p in y.index]
    if len(set(y.loc[te])) < 2: continue
    for name, F in (("OmicsBridge embedding", E), ("PCA-50 raw omics", Rp)):
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=5000))
        clf.fit(F.loc[tr], y.loc[tr]); p = clf.predict_proba(F.loc[te])[:, 1]; yt = y.loc[te].to_numpy()
        boots = [roc_auc_score(yt[b], p[b]) for b in (rng.integers(0, len(yt), len(yt)) for _ in range(1000)) if len(set(yt[b])) > 1]
        res.append({"endpoint": ep, "features": name, "n_train": len(tr), "n_test": len(te), "pos_rate_test": float(yt.mean()),
                    "test_auroc": roc_auc_score(yt, p), "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
out = pd.DataFrame(res); out.to_csv(ROOT / f"results/clinical_demo_{run}.csv", index=False)
print(out.round(3).to_string())
