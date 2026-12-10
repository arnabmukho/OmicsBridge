"""MOGONET baseline on the identical HNSC split (authors' code, unmodified: ../external/MOGONET).

MOGONET is a multi-omics CLASSIFIER (per-omics GCN on a patient-similarity graph + VCDN cross-omics
fusion); it has no cross-omics generation mode, so it is compared on the clinical endpoints of
scripts/09_embeddings_demo.py (HPV p16, nodal N+, new tumour event, death within 2 years), on the same
development (train+val, 400) / test (94) patients, with the 4 OmicsBridge model-space omics as views.

Authors' recipe: GCN encoders + Classifier_1 per view, VCDN fusion, 500 GCN pre-training epochs (lr 1e-3),
then joint training (lr_e 5e-4, lr_c 1e-3), class-balanced sample weights, cosine adjacency with
`adj_parameter` edges per node, transductive graph (test patients are nodes, their labels unused).
Hidden dims [200, 200, 100] (their ROSMAP setting, closest in n).
Selection on VALIDATION (train 340 -> val 60): adj_parameter in {2, 10} (their two settings) and the number
of joint epochs in {50, 100, ..., 2500} by val AUROC. Refit on all 400 with the chosen setting -> test AUROC
(+ 1000-bootstrap 95% CI, same seed as the OmicsBridge demo).
Writes results/mogonet_clinical.csv.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(next((p for p in (ROOT / "external/MOGONET", ROOT.parent / "external/MOGONET") if p.exists()), ROOT / "external/MOGONET")))
np.asscalar = getattr(np, "asscalar", lambda a: a.item())  # removed in NumPy >= 1.23; exact equivalent
from models import init_model_dict, init_optim  # noqa: E402  (authors' code)
from train_test import train_epoch, test_epoch, gen_trte_adj_mat  # noqa: E402
from utils import one_hot_tensor, cal_sample_weight  # noqa: E402
from omicsbridge.data import OmicsData  # noqa: E402

D = OmicsData("cuda"); S = D.splits; pos = {p: i for i, p in enumerate(D.patients)}
VIEWS = ("GEN", "CNV", "METH", "EXPR")
clin = pd.read_csv(ROOT / "data/processed/clinical.csv", index_col=0)
ends = pd.DataFrame(index=clin.index)
ends["hpv_p16"] = clin.hpv_p16.map({"Positive": 1, "Negative": 0})
ends["nodal_N+"] = clin.pathologic_N.map(lambda s: np.nan if not isinstance(s, str) or s.startswith("NX") else float(not s.startswith("N0")))
ends["new_tumor_event"] = clin.nte_any.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
dd = pd.to_numeric(clin.days_to_death, errors="coerce"); fu = pd.to_numeric(clin.days_to_last_followup, errors="coerce")
ends["death_2y"] = np.where(dd <= 730, 1.0, np.where(fu >= 730, 0.0, np.nan))


def run(tr_ids, te_ids, y, adj_parameter, epochs_eval, seed=0):
    """Authors' train_test() loop on in-memory data; returns {epoch: test-node probabilities}."""
    torch.manual_seed(seed); np.random.seed(seed)
    itr, ite = [pos[p] for p in tr_ids], [pos[p] for p in te_ids]
    data_tr = [D.x[v][itr].float().clone() for v in VIEWS]
    data_trte = [torch.cat([D.x[v][itr], D.x[v][ite]]).float() for v in VIEWS]
    trte_idx = {"tr": list(range(len(itr))), "te": list(range(len(itr), len(itr) + len(ite)))}
    ytr = np.array([y[p] for p in tr_ids]).astype(int)
    lab = torch.LongTensor(ytr).cuda(); oh = one_hot_tensor(lab.cpu(), 2).cuda()
    sw = torch.FloatTensor(cal_sample_weight(ytr, 2)).cuda()
    adj_tr, adj_te = gen_trte_adj_mat(data_tr, data_trte, trte_idx, adj_parameter)
    md = init_model_dict(len(VIEWS), 2, [x.shape[1] for x in data_tr], [200, 200, 100], 2 ** len(VIEWS))
    for m in md: md[m].cuda()
    od = init_optim(len(VIEWS), md, 1e-3, 1e-3)
    for _ in range(500):
        train_epoch(data_tr, adj_tr, lab, oh, sw, md, od, train_VCDN=False)
    od = init_optim(len(VIEWS), md, 5e-4, 1e-3); out = {}
    for ep in range(1, max(epochs_eval) + 1):
        train_epoch(data_tr, adj_tr, lab, oh, sw, md, od)
        if ep in epochs_eval:
            with torch.no_grad():
                out[ep] = test_epoch(data_trte, adj_te, trte_idx["te"], md)[:, 1]
    return out


if __name__ == "__main__":
    EPS = list(range(50, 2501, 50)); rows = []; rng = np.random.default_rng(0)
    for ep_name in ends.columns:
        y = ends[ep_name].dropna()
        tr = [p for p in S["train"] if p in y.index and p in pos]; va = [p for p in S["val"] if p in y.index and p in pos]
        te = [p for p in S["test"] if p in y.index and p in pos]
        if len(set(y.loc[te])) < 2 or len(set(y.loc[va])) < 2: continue
        best = (-1, None, None)
        for adj in (2, 10):
            pv = run(tr, va, y, adj, EPS); yv = y.loc[va].to_numpy()
            for e, p in pv.items():
                a = roc_auc_score(yv, p)
                if a > best[0]: best = (a, adj, e)
        val_auc, adj, e = best
        p = run(tr + va, te, y, adj, [e])[e]; yt = y.loc[te].to_numpy()
        boots = [roc_auc_score(yt[b], p[b]) for b in (rng.integers(0, len(yt), len(yt)) for _ in range(1000)) if len(set(yt[b])) > 1]
        rows.append({"endpoint": ep_name, "features": "MOGONET (4-omics GCN + VCDN)", "n_train": len(tr) + len(va), "n_test": len(te),
                     "adj_parameter": adj, "epochs": e, "val_auroc": val_auc, "test_auroc": roc_auc_score(yt, p),
                     "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/mogonet_clinical.csv", index=False)
