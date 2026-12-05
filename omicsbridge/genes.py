"""Gene identifier harmonisation to current approved HGNC symbols.

Source: HGNC complete set (hgnc_complete_set.txt, downloaded from the HGNC Google-storage
mirror; download date recorded in data/annotation/hgnc_version.txt).
Rules, applied in order:
  1. Ensembl gene ID (version stripped) -> approved symbol    [expression only]
  2. symbol already approved                                   -> keep
  3. symbol is a unique previous symbol of one approved gene   -> that gene
  4. symbol is a unique alias of one approved gene             -> that gene
  otherwise unmapped (dropped and counted in QC).
"""
from functools import lru_cache
from pathlib import Path
import pandas as pd

HGNC = Path(__file__).resolve().parents[1] / "data/annotation/dl/hgnc_complete_set.txt"


@lru_cache(None)
def _tables():
    h = pd.read_csv(HGNC, sep="\t", dtype=str, usecols=["symbol", "status", "alias_symbol",
                                                        "prev_symbol", "ensembl_gene_id"])
    h = h[h.status == "Approved"]
    approved = set(h.symbol)
    ens = dict(zip(h.ensembl_gene_id.dropna(), h.loc[h.ensembl_gene_id.notna(), "symbol"]))

    def unique_map(col):
        s = h[["symbol", col]].dropna()
        s = s.assign(k=s[col].str.split("|")).explode("k")
        s = s[~s.k.isin(approved)]
        counts = s.k.value_counts()
        s = s[s.k.isin(counts[counts == 1].index)]
        return dict(zip(s.k, s.symbol))

    return approved, ens, unique_map("prev_symbol"), unique_map("alias_symbol")


def to_hgnc(symbols, ensembl=None):
    """Return a list of approved HGNC symbols (or None) aligned to `symbols`."""
    approved, ens, prev, alias = _tables()
    out = []
    for i, s in enumerate(symbols):
        e = None if ensembl is None else str(ensembl[i]).split(".")[0]
        if e is not None and e in ens:
            out.append(ens[e])
        elif s in approved:
            out.append(s)
        else:
            out.append(prev.get(s) or alias.get(s))
    return out


def harmonise_columns(df, how="mean", ensembl=None):
    """Rename df columns to HGNC; drop unmapped; collapse duplicates with `how`."""
    new = to_hgnc(list(df.columns), ensembl)
    keep = [n is not None for n in new]
    d = df.loc[:, keep].copy()
    d.columns = [n for n in new if n is not None]
    stats = {"input": df.shape[1], "mapped": int(sum(keep)), "unmapped": int(len(keep) - sum(keep))}
    if d.columns.duplicated().any():
        d = d.T.groupby(level=0).agg(how).T
    stats["final_unique"] = d.shape[1]
    return d, stats
