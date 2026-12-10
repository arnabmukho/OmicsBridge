"""Step 0: reference annotations that the pipeline reads from data/annotation/dl/ (not in git).

  hgnc_complete_set.txt : HGNC complete set (current approved symbols, previous symbols, aliases, Ensembl IDs)
  gpl.csv.gz            : Illumina HumanMethylation450 manifest v1.1 (GEO GPL13534 supplementary file)
  ../../raw/CNV_GISTIC/g.gz : TCGA-HNSC GISTIC2 all_thresholded.by_genes (Broad Firehose, via UCSC Xena)
Download dates and sizes are written to data/annotation/dl/SOURCES.json.
Usage: python -I scripts/00_fetch_annotations.py
"""
import datetime, json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "data/annotation/dl"; DL.mkdir(parents=True, exist_ok=True)
SRC = {
    DL / "hgnc_complete_set.txt": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
    DL / "gpl.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz",
    ROOT / "data/raw/CNV_GISTIC/g.gz": "https://tcga.xenahubs.net/download/TCGA.HNSC.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
}
log = {}
for dest, url in SRC.items():
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as fh:
                for b in r.iter_content(1 << 20):
                    fh.write(b)
            tmp.rename(dest)
    log[str(dest.relative_to(ROOT))] = {"url": url, "bytes": dest.stat().st_size,
                                        "date": datetime.date.fromtimestamp(dest.stat().st_mtime).isoformat()}
    print(dest.name, log[str(dest.relative_to(ROOT))], flush=True)
(DL / "SOURCES.json").write_text(json.dumps(log, indent=1))
(ROOT / "data/annotation/hgnc_version.txt").write_text(log["data/annotation/dl/hgnc_complete_set.txt"]["date"] + "\n")
