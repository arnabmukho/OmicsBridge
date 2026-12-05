# 450K probe -> gene/region mapping
Source: Illumina HumanMethylation450 manifest v1.1 (GEO GPL13534), hg19, UCSC RefGene annotation.
- cg probes only: 482421; removed chrX/chrY and probes with SNPs within 10 bp (Probe_SNPs_10).
- Each (UCSC_RefGene_Name, UCSC_RefGene_Group) pair is one probe->gene link (multi-gene probes kept for each gene).
- promoter = TSS1500, TSS200, 5'UTR, 1stExon; body = Body; 3'UTR probes are not used.
- If a probe is promoter for a gene via any transcript, it is used only for that gene's promoter.
- Gene names are then mapped to current HGNC symbols (omicsbridge/genes.py).
- Final table: 351157 probe-gene-region links, 315560 probes, 20235 RefGene names.
