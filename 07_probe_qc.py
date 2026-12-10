"""
07_probe_qc.py - technical check that the microarray probe sets measure the same biology as TCGA RNA-seq.
Uses NO survival information.  For the 12 locked genes (+CD8A as a reference immune gene) it compares the gene-gene
correlation pattern in TCGA with the pattern in each GEO cohort, and each gene's correlation with the cohort's own HLA/WNT scores.
Run: python 07_probe_qc.py        Writes results/probe_qc_report.txt
"""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
import config as C
sys.path.insert(0, str(C.ROOT / "src")); import geo
lock = json.load(open(C.RESULTS / "triage_fit_tcga.json"))
genes = lock["wnt_genes"] + lock["hla_genes"]
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# TCGA
_f = pd.read_csv(C.RESULTS / "tcga_features.csv"); ids = _f.SAMPLE_ID[_f.complete]
rna = pd.read_csv(C.TCGA_DIR / "data_mrna_seq_v2_rsem.txt", sep="\t", low_memory=False)
rna = rna[rna.Hugo_Symbol.isin(genes)].drop(columns="Entrez_Gene_Id").groupby("Hugo_Symbol").mean()
T = np.log2(rna[ids].astype(float) + 1).T[genes]

a570 = geo.read_annotation(C.GEO_DIR / "GPL570-55999.txt"); a96 = geo.read_annotation(C.GEO_DIR / "GPL96-57554.txt")
pt = geo.probe_table(genes, a570, a96); pr = pt[pt.on_gpl96_same_gene]
def cohort(f, tissue_filter):
    ex, ph, _ = geo.read_series_matrix(C.GEO_DIR / f)
    keep = tissue_filter(ph); ex = ex[ph.index[keep]]
    return geo.gene_matrix(np.log2(np.maximum(ex.astype(float), 1.0)), pr, genes)[genes]
G31 = cohort("GSE31210_series_matrix.txt.gz", lambda p: p.tissue == "primary lung tumor")
G68 = cohort("GSE68465_series_matrix.txt.gz", lambda p: p.disease_state == "Lung Adenocarcinoma")

iu = np.triu_indices(len(genes), 1)
ct = T.corr(method="spearman").values[iu]
say("=== similarity of the 12-gene correlation pattern (Spearman) between TCGA and each array cohort ===")
for nm, g in (("GSE31210", G31), ("GSE68465", G68)):
    ca = g.corr(method="spearman").values[iu]
    say(f"{nm}: n = {len(g)}; correlation of the 66 gene-pair correlations with TCGA: rho = {stats.spearmanr(ct, ca)[0]:.2f}")
say("\n=== within-cohort Spearman correlations: each gene with the HLA mean and with the WNT mean (mean of the OTHER genes) ===")
rows = []
for nm, g in (("TCGA", T), ("GSE31210", G31), ("GSE68465", G68)):
    for gene in genes:
        grp = lock["hla_genes"] if gene in lock["hla_genes"] else lock["wnt_genes"]
        others = [x for x in grp if x != gene]
        rows.append(dict(cohort=nm, gene=gene, group="HLA" if gene in lock["hla_genes"] else "WNT",
                         rho_with_other_genes_in_set=stats.spearmanr(g[gene], g[others].mean(axis=1))[0]))
r = pd.DataFrame(rows).pivot(index=["group", "gene"], columns="cohort", values="rho_with_other_genes_in_set")[["TCGA", "GSE31210", "GSE68465"]]
say(r.round(2).to_string())
say("\nmean spread (SD of the log2 gene score) per cohort - a tiny SD means the score barely varies and cannot rank patients:")
for nm, g in (("TCGA", T), ("GSE31210", G31), ("GSE68465", G68)):
    say(f"  {nm}: WNT score SD = {g[lock['wnt_genes']].mean(axis=1).std():.2f}, HLA score SD = {g[lock['hla_genes']].mean(axis=1).std():.2f}")
open(C.RESULTS / "probe_qc_report.txt", "w").write("\n".join(log))
