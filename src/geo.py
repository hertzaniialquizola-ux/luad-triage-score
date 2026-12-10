"""
geo.py - read GEO series-matrix files and Affymetrix annotation files, and build FIXED probe sets per gene.

Probe rule (fixed before any validation result was looked at):
  gene value = mean of log2 intensity over ALL probe sets that (a) are annotated to the gene in the GPL570 annotation,
  (b) are not AFFX controls, and (c) for the shared genes, exist on BOTH GPL570 and GPL96 - so the SAME probes are used
  in GSE31210 and GSE68465.  Genes without any shared probe (CD274, AXIN2, TIGIT) are reported as 'not on GPL96'.
"""
import gzip, re
import numpy as np
import pandas as pd


def read_series_matrix(path):
    """Returns (expr DataFrame probes x GSM, pheno DataFrame GSM x characteristics, series_info dict)."""
    meta = {}; chars = []; start = None
    with gzip.open(path, "rt", errors="replace") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.startswith("!series_matrix_table_begin"):
            start = i + 1; break
        if line.startswith("!Sample_characteristics_ch1"):
            chars.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])
        elif line.startswith("!Sample_") or line.startswith("!Series_"):
            k, *v = line.rstrip("\n").split("\t"); meta.setdefault(k, [x.strip().strip('"') for x in v])
    gsm = meta["!Sample_geo_accession"]
    ph = [dict() for _ in gsm]
    for row in chars:                                    # rows are NOT aligned across samples -> parse per sample
        for j, cell in enumerate(row):
            if ": " in cell:
                k, v = cell.split(": ", 1); k = k.strip().lower()
                key = k; n = 2
                while key in ph[j]: key = f"{k}#{n}"; n += 1
                ph[j][key] = v.strip()
    pheno = pd.DataFrame(ph, index=gsm)
    pheno["title"] = meta["!Sample_title"]; pheno["platform"] = meta["!Sample_platform_id"]
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("!series_matrix_table_end"))
    from io import StringIO
    expr = pd.read_csv(StringIO("".join(lines[start:end])), sep="\t", index_col=0, na_values=["null", ""])
    expr.columns = [c.strip('"') for c in expr.columns]; expr.index = [str(i).strip('"') for i in expr.index]
    return expr, pheno, meta


def read_annotation(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(("#", "^", "!")): continue
            rows.append(line.rstrip("\n").split("\t"))
    hdr, body = rows[0], rows[1:]
    a = pd.DataFrame(body, columns=hdr[:len(body[0])] if len(hdr) >= len(body[0]) else hdr)
    sym = a["Gene Symbol"].fillna("") if "Gene Symbol" in a else a["Gene symbol"].fillna("")
    a["symbols"] = [[s.strip() for s in x.split("///") if s.strip()] for x in sym]
    return a.set_index("ID")


def probe_table(genes, ann570, ann96):
    """One row per (gene, probe). 'shared' = probe id also on GPL96 AND annotated to the same gene there."""
    out = []
    for g in genes:
        for pid, syms in ann570["symbols"].items():
            if g in syms and not pid.startswith("AFFX"):
                s96 = pid in ann96.index and g in ann96.loc[pid, "symbols"]
                out.append(dict(gene=g, probe=pid, n_symbols_570=len(syms), on_gpl96_same_gene=bool(s96)))
    return pd.DataFrame(out)


def gene_matrix(expr, probes, genes):
    """samples x genes: mean over the gene's fixed probes (log2 scale)."""
    cols = {}
    for g in genes:
        p = [x for x in probes.loc[probes.gene == g, "probe"] if x in expr.index]
        if p: cols[g] = expr.loc[p].astype(float).mean(axis=0)
    return pd.DataFrame(cols)
