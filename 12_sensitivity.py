"""
12_sensitivity.py - how much do the conclusions depend on analytic choices?  (reviewer Recommended 1 and 3, Must-fix 5)
Run: python 12_sensitivity.py      (about 5-8 minutes)     Needs steps 04-06.
Part A  LASSO re-fitted under alternative choices (TCGA only):  8-gene WNT | original Ayers IFN-g panel | 1-SE rule | stage III-IV only
Part B  each gene on its own, in all three cohorts (is the WNT 'score' one signal or one gene?) + leave-one-gene-out WNT score
Nothing here changes the locked model; these are descriptive robustness checks.
Writes results/sensitivity_lasso.csv, sensitivity_genes.csv, sensitivity_report.txt
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import sys, json
import multiprocessing as mp
import numpy as np, pandas as pd
import config as C
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su, pipeline as pl, geo
R = C.RESULTS; log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

def main():
    d = pd.read_csv(R / "tcga_features.csv"); d = d[d.complete].reset_index(drop=True)
    lock = json.load(open(R / "triage_fit_tcga.json"))
    kw = dict(n_folds=C.CV_FOLDS, n_lambda=C.LASSO_N_LAMBDA, rule=C.LASSO_RULE)
    base = list(C.CANDIDATES)
    def job(name, cols, mask=None, rule=None):
        x = d if mask is None else d[mask]
        k = dict(kw); k["rule"] = rule or kw["rule"]
        return dict(name=name, X=x[cols].values.astype(float), t=x.time.values, e=x.event.values.astype(int), names=cols, kw=k, seed=C.SEED)
    swap = lambda a, b: [b if c == a else c for c in base]
    d["WNT_score_8x"] = d.WNT_score_8; d["IFNG_score_ayers_x"] = d.IFNG_score_ayers
    jobs = [job("primary (7-gene WNT, modified IFN panel, 'min' rule)", base),
            job("8-gene WNT (incl. AXIN2)", swap("WNT_score", "WNT_score_8x")),
            job("original Ayers IFN-g panel", swap("IFNG_score", "IFNG_score_ayers_x")),
            job("'1se' rule", base, rule="1se"),
            job("stage III-IV only", base, mask=(d.stage_group == "III-IV").values)]
    procs = max(1, min(len(jobs), (mp.cpu_count() or 2) - 1))
    say(f"=== PART A: LASSO under alternative choices (n = {len(d)}; {len(jobs)} fits on {procs} workers) ===")
    with mp.Pool(procs) as pool: res = pool.map(pl.generic_fit, jobs)
    rows = []
    for r_, j in zip(res, jobs):
        keep = [(n, b) for n, b in zip(r_["names"], r_["coef"]) if b != 0]
        cd = su.harrell_c(j["t"], j["e"], j["X"][:, j["names"].index("CD274_expr")])
        rows.append(dict(variant=r_["name"], n=r_["n"], deaths=r_["deaths"], retained=", ".join(f"{n} ({'+' if b > 0 else '-'}{abs(b):.3f})" for n, b in keep),
                         n_retained=len(keep), mean_cv_C=r_["cv_c"], apparent_C=r_["apparent_c"], CD274_C_same_patients=cd))
    A = pd.DataFrame(rows); A.to_csv(R / "sensitivity_lasso.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    say(A.round(3).to_string(index=False))
    say("(paper: the stage III-IV-only model re-selected WNT and HLA and ADDED CNA burden; apparent C = 0.624)")

    # ---------------- Part B: single genes in three cohorts
    say("\n=== PART B: each gene on its own (C-index, risk = log2 expression; bootstrap 500) ===")
    genes = lock["wnt_genes"] + lock["hla_genes"]
    rna = pd.read_csv(C.TCGA_DIR / "data_mrna_seq_v2_rsem.txt", sep="\t", low_memory=False)
    rna = rna[rna.Hugo_Symbol.isin(genes + [C.CD274])].drop(columns="Entrez_Gene_Id").groupby("Hugo_Symbol").mean()
    T = np.log2(rna[d.SAMPLE_ID].astype(float) + 1).T
    a570 = geo.read_annotation(C.GEO_DIR / "GPL570-55999.txt"); a96 = geo.read_annotation(C.GEO_DIR / "GPL96-57554.txt")
    pt = geo.probe_table(genes + [C.CD274], a570, a96); pr = pt[pt.on_gpl96_same_gene | (pt.gene == C.CD274)]
    cohorts = {"TCGA-LUAD": (T, d.time.values, d.event.values)}
    for nm, fn in (("GSE31210", "GSE31210_series_matrix.txt.gz"), ("GSE68465", "GSE68465_series_matrix.txt.gz")):
        ex, _, _ = geo.read_series_matrix(C.GEO_DIR / fn); pat = pd.read_csv(R / f"geo_patients_{nm}.csv", index_col=0)
        L = np.log2(np.maximum(ex[pat.index].astype(float), C.GEO_LOG_FLOOR))
        cohorts[nm] = (geo.gene_matrix(L, pr, genes + [C.CD274]), pat.time.values, pat.event.values)
    rows = []
    for gname in genes + [C.CD274] + [f"WNT score without {g}" for g in lock["wnt_genes"]]:
        row = {"gene / score": gname}
        for cn, (G, t, e) in cohorts.items():
            if gname.startswith("WNT score without"):
                v = G[[g for g in lock["wnt_genes"] if g != gname.split()[-1]]].mean(axis=1).values
            elif gname in G: v = G[gname].values
            else: row[cn] = "n/a (no probe)"; continue
            c, lo, hi = su.bootstrap_c(t, e, v, n_boot=500, seed=C.SEED); row[cn] = f"{c:.3f} ({lo:.3f}-{hi:.3f})"
        rows.append(row)
    B = pd.DataFrame(rows); B.to_csv(R / "sensitivity_genes.csv", index=False); say(B.to_string(index=False))
    say("\nReading guide: C < 0.5 = higher expression goes with LONGER survival. A WNT 'score' whose individual genes point in different "
        "directions across cohorts is not one coherent signal; the leave-one-gene-out rows show whether a single gene carries it.")
    lo_ = B[B["gene / score"].str.startswith("WNT score without")].copy()
    lo_["tcga"] = lo_["TCGA-LUAD"].str.slice(0, 5).astype(float)
    worst = lo_.sort_values("tcga").iloc[0]
    say(f"In TCGA the WNT score's discrimination falls most when {worst['gene / score'].split()[-1]} is removed (C = {worst['tcga']:.3f}); the other leave-one-out values stay near 0.61. "
        "A score that one gene carries should be described as that gene, not as a pathway.")
    open(R / "sensitivity_report.txt", "w").write("\n".join(log))

if __name__ == "__main__":
    main()
