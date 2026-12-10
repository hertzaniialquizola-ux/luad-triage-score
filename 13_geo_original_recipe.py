"""
13_geo_original_recipe.py - what happens in GEO if the validation is run the way the submitted Methods DESCRIBE it?
Paper's recipe: log2; for each gene ONE probe = the probe with the highest mean intensity across the cohort's samples (so the probe can
differ between cohorts); WNT and HLA scores z-scored within each cohort; coefficients WNT +0.065, HLA -0.02.
The locked rebuild instead averages a FIXED set of probes shared by both arrays (06_validate_geo.py).
Run: python 13_geo_original_recipe.py     Needs steps 06.     Writes results/geo_original_recipe.csv
"""
import sys
import numpy as np, pandas as pd
import config as C
sys.path.insert(0, str(C.ROOT / "src")); import survutils as su, geo
R = C.RESULTS
a570 = geo.read_annotation(C.GEO_DIR / "GPL570-55999.txt"); a96 = geo.read_annotation(C.GEO_DIR / "GPL96-57554.txt")
paper = {("GSE31210", "all"): (0.497, 0.412), ("GSE31210", "never-smokers"): (0.694, 0.363)}
rows = []
for name, fn, ann in (("GSE31210", "GSE31210_series_matrix.txt.gz", a570), ("GSE68465", "GSE68465_series_matrix.txt.gz", a96)):
    ex, _, _ = geo.read_series_matrix(C.GEO_DIR / fn); pat = pd.read_csv(R / f"geo_patients_{name}.csv", index_col=0)
    L = np.log2(np.maximum(ex[pat.index].astype(float), C.GEO_LOG_FLOOR))
    genes = C.WNT_GENES + C.HLA_GENES + [C.CD274]; G = {}; used = {}
    for g in genes:
        pr = [p for p, s in ann["symbols"].items() if g in s and not p.startswith("AFFX") and p in L.index]
        if pr: best = L.loc[pr].mean(axis=1).idxmax(); G[g] = L.loc[best]; used[g] = best
    G = pd.DataFrame(G); z = lambda s: (s - s.mean()) / s.std(ddof=0)
    print(f"\n{name}: max-mean-intensity probes chosen: {used}")
    t, e = pat.time.values, pat.event.values
    for wlab, wl in (("WNT: all genes with a probe", [g for g in C.WNT_GENES if g in G]), ("WNT: 7-gene", C.WNT_GENES_7)):
        W = G[wl].mean(axis=1); H = G[C.HLA_GENES].mean(axis=1)
        for coef_lab, risk in (("paper coefficients +0.065 / -0.02", 0.065 * z(W) - 0.02 * z(H)), ("locked coefficients +0.146 / -0.061", 0.1461 * z(W) - 0.0606 * z(H))):
            for grp, m in (("all", np.ones(len(pat), bool)), ("never-smokers", (pat.smoking == "never").values)):
                c, lo, hi = su.bootstrap_c(t[m], e[m], risk.values[m], 500, C.SEED)
                rows.append(dict(cohort=name, recipe="max-mean probe", wnt=wlab, coefficients=coef_lab, group=grp, n=int(m.sum()), deaths=int(e[m].sum()), C=c, lo=lo, hi=hi,
                                 paper_C=paper.get((name, grp), (np.nan,))[0] if wlab.startswith("WNT: all") and coef_lab.startswith("paper") else np.nan))
    if "CD274" in G:
        for grp, m in (("all", np.ones(len(pat), bool)), ("never-smokers", (pat.smoking == "never").values)):
            c, lo, hi = su.bootstrap_c(t[m], e[m], G.CD274.values[m], 500, C.SEED)
            rows.append(dict(cohort=name, recipe="max-mean probe", wnt="CD274 alone", coefficients="risk = expression", group=grp, n=int(m.sum()), deaths=int(e[m].sum()), C=c, lo=lo, hi=hi,
                             paper_C=paper.get((name, grp), (np.nan, np.nan))[1]))
out = pd.DataFrame(rows); out.to_csv(R / "geo_original_recipe.csv", index=False)
pd.set_option("display.width", 250)
print("\n", out.round(3).to_string(index=False))
lock = pd.read_csv(R / "geo_validation_summary.csv")
print("\nLocked rebuild (fixed shared probes, within-cohort z): GSE31210 all %.3f, never %.3f | GSE68465 all %.3f" % tuple(
    lock[(lock.cohort == c) & (lock.analysis == a)].C.iloc[0] for c, a in (("GSE31210", "Triage (locked, within-cohort z)"), ("GSE31210", "subgroup: never-smokers"), ("GSE68465", "Triage (locked, within-cohort z)"))))
print("Reading guide: if the GSE31210 never-smoker C moves between ~0.64 and ~0.71 just by changing the probe rule, it is a fragile 12-death result and should be described as such.")
