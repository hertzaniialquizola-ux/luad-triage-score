"""
09_paper_vs_rebuild.py - the abstract-to-output map (reviewer Must-fix 3) and the number-by-number check.

Every number below that comes from the SUBMITTED paper was typed in from the PDF (column 'paper'); every 'rebuilt' value is
computed here from the saved result files, so it is traceable to a script.  Status:
   matches    rebuilt value agrees with the paper within the stated tolerance
   DIFFERS    both numbers exist and disagree - the paper text or the method needs attention
   info       no exact paper counterpart, shown for context
Run:  python 09_paper_vs_rebuild.py     Needs steps 01-06.     Writes results/paper_vs_rebuild.csv
"""
import json, sys
import numpy as np, pandas as pd
from scipy import stats
import config as C
sys.path.insert(0, str(C.ROOT / "src")); import survutils as su
R = C.RESULTS
rows = []
def add(section, item, paper, rebuilt, tol=None, note="", src=""):
    if tol is not None and isinstance(paper, (int, float)) and isinstance(rebuilt, (int, float, np.floating)):
        st = "matches" if abs(paper - rebuilt) <= tol else "DIFFERS"
    else:
        st = "info" if tol is None and paper is None else ("DIFFERS" if tol == "text" else "info")
    rows.append(dict(section=section, item=item, paper=paper, rebuilt=(float(f"{float(rebuilt):.4g}") if isinstance(rebuilt, (float, np.floating)) else rebuilt), status=st, note=note, source=src))
def ci(a, b, c): return f"{a:.3f} ({b:.3f}-{c:.3f})"

f = pd.read_csv(R / "tcga_features.csv"); d = f[f.complete].copy()
coh = pd.read_csv(R / "tcga_cohort.csv")[["SAMPLE_ID", "AGE", "SEX"]]; d = d.merge(coh, on="SAMPLE_ID", how="left")
d["AGE"] = pd.to_numeric(d.AGE, errors="coerce")
tri = pd.read_csv(R / "tcga_triage_risk.csv"); d = d.merge(tri[["SAMPLE_ID", "triage_risk", "triage_high"]], on="SAMPLE_ID")
sub = pd.read_csv(R / "tcga_triage_subgroups.csv").set_index("group"); uni = pd.read_csv(R / "tcga_univariable.csv").set_index("feature")
geo = pd.read_csv(R / "geo_validation_summary.csv"); lock = json.load(open(R / "triage_fit_tcga.json"))
t, e = d.time.values, d.event.values
z = lambda s: (s - s.mean()) / s.std(ddof=1)

S = "Cohort"
add(S, "final analytic cohort n", 487, len(d), 0, src="04_features.py")
add(S, "males", 226, int((d.SEX == "Male").sum()), 0); add(S, "females", 261, int((d.SEX == "Female").sum()), 0)
add(S, "median age (y)", 66, float(d.AGE.median()), 0.5)
add(S, "age IQR", "59-73", f"{d.AGE.quantile(.25):.0f}-{d.AGE.quantile(.75):.0f}", None)
add(S, "EGFR-mutant tumours", 62, int(d.EGFR_mut.sum()), 0, "one patient fewer; check which EGFR variant classes the original counted (Splice_Region / Silent are not non-synonymous)")
add(S, "deaths", 175, int(e.sum()), 0)
med, lo, hi = su.km_median(t, e)
add(S, "'median survival time' (months)", 21.5, float(np.median(t)), 0.5, "21.5 equals the MEDIAN OF OBSERVED TIMES of all patients, which is not a survival median", "01_tcga_cohort.py")
add(S, "Kaplan-Meier median overall survival (months)", 21.5, float(med), 1, f"correct KM median is {med:.1f} (95% CI {lo:.1f}-{hi:.1f}); median follow-up (reverse KM) {su.median_followup(t, e)[0]:.1f}")
add(S, "median TMB (mut/Mb)", 5.53, float(d.TMB.median()), 0.1, f"definition-dependent; cBioPortal's own TMB_NONSYNONYMOUS median is {pd.to_numeric(pd.read_csv(R/'tcga_cohort.csv').set_index('SAMPLE_ID').loc[d.SAMPLE_ID,'TMB_NONSYNONYMOUS']).median():.2f}")
add(S, "stage I-II", 383, int((d.stage_group == "I-II").sum()), 0); add(S, "stage III-IV", 102, int((d.stage_group == "III-IV").sum()), 0)

S = "Mutational signatures (Fig 1)"
sc = d.sbs_class.value_counts()
add(S, "SBS4-dominant", 374, int(sc.get("SBS4-dominant", 0)), 2)
add(S, "SBS1/5-dominant", 44, int(sc.get("SBS1/5-dominant", 0)), 2, "paper's 44 equals the rebuilt 'Other' count and paper's 69 equals the rebuilt SBS1/5 count -> the two minority labels look swapped in the paper")
add(S, "'Other'", 69, int(sc.get("Other", 0)), 2)
r, p = stats.pearsonr(d.SBS4, d.CD274_expr)
add(S, "SBS4 vs CD274, all patients: Pearson r", 0.099, float(r), 0.005); add(S, "   p", 0.026, float(p), 0.01, "Spearman p is 0.12 - state which test")
ev = d[d.smoking_group == "ever"]; ne = d[d.smoking_group == "never"]
r1, p1 = stats.pearsonr(ev.SBS4, ev.CD274_expr); r2, p2 = stats.pearsonr(ne.SBS4, ne.CD274_expr)
add(S, "SBS4 vs CD274, ever-smokers: r", 0.099, float(r1), 0.01, f"n = {len(ev)}"); add(S, "   p", 0.036, float(p1), 0.02)
add(S, "SBS4 vs CD274, 'never-smokers': r", -0.126, float(r2), 0.05, f"paper n = 37 (not defined by smoking history); rebuilt = clinical lifelong non-smokers n = {len(ne)}")
add(S, "   p", 0.458, float(p2), 0.1)
add(S, "never-smokers: share SBS4-dominant", 0.0, float((ne.sbs_class == "SBS4-dominant").mean()), 0.02, "paper: 'none'; clinical never-smokers are 36% SBS4-dominant -> SBS4 is NOT a smoking proxy")
add(S, "never-smokers: share SBS1/5-dominant", 0.324, float((ne.sbs_class == "SBS1/5-dominant").mean()), 0.02)
zi = (z(d.IFNG_score)); z7, z8 = z(d.WNT_score_7), z(d.WNT_score_8)
fz, pf = su.fisher_z_compare(r2, len(ne), r1, len(ev))
add(S, "Fisher z test never vs ever (reviewer Minor 1)", None, f"z = {fz:.2f}, p = {pf:.2f}", note="no evidence the correlation differs by smoking history")

S = "CD274 methylation (Fig 2)"
m = d.CD274_meth; hm = m > C.METH_BETA_THRESHOLD
add(S, "median beta", 0.118, float(m.median()), 0.005, "paper's .118 is the MEAN (mean = %.3f)" % m.mean(), "01_tcga_cohort.py")
add(S, "'IQR'", ".027-.412", f"{m.quantile(.25):.3f}-{m.quantile(.75):.3f}", None, f"paper's range is min-max ({m.min():.3f}-{m.max():.3f}), not an IQR")
add(S, "hypermethylated (beta > 0.30)", 13, int(hm.sum()), 0); add(S, "   percent", 2.7, 100 * hm.mean(), 0.1)
add(S, "mean IFN-g z of the hypermethylated", -0.98, float(zi[hm].mean()), 0.15, f"{int((d.IFNG_score[hm] <= d.IFNG_score.median()).sum())} of {int(hm.sum())} at or below the median IFN-g score")
add(S, "CD274 log2 expr, hypermethylated", 4.13, float(d.CD274_expr[hm].mean()), 0.02); add(S, "CD274 log2 expr, others", 6.08, float(d.CD274_expr[~hm].mean()), 0.02)

S = "Phenotype quadrants (Fig 3), 8-gene WNT as in the paper's Methods"
add(S, "IFN-g vs CD8A r", 0.90, float(stats.pearsonr(d.IFNG_score, d.CD8A)[0]), 0.01)
add(S, "IFN-g score vs WNT r (8-gene)", 0.19, float(stats.pearsonr(d.IFNG_score, d.WNT_score_8)[0]), 0.01, "7-gene WNT (used for validation because GPL96 has no AXIN2): r = %.2f" % stats.pearsonr(d.IFNG_score, d.WNT_score_7)[0])
eg = d[d.EGFR_mut == 1]; zi8, zw8 = zi.loc[eg.index], z8.loc[eg.index]
n_eg = len(eg)
q = {"Excluded (IFN<0, WNT>0)": ((zi8 <= 0) & (zw8 > 0)).sum(), "Mixed (IFN>0, WNT>0)": ((zi8 > 0) & (zw8 > 0)).sum(), "Inflamed (IFN>0, WNT<0)": ((zi8 > 0) & (zw8 <= 0)).sum()}
for (k, v), pv in zip(q.items(), (38.7, 30.6, 12.9)):
    add(S, f"EGFR-mutant tumours classed {k} (%)", pv, 100 * v / n_eg, 1.0, f"n = {n_eg} (paper 62)")
add(S, "EGFR-mutant tumours with WNT z > 0 (%)", 69.3, 100 * (zw8 > 0).mean(), 1.0)
add(S, "WNT z > 0, EGFR-mutant vs wild-type (%)", None, f"{100*(zw8>0).mean():.1f} vs {100*(z8.loc[d.EGFR_mut==0]>0).mean():.1f}", note="Fisher exact p = %.3f (7-gene WNT)" % stats.fisher_exact(pd.crosstab(d.EGFR_mut, z7 > 0).values)[1])

S = "Triage Score (LASSO)"
add(S, "variables kept by LASSO", "WNT (+), HLA (-)", ", ".join(f"{n} ({'+' if b > 0 else '-'})" for n, b in zip(lock["features"], lock["coef_standardised"]) if b != 0), None)
a = sub.loc["all"]; cd = uni.loc["CD274_expr"]
add(S, "Triage C-index (apparent)", 0.616, float(a.C_triage), 0.02, f"95% CI {a.lo:.3f}-{a.hi:.3f} (paper .567-.661); optimism-corrected = {lock['optimism_corrected_c']:.3f}")
add(S, "CD274 C-index", 0.496, float(cd.C), 0.02, f"95% CI {cd.C_lo:.3f}-{cd.C_hi:.3f} (paper .445-.545)")
sr = sub.loc["stage III-IV"]
add(S, "stage III-IV: Triage C", 0.626, float(sr.C_triage), 0.03, f"CI {sr.lo:.3f}-{sr.hi:.3f}"); add(S, "stage III-IV: CD274 C", 0.517, float(sr.C_CD274), 0.04)
add(S, "coefficients used in validation (WNT, HLA)", "+0.065, -0.02", f"{lock['coef_standardised'][lock['features'].index('WNT_score')]:.3f}, {lock['coef_standardised'][lock['features'].index('HLA_mean')]:.3f} (per SD)",
    None, "paper does not say which units; only the RATIO matters for C (paper 3.3, rebuilt 2.4)")
hi_ = d.triage_high.values
for g, lab, pv in ((1, "high", 20.6), (0, "low", 22.5)):
    mm = hi_ == g; km = su.km_median(t[mm], e[mm])[0]
    add(S, f"'median OS' {lab} Triage group (months)", pv, float(km), 1, "paper values are not Kaplan-Meier medians")
hr = su.cox_fit(hi_.astype(float), t, e, names=["h"]).iloc[0]; lr = su.logrank(t, e, hi_)
add(S, "HR high vs low Triage", 1.58, float(hr.HR), 0.1, f"rebuilt {hr.HR:.2f} ({hr.HR_lo:.2f}-{hr.HR_hi:.2f}) vs paper 1.58 (1.17-2.14)")
add(S, "log-rank p, Triage groups", 0.00258, float(lr[1]), 0.001, "rebuilt p = %.1e" % lr[1])
cdhi = (d.CD274_expr > d.CD274_expr.median()).astype(int).values
add(S, "log-rank p, CD274 median split", 0.577, float(su.logrank(t, e, cdhi)[1]), 0.05)

S = "Never-smokers (Fig 5)"
add(S, "never-smoker n", 37, len(ne), 0, "paper's group is not the clinical never-smokers; see 10_never_smoker_definition.py")
add(S, "never-smokers: CD274 C", 0.314, float(sub.loc['never-smokers', 'C_CD274']), 0.05, "'anti-predictive' CD274 does not appear in the 66 clinical never-smokers")
add(S, "never-smokers: Triage C", 0.677, float(sub.loc['never-smokers', 'C_triage']), 0.05, f"CI {sub.loc['never-smokers','lo']:.3f}-{sub.loc['never-smokers','hi']:.3f}")
add(S, "abstract: 'p = 0.314' and 'p = 0.677'", "p-values", "these are the C-index values above", None, "they are not p-values; a C-index of 0.677 with CI 0.455-0.868 is not 'significantly positive'")

S = "External validation"
def gs(c, a_): return geo[(geo.cohort == c) & (geo.analysis == a_)].iloc[0]
g31 = pd.read_csv(R / "geo_patients_GSE31210.csv", index_col=0); g68 = pd.read_csv(R / "geo_patients_GSE68465.csv", index_col=0)
x = gs("GSE31210", "Triage (locked, within-cohort z)"); cdg = gs("GSE31210", "CD274 expression alone"); nv = gs("GSE31210", "subgroup: never-smokers")
add(S, "GSE31210 n / deaths", "204 / 30", f"{int(x.n)} / {int(x.deaths)}", None)
add(S, "GSE31210 Triage C (all)", 0.497, float(x.C), 0.03, f"rebuilt {ci(x.C, x.lo, x.hi)}; paper CI .390-.599; paper's probe recipe gives ~0.48-0.52 (see 13_geo_original_recipe.py)")
add(S, "GSE31210 CD274 C (all)", 0.412, float(cdg.C), 0.03, "paper's value = 1 - rebuilt (%.3f): the direction was reversed. Higher CD274 goes with WORSE survival here" % (1 - cdg.C))
nn = g31[g31.smoking == "never"]; cdn = su.harrell_c(nn.time, nn.event, nn.CD274)
add(S, "GSE31210 never-smokers n / deaths", "105 / 12", f"{int(nv.n)} / {int(nv.deaths)}", None)
add(S, "GSE31210 never-smokers Triage C", 0.694, float(nv.C), 0.03, f"rebuilt {ci(nv.C, nv.lo, nv.hi)}; with the 22 flagged patients kept: {gs('GSE31210_all226','subgroup: never-smokers').C:.3f}")
add(S, "GSE31210 never-smokers CD274 C", 0.363, float(cdn), 0.03, "direction reversed in the paper (1 - rebuilt = %.3f)" % (1 - cdn))
fu = su.median_followup(g31.time.values, g31.event.values)
add(S, "GSE31210 median follow-up (months)", 59.6, float(fu[0]), 1.0, "reverse Kaplan-Meier")
y = gs("GSE68465", "Triage (locked, within-cohort z)")
add(S, "GSE68465 n / deaths", "442 / 236", f"{int(y.n)} / {int(y.deaths)}", None)
add(S, "GSE68465 Triage C (all)", "not reported in text", ci(y.C, y.lo, y.hi), None, "CI includes values near 0.5; this belongs in the paper")
add(S, "GSE68465 never / ever smokers", "49 / 300", f"{(g68.smoking=='never').sum()} / {(g68.smoking=='ever').sum()}", None)
add(S, "'replication in two independent external datasets'", "claimed", "full cohorts: C = %.2f and %.2f, CIs include 0.5" % (x.C, y.C), None, "the one subgroup that looks good (GSE31210 never-smokers, 12 deaths) is recipe-sensitive: 0.64-0.71")

out = pd.DataFrame(rows); out.to_csv(R / "paper_vs_rebuild.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
for sec, g in out.groupby("section", sort=False):
    print(f"\n=== {sec} ==="); print(g[["item", "paper", "rebuilt", "status"]].to_string(index=False))
print("\nstatus counts:", out.status.value_counts().to_dict(), "\nfull table with notes: results/paper_vs_rebuild.csv")
