"""
04_features.py - build the ten LASSO candidate features for the TCGA analytic cohort and check them against the paper.

Run:  python 04_features.py
Needs: steps 01-03 done.
Writes: results/tcga_features.csv  (one row per patient, 10 raw features + survival + smoking group)
        results/tcga_feature_stats.csv (mean / SD / n of each feature, used later to LOCK the score)
        results/tcga_step04_report.txt
Feature definitions (fixed here, in writing, before any model is fit):
  TMB         non-synonymous mutations / 38 Mb (computed from the MAF; the portal's own TMB_NONSYNONYMOUS is compared)
  SBS4        NNLS weight of COSMIC SBS4 (paper-style non-synonymous SNVs), from step 03
  CD274_meth  mean beta of cg02823866 and cg19724470
  IFNG_score  mean of log2(RSEM+1) over the modified 10-gene panel (config.IFN_GENES_MODIFIED)
  WNT_score   mean of log2(RSEM+1) over config.WNT_GENES_7 (8-gene version saved as a sensitivity column)
  CD8A, CD274_expr  log2(RSEM+1)
  HLA_mean    mean of log2(RSEM+1) over HLA-A,B,C,DRA,DRB1
  CNA_burden  fraction of genes with a non-zero GISTIC call (-2,-1,1,2)
  EGFR_mut    1 if any non-synonymous EGFR mutation
"""
import numpy as np
import pandas as pd
from scipy import stats
import config as C
import sys
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su

T = C.TCGA_DIR
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

coh = pd.read_csv(C.RESULTS / "tcga_cohort.csv")[["PATIENT_ID", "SAMPLE_ID", "time", "event", "stage_group", "TMB_NONSYNONYMOUS"]]
coh = coh.merge(pd.read_csv(C.RESULTS / "tcga_smoking.csv")[["SAMPLE_ID", "smoking_group", "pack_years"]], on="SAMPLE_ID", how="left")
ids = list(coh.SAMPLE_ID)
say(f"cohort rows from step 01: {len(ids)}")

# ---------------- expression
genes_needed = set(C.HLA_GENES) | set(C.WNT_GENES) | set(C.IFN_GENES_MODIFIED) | set(C.IFN_GENES_AYERS) | {"CD8A", C.CD274}
rna = pd.read_csv(T / "data_mrna_seq_v2_rsem.txt", sep="\t", low_memory=False)
rna = rna[rna.Hugo_Symbol.isin(genes_needed)]
dup = rna.Hugo_Symbol.value_counts(); dup = dup[dup > 1]
say("genes found:", rna.Hugo_Symbol.nunique(), "of", len(genes_needed), "| duplicated symbols:", dict(dup) or "none",
    "| missing:", sorted(genes_needed - set(rna.Hugo_Symbol)) or "none")
rna = rna.drop(columns="Entrez_Gene_Id").groupby("Hugo_Symbol").mean()
L = np.log2(rna[[i for i in ids if i in rna.columns]].astype(float) + 1).T     # samples x genes
L = L.reindex(ids)
say(f"samples with RNA-seq: {L.notna().all(axis=1).sum()}")

F = pd.DataFrame(index=ids)
F["IFNG_score"] = L[C.IFN_GENES_MODIFIED].mean(axis=1)
F["IFNG_score_ayers"] = L[C.IFN_GENES_AYERS].mean(axis=1)
F["WNT_score_7"] = L[C.WNT_GENES_7].mean(axis=1)
F["WNT_score_8"] = L[C.WNT_GENES].mean(axis=1)
F["WNT_score"] = F["WNT_score_7"] if C.WNT_PRIMARY == "7gene" else F["WNT_score_8"]
F["CD8A"] = L["CD8A"]
F["HLA_mean"] = L[C.HLA_GENES].mean(axis=1)
F["CD274_expr"] = L[C.CD274]

# ---------------- methylation (from step 01)
meth = pd.read_csv(C.RESULTS / "cd274_methylation_step01.csv").set_index("SAMPLE_ID")
F["CD274_meth"] = meth["CD274_meth_mean"].reindex(ids)

# ---------------- mutations: TMB, EGFR
maf = pd.read_csv(T / "data_mutations.txt", sep="\t", comment="#", low_memory=False,
                  usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"])
ns = maf[maf.Variant_Classification.isin(C.NONSYN_CLASSES) & maf.Tumor_Sample_Barcode.isin(ids)]
cnt = ns.groupby("Tumor_Sample_Barcode").size().reindex(ids).fillna(0)
F["TMB"] = cnt / C.TMB_EXOME_MB
egfr = set(ns[ns.Hugo_Symbol == "EGFR"].Tumor_Sample_Barcode)
F["EGFR_mut"] = [int(i in egfr) for i in ids]
has_mut = set(maf.Tumor_Sample_Barcode)
F.loc[[i not in has_mut for i in ids], ["TMB", "EGFR_mut"]] = np.nan      # no mutation record at all -> missing, not zero

# ---------------- SBS4 (step 03)
w = pd.read_csv(C.RESULTS / "sbs_weights_paper.csv").set_index("SAMPLE_ID")
F["SBS4"] = w["w_SBS4"].reindex(ids)
F["sbs_class"] = w["sbs_class"].reindex(ids)
F["n_snv"] = w["n_snv"].reindex(ids)

# ---------------- copy-number burden
cna = pd.read_csv(T / "data_cna.txt", sep="\t", low_memory=False)
cols = [i for i in ids if i in cna.columns]
arr = cna[cols].apply(pd.to_numeric, errors="coerce")
nz = (arr.fillna(0) != 0).sum(axis=0) / arr.notna().sum(axis=0)
F["CNA_burden"] = nz.reindex(ids)

# ---------------- assemble
F.index.name = "SAMPLE_ID"
out = coh.set_index("SAMPLE_ID").join(F)
out["complete"] = out[C.CANDIDATES].notna().all(axis=1)
say("\n=== MISSING DATA per candidate feature (of %d) ===" % len(out))
say(out[C.CANDIDATES].isna().sum().to_string())
miss = out[~out.complete]
say(f"\nrows with any missing candidate: {len(miss)}  -> final model cohort n = {int(out.complete.sum())} (paper: 487), "
    f"deaths = {int(out[out.complete].event.sum())}")
if len(miss):
    say(miss[["PATIENT_ID", "n_snv"] + [c for c in C.CANDIDATES if miss[c].isna().any()]].to_string())
out.reset_index().to_csv(C.RESULTS / "tcga_features.csv", index=False)
d = out[out.complete]
stats_df = pd.DataFrame({"mean": d[C.CANDIDATES].mean(), "sd": d[C.CANDIDATES].std(ddof=1), "median": d[C.CANDIDATES].median(),
                         "n": d[C.CANDIDATES].count()})
stats_df.to_csv(C.RESULTS / "tcga_feature_stats.csv")
say("\n=== FEATURE SUMMARY (complete cases) ===")
say(stats_df.round(3).to_string())

# ---------------- checks against the submitted paper
say("\n=== CHECKS against the submitted paper ===")
tmb_portal = pd.to_numeric(d.TMB_NONSYNONYMOUS, errors="coerce")
say(f"TMB: median {d.TMB.median():.2f} (paper median 5.53) | portal TMB_NONSYNONYMOUS median {tmb_portal.median():.2f} | "
    f"Spearman(own, portal) = {stats.spearmanr(d.TMB, tmb_portal, nan_policy='omit')[0]:.3f}")
say(f"EGFR-mutant tumours: {int(d.EGFR_mut.sum())} (paper: 62)")
r = lambda a, b: stats.pearsonr(d[a], d[b])
say(f"IFNG_score vs CD8A: r = {r('IFNG_score','CD8A')[0]:.2f} (paper .90) | Ayers panel vs CD8A: r = {stats.pearsonr(d.IFNG_score_ayers, d.CD8A)[0]:.2f} (paper .89)")
say(f"IFNG_score vs WNT_score ({C.WNT_PRIMARY}): r = {r('IFNG_score','WNT_score')[0]:.2f} (paper .19) | 8-gene WNT: r = {stats.pearsonr(d.IFNG_score, d.WNT_score_8)[0]:.2f}")
rr, pp = r("SBS4", "CD274_expr")
say(f"SBS4 vs CD274 expression, all patients: r = {rr:.3f}, p = {pp:.3f}, n = {len(d)} (paper r .099, p .026)")
rho, prho = stats.spearmanr(d.SBS4, d.CD274_expr)
say(f"   Spearman: rho = {rho:.3f}, p = {prho:.3f}")

# hypermethylated vs not
hm = d.CD274_meth > C.METH_BETA_THRESHOLD
say(f"CD274 mean log2 expression, hypermethylated (n={int(hm.sum())}) vs the rest: {d.CD274_expr[hm].mean():.2f} vs {d.CD274_expr[~hm].mean():.2f} "
    f"(paper 4.13 vs 6.08) | Mann-Whitney p = {stats.mannwhitneyu(d.CD274_expr[hm], d.CD274_expr[~hm]).pvalue:.2g}")
say(f"Spearman CD274 methylation vs CD274 expression: rho = {stats.spearmanr(d.CD274_meth, d.CD274_expr)[0]:.2f}")

# EGFR quadrants on within-cohort z-scores
z = lambda s: (s - s.mean()) / s.std(ddof=1)
d = d.assign(zi=z(d.IFNG_score), zw=z(d.WNT_score))
e = d[d.EGFR_mut == 1]
q = pd.Series({"IFN-high / WNT-high": ((e.zi > 0) & (e.zw > 0)).sum(), "IFN-high / WNT-low": ((e.zi > 0) & (e.zw <= 0)).sum(),
               "IFN-low / WNT-high": ((e.zi <= 0) & (e.zw > 0)).sum(), "IFN-low / WNT-low": ((e.zi <= 0) & (e.zw <= 0)).sum()})
say(f"\nEGFR-mutant quadrants (z>0 = above cohort mean), n = {len(e)}  (paper: 38.7% / 30.6% / 12.9% for three of the quadrants)")
say(pd.DataFrame({"n": q, "pct": (100 * q / q.sum()).round(1)}).to_string())
ev = d.assign(wnt_high=(d.zw > 0))
wm = ev[ev.EGFR_mut == 1].wnt_high.mean(); ww = ev[ev.EGFR_mut == 0].wnt_high.mean()
tab = pd.crosstab(ev.EGFR_mut, ev.wnt_high)
say(f"WNT-high among EGFR-mutant {wm:.1%} vs wild-type {ww:.1%} | Fisher exact p = {stats.fisher_exact(tab.values)[1]:.3g}")
say(f"WNT_score EGFR-mutant vs wild-type: Mann-Whitney p = {stats.mannwhitneyu(e.WNT_score, d[d.EGFR_mut == 0].WNT_score).pvalue:.3g}")

# SBS4-CD274 by REAL smoking group + test of difference (reviewer Minor 1)
say("\n=== SBS4 vs CD274 expression by clinical smoking group (reviewer Minor 1) ===")
res = {}
for g in ("never", "ever"):
    s = d[d.smoking_group == g]
    pr = stats.pearsonr(s.SBS4, s.CD274_expr); sp = stats.spearmanr(s.SBS4, s.CD274_expr)
    lo, hi = su.bootstrap_corr(s.SBS4.values, s.CD274_expr.values, n_boot=C.N_BOOT_CI, seed=C.SEED)[1:]
    res[g] = (pr[0], len(s))
    say(f"{g:>5}: n = {len(s)}  Pearson r = {pr[0]:.3f} (bootstrap 95% CI {lo:.3f} to {hi:.3f}), p = {pr[1]:.3g} | Spearman rho = {sp[0]:.3f}, p = {sp[1]:.3g}")
zz, pz = su.fisher_z_compare(res["never"][0], res["never"][1], res["ever"][0], res["ever"][1])
say(f"Fisher z test, never vs ever: z = {zz:.2f}, p = {pz:.3f}   (a non-significant p means the data do NOT show the correlation differs by smoking)")
inter = d[d.smoking_group.isin(["never", "ever"])].copy()
inter["never"] = (inter.smoking_group == "never").astype(float)
import numpy.linalg as la
X = np.column_stack([np.ones(len(inter)), z(inter.SBS4), inter.never, z(inter.SBS4) * inter.never])
yv = z(inter.CD274_expr).values
beta, *_ = la.lstsq(X, yv, rcond=None); resid = yv - X @ beta
s2 = resid @ resid / (len(yv) - 4); se = np.sqrt(s2 * np.diag(la.inv(X.T @ X)))
tval = beta[3] / se[3]
say(f"Interaction model CD274 ~ SBS4 * never: interaction beta = {beta[3]:.3f} (SE {se[3]:.3f}), p = {2*stats.t.sf(abs(tval), len(yv)-4):.3g}")

# smoking group x SBS class (does SBS4 track smoking?)
say("\nSBS class by clinical smoking group (counts):")
say(pd.crosstab(d.smoking_group, d.sbs_class).to_string())

# stage III-IV and never-smoker subgroup sizes needed later
say(f"\nsubgroup sizes: never-smokers n = {int((d.smoking_group=='never').sum())} (deaths {int(d[d.smoking_group=='never'].event.sum())}), "
    f"stage III-IV n = {int((d.stage_group=='III-IV').sum())} (deaths {int(d[d.stage_group=='III-IV'].event.sum())}), "
    f"EGFR-mutant n = {int(d.EGFR_mut.sum())} (deaths {int(d[d.EGFR_mut==1].event.sum())})")
open(C.RESULTS / "tcga_step04_report.txt", "w").write("\n".join(log))
print("\nSaved: results/tcga_features.csv, tcga_feature_stats.csv, tcga_step04_report.txt")
