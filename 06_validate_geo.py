"""
06_validate_geo.py - apply the LOCKED Triage Score (results/triage_fit_tcga.json) to GSE31210 and GSE68465.

Run:  python 06_validate_geo.py
Nothing is re-fitted here.  Coefficients come from the JSON; only the two retained scores (WNT, HLA) are needed.
Writes: results/geo_probe_table.csv, geo_flow_table.csv, geo_patients_<cohort>.csv, geo_validation_summary.csv,
        geo_step06_report.txt
Answers reviewer Must-fix 2 (direction, locking, validation) and Recommended 2 (patient flow).
"""
import sys, json, re
import numpy as np
import pandas as pd
from scipy import stats
import config as C
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su
import geo

G = C.GEO_DIR
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

lock = json.load(open(C.RESULTS / "triage_fit_tcga.json"))
assert lock["retained"] == ["WNT_score", "HLA_mean"], "the locked model changed - stop and find out why"
assert lock["wnt_genes"] == C.WNT_GENES_7 and lock["hla_genes"] == C.HLA_GENES
ix = {n: i for i, n in enumerate(lock["features"])}
bW, bH = lock["coef_standardised"][ix["WNT_score"]], lock["coef_standardised"][ix["HLA_mean"]]
muW, sdW = lock["feature_mean"][ix["WNT_score"]], lock["feature_sd_ddof0"][ix["WNT_score"]]
muH, sdH = lock["feature_mean"][ix["HLA_mean"]], lock["feature_sd_ddof0"][ix["HLA_mean"]]
say(f"LOCKED model (fitted {lock['locked_on']} on TCGA-LUAD, n = {lock['n']}): risk = {bW:.4f} x z(WNT score) {bH:+.4f} x z(HLA mean)")
say(f"   WNT genes: {lock['wnt_genes']} | HLA genes: {lock['hla_genes']} | higher risk = higher hazard")

# ---------------- probes
a570 = geo.read_annotation(G / "GPL570-55999.txt"); a96 = geo.read_annotation(G / "GPL96-57554.txt")
genes = lock["wnt_genes"] + lock["hla_genes"]
pt = geo.probe_table(genes + [C.CD274], a570, a96); pt.to_csv(C.RESULTS / "geo_probe_table.csv", index=False)
shared = pt[pt.on_gpl96_same_gene | (pt.gene == C.CD274)]
say("\n=== FIXED PROBE SETS (probes present in BOTH GPL570 and GPL96, annotated to the gene; AFFX excluded) ===")
cov = pt.groupby("gene").agg(probes_gpl570=("probe", "size"), probes_shared=("on_gpl96_same_gene", "sum"))
say(cov.reindex(genes + [C.CD274]).to_string())
say("probes annotated to more than one gene symbol (cross-hybridisation risk; kept, listed in geo_probe_table.csv):",
    sorted(set(pt[pt.n_symbols_570 > 1].probe) & set(shared.probe)))
assert all(cov.loc[g, "probes_shared"] > 0 for g in genes), "a locked gene has no shared probe"
probes_use = shared[shared.gene != C.CD274]
probes_cd274 = pt[pt.gene == C.CD274]            # GSE31210 only

def lg(x): return np.log2(np.maximum(x.astype(float), C.GEO_LOG_FLOOR))
def ztrans(s): return (s - s.mean()) / s.std(ddof=0)

# ---------------- cohorts
def load_31210():
    ex, ph, _ = geo.read_series_matrix(G / "GSE31210_series_matrix.txt.gz")
    ph["gsm"] = ph.index
    flow = [("samples in series matrix", len(ph))]
    ph = ph[ph.tissue == "primary lung tumor"]; flow.append(("primary lung tumours (normal lung removed)", len(ph)))
    ph["event"] = (ph["death"] == "dead").astype(int)
    ph["time"] = pd.to_numeric(ph["months before relapse/censor#2"], errors="coerce")
    chk = pd.to_numeric(ph["days before death/censor"], errors="coerce") / 30.0   # the series matrix converts days to months with 30-day months
    assert np.nanmax(np.abs(chk - ph.time)) < 0.01, "month/day fields disagree"
    ph = ph[ph.time > 0]; flow.append(("valid overall-survival time", len(ph)))
    ph["flagged"] = ph["exclude for prognosis analysis due to incomplete resection or adjuvant therapy"] == "exclude"
    n_flag = int(ph.flagged.sum())
    G_ = geo.gene_matrix(lg(ex[ph.index]), probes_use, genes)
    cd = geo.gene_matrix(lg(ex[ph.index]), probes_cd274, [C.CD274])[C.CD274]
    d = pd.DataFrame(dict(time=ph.time, event=ph.event, age=pd.to_numeric(ph["age (years)"], errors="coerce"),
                          male=(ph.gender == "male").astype(float), smoking=ph["smoking status"].map({"Never-smoker": "never", "Ever-smoker": "ever"}),
                          stage2=(ph["pstage iorii"] == "II").astype(float), egfr=(ph["gene alteration status"] == "EGFR mutation +").astype(int),
                          flagged=ph.flagged, CD274=cd), index=ph.index)
    d["WNT"] = G_[lock["wnt_genes"]].mean(axis=1); d["HLA"] = G_[lock["hla_genes"]].mean(axis=1)
    return d, flow, n_flag

def load_68465():
    ex, ph, _ = geo.read_series_matrix(G / "GSE68465_series_matrix.txt.gz")
    flow = [("samples in series matrix", len(ph))]
    ph = ph[ph.disease_state == "Lung Adenocarcinoma"]; flow.append(("lung adenocarcinomas (normal lung removed)", len(ph)))
    ph = ph[ph.vital_status.isin(["Alive", "Dead"])]; flow.append(("known vital status", len(ph)))
    ph["time"] = pd.to_numeric(ph["months_to_last_contact_or_death"], errors="coerce"); ph["event"] = (ph.vital_status == "Dead").astype(int)
    ph = ph[ph.time > 0]; flow.append(("valid overall-survival time", len(ph)))
    G_ = geo.gene_matrix(lg(ex[ph.index]), probes_use, genes)
    pN = ph.disease_stage.str.extract(r"pN(\d)")[0].astype(float)
    d = pd.DataFrame(dict(time=ph.time, event=ph.event, age=pd.to_numeric(ph.age, errors="coerce"), male=(ph.sex == "Male").astype(float),
                          smoking=ph.smoking_history.map({"Never smoked": "never", "Smoked in the past": "ever", "Currently smoking": "ever"}),
                          node_pos=(pN > 0).astype(float).where(pN.notna()),
                          chemo=ph.clinical_treatment_adjuvant_chemo.map({"Yes": 1.0, "No": 0.0})), index=ph.index)
    d["WNT"] = G_[lock["wnt_genes"]].mean(axis=1); d["HLA"] = G_[lock["hla_genes"]].mean(axis=1)
    return d, flow

def evaluate(name, d, covars, subgroups, cd274=False, extra_sens=None):
    """Everything for one cohort. Returns list of summary rows."""
    rows = []; n = len(d)
    t, e = d.time.values, d.event.values
    d = d.copy()
    d["zW"], d["zH"] = ztrans(d.WNT), ztrans(d.HLA)
    d["risk"] = bW * d.zW + bH * d.zH                                  # PRIMARY (within-cohort z-scores)
    d["risk_tcga_scale"] = bW * (d.WNT - muW) / sdW + bH * (d.HLA - muH) / sdH   # sensitivity: TCGA means / SDs unchanged
    say(f"\n################ {name}: n = {n}, deaths = {int(e.sum())} ################")
    med, lo, hi = su.km_median(t, e); fu = su.median_followup(t, e)
    say(f"Kaplan-Meier median OS: {'not reached' if not np.isfinite(med) else f'{med:.1f} mo ({lo:.1f}-{hi:.1f})'} | median follow-up (reverse KM): {fu[0]:.1f} mo "
        f"({fu[1]:.1f}-{fu[2]:.1f}) | median of observed times: {np.median(t):.1f} | survival at 36/60 mo: {su.survival_at(t, e, 36):.2f} / {su.survival_at(t, e, 60):.2f}")
    say(f"correlation of the two scores in this cohort: WNT vs HLA r = {np.corrcoef(d.WNT, d.HLA)[0, 1]:.2f}")

    # ---- C-index, fixed direction
    c, clo, chi = su.bootstrap_c(t, e, d.risk.values, n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
    say(f"\nLOCKED TRIAGE SCORE, C-index = {c:.3f} (95% bootstrap CI {clo:.3f}-{chi:.3f}), n = {n}, deaths = {int(e.sum())}")
    rows.append(dict(cohort=name, analysis="Triage (locked, within-cohort z)", n=n, deaths=int(e.sum()), C=c, lo=clo, hi=chi))
    c2, l2, h2 = su.bootstrap_c(t, e, d.risk_tcga_scale.values, n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
    say(f"   sensitivity - TCGA means/SDs applied unchanged: C = {c2:.3f} ({l2:.3f}-{h2:.3f})")
    rows.append(dict(cohort=name, analysis="Triage (locked, TCGA scale)", n=n, deaths=int(e.sum()), C=c2, lo=l2, hi=h2))
    for lab, v in (("WNT score alone (risk = WNT)", d.WNT.values), ("HLA mean alone (risk = HLA)", d.HLA.values)):
        cc, a, b = su.bootstrap_c(t, e, v, n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
        say(f"   {lab}: C = {cc:.3f} ({a:.3f}-{b:.3f})")
        rows.append(dict(cohort=name, analysis=lab, n=n, deaths=int(e.sum()), C=cc, lo=a, hi=b))
    if cd274:
        cc, a, b = su.bootstrap_c(t, e, d.CD274.values, n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
        pdc = su.paired_delta_c(t, e, d.risk.values, d.CD274.values, n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
        say(f"   CD274 expression alone (risk = log2 expression, probes {list(probes_cd274.probe)}): C = {cc:.3f} ({a:.3f}-{b:.3f})")
        say(f"   Triage minus CD274, same patients (paired bootstrap): dC = {pdc['delta']:.3f} (95% CI {pdc['lo']:.3f} to {pdc['hi']:.3f}), p = {pdc['p']:.3f}")
        rows.append(dict(cohort=name, analysis="CD274 expression alone", n=n, deaths=int(e.sum()), C=cc, lo=a, hi=b))
        rows.append(dict(cohort=name, analysis="Triage minus CD274 (paired)", n=n, deaths=int(e.sum()), C=pdc["delta"], lo=pdc["lo"], hi=pdc["hi"], p=pdc["p"]))
    else:
        say("   CD274 comparator: NOT AVAILABLE in this cohort (GPL96 / HG-U133A has no CD274 probe set).")

    # ---- calibration / effect size
    cx = su.cox_fit(d.risk.values, t, e, names=["LP"]).iloc[0]
    sd_lp = d.risk.std(ddof=1); cz = su.cox_fit((d.risk / sd_lp).values, t, e, names=["LP_per_SD"]).iloc[0]
    say(f"calibration slope (Cox coefficient on the locked linear predictor; 1.0 = perfect, <1 = TCGA effect too strong here): "
        f"{cx.coef:.2f} (95% CI {np.log(cx.HR_lo):.2f} to {np.log(cx.HR_hi):.2f}), p = {cx.p:.3f}")
    say(f"hazard ratio per SD of the linear predictor: {cz.HR:.2f} ({cz.HR_lo:.2f}-{cz.HR_hi:.2f}), p = {cz.p:.4f}")
    rows.append(dict(cohort=name, analysis="HR per SD of Triage risk", n=n, deaths=int(e.sum()), C=cz.HR, lo=cz.HR_lo, hi=cz.HR_hi, p=cz.p))
    rows.append(dict(cohort=name, analysis="calibration slope", n=n, deaths=int(e.sum()), C=cx.coef, lo=np.log(cx.HR_lo), hi=np.log(cx.HR_hi), p=cx.p))

    # ---- two risk groups (cohort-median cutoff)
    for lab, col, cut in (("within-cohort median split (PRIMARY)", "risk", d.risk.median()),
                          ("TCGA-scale risk with the fixed TCGA cutoff (sensitivity)", "risk_tcga_scale", lock["tcga_median_cutoff"])):
        hi_ = (d[col] > cut).astype(int).values
        say(f"\nrisk groups - {lab}: high n = {int(hi_.sum())}, low n = {int((1 - hi_).sum())}")
        if hi_.sum() < 5 or (1 - hi_).sum() < 5:
            say("   (one group has <5 patients - no test)"); continue
        chi2, p = su.logrank(t, e, hi_); hr = su.cox_fit(hi_.astype(float), t, e, names=["hi"]).iloc[0]
        say(f"   log-rank chi2 = {chi2:.2f}, p = {p:.4f}; HR high vs low = {hr.HR:.2f} ({hr.HR_lo:.2f}-{hr.HR_hi:.2f})")
        for g, l in ((0, "low"), (1, "high")):
            m = hi_ == g; md = su.km_median(t[m], e[m])
            say(f"   {l}: deaths {int(e[m].sum())}; KM median = {'not reached' if not np.isfinite(md[0]) else f'{md[0]:.1f} mo'}; "
                f"survival at 36/60 mo = {su.survival_at(t[m], e[m], 36):.2f} / {su.survival_at(t[m], e[m], 60):.2f}")
        rows.append(dict(cohort=name, analysis=f"HR high vs low: {lab}", n=n, deaths=int(e.sum()), C=hr.HR, lo=hr.HR_lo, hi=hr.HR_hi, p=p))

    # ---- adjusted Cox
    a = d.dropna(subset=covars)
    if len(a) > 30:
        X = np.column_stack([(a.risk / sd_lp).values] + [a[c_].values for c_ in covars])
        cm = su.cox_fit(X, a.time.values, a.event.values, names=["Triage (per SD)"] + covars)
        say(f"\nmultivariable Cox (n = {len(a)}, deaths = {int(a.event.sum())}), covariates {covars}:")
        say(cm[["HR", "HR_lo", "HR_hi", "p"]].round(3).to_string())
        r0 = cm.iloc[0]; rows.append(dict(cohort=name, analysis="Triage HR per SD, adjusted", n=len(a), deaths=int(a.event.sum()), C=r0.HR, lo=r0.HR_lo, hi=r0.HR_hi, p=r0.p))

    # ---- subgroups
    say("\nsubgroups (locked score, C-index; descriptive - small groups give very wide intervals):")
    srows = []
    for lab, m in subgroups(d).items():
        m = np.asarray(m, bool); dd = int(e[m].sum())
        if m.sum() < 15 or dd < 5:
            srows.append(dict(group=lab, n=int(m.sum()), deaths=dd, C=np.nan, lo=np.nan, hi=np.nan, note="too few events")); continue
        cc, a_, b_ = su.bootstrap_c(t[m], e[m], d.risk.values[m], n_boot=C.N_BOOT_CI, seed=C.GEO_SEED)
        srows.append(dict(group=lab, n=int(m.sum()), deaths=dd, C=cc, lo=a_, hi=b_, note="<10 deaths: unstable" if dd < 10 else ""))
        rows.append(dict(cohort=name, analysis=f"subgroup: {lab}", n=int(m.sum()), deaths=dd, C=cc, lo=a_, hi=b_))
    say(pd.DataFrame(srows).round(3).to_string(index=False))
    d.to_csv(C.RESULTS / f"geo_patients_{name}.csv")
    return rows, d

all_rows = []; flows = []
# ---- GSE31210
d31, f31, n_flag = load_31210()
say("\n=== GSE31210 (GPL570, Okayama et al.; resected stage I-II lung adenocarcinoma, Japan) ===")
sg31 = lambda d: {"all": np.ones(len(d), bool), "never-smokers": d.smoking == "never", "ever-smokers": d.smoking == "ever",
                  "EGFR-mutant": d.egfr == 1, "EGFR wild-type": d.egfr == 0, "stage I": d.stage2 == 0, "stage II": d.stage2 == 1}
if C.GSE31210_EXCLUDE_FLAGGED:
    prim = d31[~d31.flagged]; f31.append((f"after excluding {n_flag} patients flagged 'exclude for prognosis analysis' (PRIMARY cohort)", len(prim)))
else:
    prim = d31
flows += [("GSE31210",) + x for x in f31]
r, _ = evaluate("GSE31210", prim, ["age", "male", "stage2"], sg31, cd274=True); all_rows += r
if C.GSE31210_EXCLUDE_FLAGGED:
    say("\n----- SENSITIVITY: GSE31210 keeping the flagged patients -----")
    r, _ = evaluate("GSE31210_all226", d31, ["age", "male", "stage2"], sg31, cd274=True); all_rows += r
# ---- GSE68465
d68, f68 = load_68465()
say("\n=== GSE68465 (GPL96, Shedden et al. / Director's Challenge; resected lung adenocarcinoma, 4 US sites) ===")
sg68 = lambda d: {"all": np.ones(len(d), bool), "never-smokers": d.smoking == "never", "ever-smokers": d.smoking == "ever",
                  "node-negative (pN0)": d.node_pos == 0, "node-positive": d.node_pos == 1,
                  "no adjuvant chemo": d.chemo == 0, "adjuvant chemo": d.chemo == 1}
flows += [("GSE68465",) + x for x in f68]
r, _ = evaluate("GSE68465", d68, ["age", "male", "node_pos", "chemo"], sg68, cd274=False); all_rows += r

pd.DataFrame(flows, columns=["cohort", "step", "n"]).to_csv(C.RESULTS / "geo_flow_table.csv", index=False)
pd.DataFrame(all_rows).to_csv(C.RESULTS / "geo_validation_summary.csv", index=False)
say("\n=== PATIENT FLOW ===")
say(pd.DataFrame(flows, columns=["cohort", "step", "n"]).to_string(index=False))
say("\nSaved: results/geo_validation_summary.csv, geo_flow_table.csv, geo_probe_table.csv, geo_patients_*.csv")
open(C.RESULTS / "geo_step06_report.txt", "w").write("\n".join(log))
