"""
05_triage_tcga.py - fit the Triage Score in TCGA and report it honestly.

Run:   python 05_triage_tcga.py            (full run: ~10-20 min on a laptop; uses all but one CPU core)
       python 05_triage_tcga.py --quick    (tiny bootstrap, just to check that it runs)
Needs: step 04 done (results/tcga_features.csv).

What it answers (reviewer Must-fix 2 and 5):
  * fixed risk direction for every marker (higher value = higher hazard), C-index with bootstrap CI
  * LASSO settings written out: 10 candidates, standardised inside each fold, 10-fold CV stratified by event,
    50-lambda log grid, lambda chosen by highest mean out-of-fold C ("min" rule; "1se" shown as sensitivity)
  * internal validation: Harrell optimism correction (the WHOLE pipeline re-run in every bootstrap resample) AND nested CV
  * how stable is the selected feature set (different CV splits; bootstrap selection frequency)
  * Triage vs CD274 on the same patients (paired bootstrap difference in C)
Writes: results/triage_fit_tcga.json (the LOCKED model), results/tcga_triage_risk.csv, lasso_cv_curve_tcga.csv,
        tcga_univariable.csv, tcga_step05_report.txt
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"                       # one thread per worker; the parallelism is over bootstrap resamples
import sys, json, time
import multiprocessing as mp
import numpy as np
import pandas as pd
import config as C
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su
import pipeline as pl

QUICK = "--quick" in sys.argv
N_BOOT_OPT = 6 if QUICK else C.N_BOOT_OPTIMISM
N_BOOT_CI = 50 if QUICK else C.N_BOOT_CI
N_STAB = 3 if QUICK else 10
FAST_TOL = 1e-7                      # tolerance for the repeated fits (changes coefficients by < 1e-4); main fit uses 1e-9
KW_FAST = dict(n_folds=C.CV_FOLDS, n_lambda=C.LASSO_N_LAMBDA, rule=C.LASSO_RULE, tol=FAST_TOL)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

def run_pool(fn, n_tasks, init_args, procs):
    t0 = time.time(); out = []
    with mp.Pool(procs, initializer=pl.init, initargs=init_args) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, range(n_tasks)), 1):
            out.append(r)
            if i % max(1, n_tasks // 10) == 0:
                print(f"   ... {i}/{n_tasks} done ({time.time()-t0:.0f}s)", flush=True)
    return [r for r in out if r is not None]

def main():
    procs = max(1, (mp.cpu_count() or 2) - 1)
    d = pd.read_csv(C.RESULTS / "tcga_features.csv"); d = d[d.complete].reset_index(drop=True)
    cl = pd.read_csv(C.RESULTS / "tcga_cohort.csv")[["SAMPLE_ID", "AGE", "SEX"]]
    d = d.merge(cl, on="SAMPLE_ID", how="left")
    X = d[C.CANDIDATES].values.astype(float); t = d.time.values; e = d.event.values.astype(int)
    names = C.CANDIDATES
    say(f"TCGA-LUAD analytic cohort for modelling: n = {len(d)}, deaths = {int(e.sum())}, workers = {procs}, quick = {QUICK}")
    say(f"settings: seed {C.SEED}; {C.CV_FOLDS}-fold CV stratified by event; {C.LASSO_N_LAMBDA} lambdas (log grid, ratio 1e-3); "
        f"rule = {C.LASSO_RULE}; bootstrap CI {N_BOOT_CI}; optimism bootstrap {N_BOOT_OPT}")

    # ---------- 1. every candidate on its own, fixed direction
    say("\n=== 1. SINGLE MARKERS (risk = the value itself; C < 0.5 means higher value goes with LONGER survival) ===")
    rows = []
    for j, nm in enumerate(names):
        c, lo, hi = su.bootstrap_c(t, e, X[:, j], n_boot=N_BOOT_CI, seed=C.SEED)
        z = (X[:, j] - X[:, j].mean()) / X[:, j].std(ddof=1)
        cf = su.cox_fit(z, t, e, names=[nm]).iloc[0]
        rows.append(dict(feature=nm, C=c, C_lo=lo, C_hi=hi, HR_per_SD=cf.HR, HR_lo=cf.HR_lo, HR_hi=cf.HR_hi, p=cf.p))
    uni = pd.DataFrame(rows); uni.to_csv(C.RESULTS / "tcga_univariable.csv", index=False)
    say(uni.round(3).to_string(index=False))

    # ---------- 2. the LASSO fit (main)
    say("\n=== 2. COX-LASSO ON ALL 10 CANDIDATES ===")
    t0 = time.time()
    fit = su.fit_cox_lasso_cv(X, t, e, names=names, n_folds=C.CV_FOLDS, n_lambda=C.LASSO_N_LAMBDA, rule=C.LASSO_RULE, seed=C.SEED)
    fit1 = su.fit_cox_lasso_cv(X, t, e, names=names, n_folds=C.CV_FOLDS, n_lambda=C.LASSO_N_LAMBDA, rule="1se", seed=C.SEED)
    say(f"fit time {time.time()-t0:.0f}s | chosen lambda ({C.LASSO_RULE}) = {fit.lam:.4f} | 1se-rule lambda = {fit1.lam:.4f}")
    fit.cv.to_csv(C.RESULTS / "lasso_cv_curve_tcga.csv", index=False)
    i = int(np.argmin(np.abs(fit.cv.lambda_.values - fit.lam)))
    say(f"mean out-of-fold C at chosen lambda = {fit.cv.mean_cv_c[i]:.3f} (SE {fit.cv.se_cv_c[i]:.3f}); at lambda_max (null model) = {fit.cv.mean_cv_c[0]:.3f}")
    ct = fit.coef_table; ct["coef_1se_rule"] = fit1.beta_std
    say(ct.round(4).to_string())
    kept = [n for n, b in zip(names, fit.beta_std) if b != 0]
    say(f"retained ({len(kept)}): {kept}")
    risk = fit.risk(X); apparent = su.harrell_c(t, e, risk)
    ca, alo, ahi = su.bootstrap_c(t, e, risk, n_boot=N_BOOT_CI, seed=C.SEED)
    say(f"APPARENT C-index of Triage Score (in the data it was fitted on): {ca:.3f} (95% bootstrap CI {alo:.3f}-{ahi:.3f}; "
        f"this CI ignores the model-selection step, so it is too narrow)")

    # ---------- 3. CD274 comparator, paired
    j = names.index("CD274_expr")
    pdc = su.paired_delta_c(t, e, risk, X[:, j], n_boot=N_BOOT_CI, seed=C.SEED)
    say(f"\nCD274 expression alone (risk = log2 expression): C = {pdc['c_b']:.3f}")
    say(f"Triage minus CD274 (apparent, same patients, paired bootstrap): dC = {pdc['delta']:.3f} (95% CI {pdc['lo']:.3f} to {pdc['hi']:.3f}), p = {pdc['p']:.3f}")

    # ---------- 4. selection stability over different CV splits
    say("\n=== 3. STABILITY OF THE SELECTED SET (same data, different random CV splits) ===")
    stab = run_pool(pl.stability_task, N_STAB, (X, t, e, names, KW_FAST, C.SEED), procs)
    S = np.array([r["sel"] for r in stab])
    say(pd.DataFrame({"selected_in_n_splits": S.sum(0), "of": len(stab)}, index=names).to_string())
    say("number selected per split:", sorted(int(s.sum()) for s in S), "| lambdas:", [round(r["lam"], 4) for r in stab])

    # ---------- 5. Harrell optimism correction
    say(f"\n=== 4. INTERNAL VALIDATION A: HARRELL BOOTSTRAP OPTIMISM CORRECTION ({N_BOOT_OPT} resamples, whole pipeline each time) ===")
    t0 = time.time()
    ob = run_pool(pl.boot_task, N_BOOT_OPT, (X, t, e, names, KW_FAST, C.SEED + 1000), procs)
    opt = np.array([r["c_boot"] - r["c_orig"] for r in ob])
    corrected = apparent - opt.mean()
    say(f"resamples used: {len(ob)} | mean optimism = {opt.mean():.3f} (SD {opt.std(ddof=1):.3f}) | time {time.time()-t0:.0f}s")
    say(f"apparent C = {apparent:.3f}  ->  OPTIMISM-CORRECTED C = {corrected:.3f}")
    B = np.array([r["sel"] for r in ob])
    say("selection frequency across bootstrap resamples:")
    say(pd.DataFrame({"pct_selected": (100 * B.mean(0)).round(0)}, index=names).T.to_string())
    say(f"features selected per resample: median {int(np.median(B.sum(1)))}, range {int(B.sum(1).min())}-{int(B.sum(1).max())}")
    say(f"CD274 alone C = {pdc['c_b']:.3f} needs no correction (nothing is fitted). Corrected Triage minus CD274 = {corrected - pdc['c_b']:.3f}")

    # ---------- 6. nested CV
    say("\n=== 5. INTERNAL VALIDATION B: NESTED 10-FOLD CROSS-VALIDATION (held-out folds never touch model building) ===")
    outer = su._stratified_folds(e, 10, np.random.default_rng(C.SEED + 7))
    nest = sorted(run_pool(pl.nested_task, 10, (X, t, e, names, KW_FAST, C.SEED + 2000, outer), procs), key=lambda r: r["fold"])
    cn = np.array([r["c_triage"] for r in nest])
    cd_fold = np.array([su.harrell_c(t[outer == k], e[outer == k], X[outer == k, j]) for k in range(10)])
    say(pd.DataFrame(dict(fold=[r["fold"] for r in nest], n=[r["n_test"] for r in nest], deaths=[r["events_test"] for r in nest],
                          C_triage=cn.round(3), C_CD274=cd_fold.round(3))).to_string(index=False))
    say(f"mean held-out C: Triage {np.nanmean(cn):.3f} (SD across folds {np.nanstd(cn, ddof=1):.3f}) | CD274 {np.nanmean(cd_fold):.3f}")

    # ---------- 7. risk groups
    say("\n=== 6. TWO RISK GROUPS (cutoff = TCGA median of the Triage risk, fixed) ===")
    cutoff = float(np.median(risk)); high = (risk > cutoff).astype(int)
    lr = su.logrank(t, e, high)
    chi, p_lr = (lr["chi2"], lr["p"]) if isinstance(lr, dict) else (lr[0], lr[1])
    hr = su.cox_fit(high.astype(float), t, e, names=["high_vs_low"]).iloc[0]
    say(f"cutoff = {cutoff:.4f}; high n = {int(high.sum())}, low n = {int((1-high).sum())} | log-rank chi2 = {chi:.2f}, p = {p_lr:.4f} | "
        f"HR high vs low = {hr.HR:.2f} ({hr.HR_lo:.2f}-{hr.HR_hi:.2f})")
    for g, lab in ((0, "low"), (1, "high")):
        m = high == g; med, lo_, hi_ = su.km_median(t[m], e[m])
        say(f"   {lab}: deaths {int(e[m].sum())}, KM median OS = {'not reached' if not np.isfinite(med) else f'{med:.1f} mo ({lo_:.1f}-{hi_:.1f})'}, "
            f"survival at 36 / 60 mo = {su.survival_at(t[m], e[m], 36):.2f} / {su.survival_at(t[m], e[m], 60):.2f}")
    say("(this dichotomy is in-sample; the cutoff is only meaningful as a LOCKED rule applied to the validation cohorts)")

    # ---------- 8. adjusted Cox
    ad = d.assign(risk_z=(risk - risk.mean()) / risk.std(ddof=1), male=(d.SEX == "Male").astype(float),
                  age10=pd.to_numeric(d.AGE, errors="coerce") / 10, stage34=(d.stage_group == "III-IV").astype(float))
    ad = ad[(d.stage_group != "missing") & ad.age10.notna()]
    cm = su.cox_fit(ad[["risk_z", "age10", "male", "stage34"]].values, ad.time.values, ad.event.values,
                    names=["Triage (per SD)", "age (per 10 y)", "male", "stage III-IV"])
    say(f"\n=== 7. MULTIVARIABLE COX (n = {len(ad)}, deaths = {int(ad.event.sum())}) ===")
    say(cm[["HR", "HR_lo", "HR_hi", "p"]].round(3).to_string())

    # ---------- 9. subgroups (the model was fitted on everyone -> descriptive only)
    say("\n=== 8. SUBGROUPS (descriptive; model fitted on all 487, so these C values are apparent and the groups are small) ===")
    sg = {"never-smokers": d.smoking_group == "never", "ever-smokers": d.smoking_group == "ever",
          "stage I-II": d.stage_group == "I-II", "stage III-IV": d.stage_group == "III-IV",
          "EGFR-mutant": d.EGFR_mut == 1, "EGFR wild-type": d.EGFR_mut == 0, "all": np.ones(len(d), bool)}
    rows = []
    for nm, m in sg.items():
        m = np.asarray(m)
        c1 = su.bootstrap_c(t[m], e[m], risk[m], n_boot=min(N_BOOT_CI, 500), seed=C.SEED)
        c2 = su.bootstrap_c(t[m], e[m], X[m, j], n_boot=min(N_BOOT_CI, 500), seed=C.SEED)
        rows.append(dict(group=nm, n=int(m.sum()), deaths=int(e[m].sum()), C_triage=c1[0], lo=c1[1], hi=c1[2], C_CD274=c2[0], lo2=c2[1], hi2=c2[2]))
    sgt = pd.DataFrame(rows); sgt.to_csv(C.RESULTS / "tcga_triage_subgroups.csv", index=False)
    say(sgt.round(3).to_string(index=False))

    # ---------- 10. lock
    out = d[["SAMPLE_ID", "PATIENT_ID", "time", "event", "smoking_group", "stage_group", "EGFR_mut"]].copy()
    out["triage_risk"] = risk; out["triage_high"] = high; out["CD274_expr"] = X[:, j]
    out.to_csv(C.RESULTS / ("tcga_triage_risk_QUICK.csv" if QUICK else "tcga_triage_risk.csv"), index=False)
    lock = dict(locked_on=time.strftime("%Y-%m-%d"), seed=C.SEED, n=len(d), deaths=int(e.sum()), features=names,
                feature_mean=fit.mu.tolist(), feature_sd_ddof0=fit.sd.tolist(), coef_standardised=fit.beta_std.tolist(),
                lambda_=float(fit.lam), rule=C.LASSO_RULE, retained=kept, tcga_median_cutoff=cutoff,
                wnt_definition=C.WNT_PRIMARY, wnt_genes=C.WNT_GENES_7 if C.WNT_PRIMARY == "7gene" else C.WNT_GENES,
                hla_genes=C.HLA_GENES, apparent_c=apparent, optimism_corrected_c=corrected,
                note="Locked before any validation cohort was touched. Do not edit.")
    json.dump(lock, open(C.RESULTS / ("triage_fit_tcga_QUICK.json" if QUICK else "triage_fit_tcga.json"), "w"), indent=2)
    say("\nSaved: results/triage_fit_tcga.json (LOCKED model), tcga_triage_risk.csv, lasso_cv_curve_tcga.csv, tcga_univariable.csv, tcga_triage_subgroups.csv")
    open(C.RESULTS / ("tcga_step05_report" + ("_QUICK" if QUICK else "") + ".txt"), "w").write("\n".join(log))

if __name__ == "__main__":
    main()
