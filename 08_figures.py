"""
08_figures.py - every figure is drawn from the saved result files, so a number on a figure can always be traced to a CSV.

Run:  python 08_figures.py        Needs steps 04-06 done.
Writes: results/figures/fig1_cindex_forest.(png|pdf), fig2_km_risk_groups, fig3_lasso_cv, fig4_single_marker_c, fig5_sbs4_cd274
Colour/style rules: two validated colours (blue / orange) AND different line styles / marker shapes, so the figures survive
black-and-white printing; serif font to match the journal; no numbers printed on points except where a reader needs them.
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#6b6a66", "#1a1a19", "#52514e"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
    "pdf.fonttype": 42})
OUT = C.RESULTS / "figures"; OUT.mkdir(exist_ok=True)
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig); print("saved", OUT / f"{name}.png")

lock = json.load(open(C.RESULTS / "triage_fit_tcga.json"))
geo = pd.read_csv(C.RESULTS / "geo_validation_summary.csv")
uni = pd.read_csv(C.RESULTS / "tcga_univariable.csv").set_index("feature")
sub = pd.read_csv(C.RESULTS / "tcga_triage_subgroups.csv").set_index("group")
def g(cohort, analysis):
    r = geo[(geo.cohort == cohort) & (geo.analysis == analysis)].iloc[0]; return r.C, r.lo, r.hi

# ============ Figure 1: C-index forest ============
rows = [("TCGA-LUAD  (development, n = 487, 175 deaths)", None),
        ("Triage Score, apparent", ("tri", sub.loc["all", "C_triage"], sub.loc["all", "lo"], sub.loc["all", "hi"])),
        ("Triage Score, optimism-corrected", ("corr", lock["optimism_corrected_c"], np.nan, np.nan)),
        ("WNT score alone", ("part", uni.loc["WNT_score", "C"], uni.loc["WNT_score", "C_lo"], uni.loc["WNT_score", "C_hi"])),
        ("HLA mean alone", ("part", uni.loc["HLA_mean", "C"], uni.loc["HLA_mean", "C_lo"], uni.loc["HLA_mean", "C_hi"])),
        ("CD274 expression alone", ("cd", uni.loc["CD274_expr", "C"], uni.loc["CD274_expr", "C_lo"], uni.loc["CD274_expr", "C_hi"])),
        ("GSE31210  (validation, n = 204, 30 deaths)", None),
        ("Triage Score, locked", ("tri",) + g("GSE31210", "Triage (locked, within-cohort z)")),
        ("WNT score alone", ("part",) + g("GSE31210", "WNT score alone (risk = WNT)")),
        ("HLA mean alone", ("part",) + g("GSE31210", "HLA mean alone (risk = HLA)")),
        ("CD274 expression alone", ("cd",) + g("GSE31210", "CD274 expression alone")),
        ("GSE68465  (validation, n = 442, 236 deaths)", None),
        ("Triage Score, locked", ("tri",) + g("GSE68465", "Triage (locked, within-cohort z)")),
        ("WNT score alone", ("part",) + g("GSE68465", "WNT score alone (risk = WNT)")),
        ("HLA mean alone", ("part",) + g("GSE68465", "HLA mean alone (risk = HLA)")),
        ("CD274 expression alone  (no probe on this array)", None)]
fig, ax = plt.subplots(figsize=(6.6, 5.4))
y = len(rows)
sty = {"tri": dict(color=BLUE, marker="o", ms=6.5), "corr": dict(color=BLUE, marker="D", ms=6, mfc="white"),
       "part": dict(color=GREY, marker="o", ms=5, mfc="white"), "cd": dict(color=ORANGE, marker="s", ms=5.5)}
yt, yl = [], []
for i, (lab, d) in enumerate(rows):
    yy = len(rows) - i; yt.append(yy)
    if d is None:
        yl.append(lab); ax.text(-0.02, yy, "", transform=ax.get_yaxis_transform()); continue
    yl.append("   " + lab); k, c, lo, hi = d; s = dict(sty[k]); col = s.pop("color")
    if np.isfinite(lo): ax.plot([lo, hi], [yy, yy], color=col, lw=1.6, solid_capstyle="butt")
    ax.plot([c], [yy], ls="none", color=col, mec=col, **{**dict(mfc=col), **s})
    ax.text(0.935, yy, f"{c:.2f}" + (f" ({lo:.2f}–{hi:.2f})" if np.isfinite(lo) else ""), ha="right", va="center", fontsize=8, color=MUTED)
ax.axvline(0.5, color=INK, lw=1, ls=(0, (4, 3)))
ax.set_yticks(yt); ax.set_yticklabels(yl)
for t_, (lab, d) in zip(ax.get_yticklabels(), rows):
    if d is None: t_.set_fontweight("bold")
ax.grid(axis="y", visible=False); ax.set_xlim(0.30, 0.94); ax.set_ylim(0.3, len(rows) + 0.8)
ax.set_xlabel("Harrell C-index (95% bootstrap CI);  risk = higher value → higher hazard;  0.5 = no discrimination")
ax.set_title("Discrimination of overall survival: development vs. external validation", loc="left", fontsize=10, fontweight="bold")
fig.text(0.0, -0.035, "TCGA 'apparent' = in the data used for fitting. Optimism-corrected = Harrell bootstrap (200 resamples, whole pipeline re-run); no CI computed for the corrected value.\nValidation cohorts: score is z-scored within each cohort and applied with the locked TCGA coefficients; nothing was re-fitted.", fontsize=7.2, color=MUTED, va="top")
save(fig, "fig1_cindex_forest")

# ============ Figure 2: Kaplan-Meier by risk group ============
tc = pd.read_csv(C.RESULTS / "tcga_triage_risk.csv")
panels = [("TCGA-LUAD (development; in-sample)", tc.time.values, tc.event.values, tc.triage_high.values, "median of TCGA risk"),
          ("GSE31210 (validation)", None, None, None, "cohort median"),
          ("GSE68465 (validation)", None, None, None, "cohort median")]
for k, f in ((1, "GSE31210"), (2, "GSE68465")):
    p = pd.read_csv(C.RESULTS / f"geo_patients_{f}.csv", index_col=0)
    panels[k] = (panels[k][0], p.time.values, p.event.values, (p.risk > p.risk.median()).astype(int).values, panels[k][4])
fig = plt.figure(figsize=(9.6, 4.6)); gs = fig.add_gridspec(2, 3, height_ratios=[5, 1.0], hspace=0.30, wspace=0.28)
ticks = [0, 24, 48, 72, 96, 120]
for j, (title, t, e, hi, how) in enumerate(panels):
    ax = fig.add_subplot(gs[0, j]); axr = fig.add_subplot(gs[1, j], sharex=ax)
    chi2, p = su.logrank(t, e, hi); hr = su.cox_fit(hi.astype(float), t, e, names=["h"]).iloc[0]
    for gval, col, ls, lab in ((0, BLUE, "-", "Lower risk"), (1, ORANGE, (0, (5, 2)), "Higher risk")):
        m = hi == gval; km = su.kaplan_meier(t[m], e[m])
        tt = np.r_[0, km.time.values]; ss = np.r_[1, km.surv.values]
        ax.step(tt, ss, where="post", color=col, lw=1.8, ls=ls, label=f"{lab} (n = {int(m.sum())}, {int(e[m].sum())} deaths)")
        cens = m & (e == 0) & (t <= 120)
        if cens.sum():
            sv = [su.kaplan_meier(t[m], e[m]).pipe(lambda d_: d_.surv.values[np.searchsorted(d_.time.values, x, side="right") - 1] if x >= d_.time.values[0] else 1.0) for x in t[cens]]
            ax.plot(t[cens], sv, ls="none", marker="|", ms=4, color=col, alpha=0.45)
        for ti, x in enumerate(ticks):
            axr.text(x, 0.72 - gval * 0.62, str(int((t[m] >= x).sum())), color=col, ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 120); ax.set_ylim(0, 1.02); ax.set_xticks(ticks); plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.text(0.03, 0.33, f"HR {hr.HR:.2f} (95% CI {hr.HR_lo:.2f}–{hr.HR_hi:.2f})\nlog-rank {ptxt}\nsplit: {how}", transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=MUTED)
    ax.legend(loc="lower left", fontsize=7.4, handlelength=2.6, bbox_to_anchor=(0.0, 0.0))
    if j == 0: ax.set_ylabel("Overall survival probability")
    axr.set_ylim(0, 1.3); axr.set_yticks([]); axr.grid(False)
    for s_ in ("left",): axr.spines[s_].set_visible(False)
    axr.set_xlabel("Months"); axr.set_xticks(ticks)
    axr.text(-0.07, 0.5, "No. at risk", transform=axr.transAxes, ha="right", va="center", fontsize=7.4, color=MUTED) if j == 0 else None
fig.suptitle("Kaplan–Meier overall survival by locked Triage risk group", x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=1.0)
save(fig, "fig2_km_risk_groups")

# ============ Figure 3: LASSO cross-validation curve ============
cv = pd.read_csv(C.RESULTS / "lasso_cv_curve_tcga.csv")
i_best = int(cv.mean_cv_c.values.argmax()); thr = cv.mean_cv_c[i_best] - cv.se_cv_c[i_best]
i_1se = int(np.where(cv.mean_cv_c.values >= thr)[0].min())
fig, ax = plt.subplots(figsize=(6.2, 3.8)); x = np.log10(cv.lambda_)
ax.fill_between(x, cv.mean_cv_c - cv.se_cv_c, cv.mean_cv_c + cv.se_cv_c, color=BLUE, alpha=0.18, lw=0)
ax.plot(x, cv.mean_cv_c, color=BLUE, lw=1.8)
ax.axhline(0.5, color=INK, lw=0.9, ls=(0, (4, 3)))
ax.axvline(x[i_best], color=INK, lw=1, ls="-"); ax.axvline(x[i_1se], color=ORANGE, lw=1.2, ls=(0, (5, 2)))
ax.text(x[i_best], cv.mean_cv_c.min() + 0.002, " chosen (max CV C)\n  2 predictors", fontsize=7.6, va="bottom", ha="left")
ax.text(x[i_1se] + 0.03, 0.52, "1-SE rule,\n1 predictor", fontsize=7.6, va="bottom", ha="right", color=MUTED)
ax2 = ax.secondary_xaxis("top"); idx = np.arange(0, len(cv), 6)
ax2.set_xticks(x.values[idx]); ax2.set_xticklabels(cv.n_nonzero.values[idx].astype(str)); ax2.set_xlabel("Predictors with non-zero coefficient (of 10)", fontsize=8, color=MUTED)
ax.set_xlim(-0.55, x.min() - 0.1)
ax.set_xlabel("log10(λ); penalty gets stronger to the left")
ax.set_ylabel("Mean out-of-fold C-index (10-fold CV, ± SE)")
ax.set_title("Cox-LASSO tuning in TCGA-LUAD (n = 487)", loc="left", fontsize=10, fontweight="bold", pad=26)
save(fig, "fig3_lasso_cv")

# ============ Figure 4: single markers in TCGA ============
u = uni.sort_values("C"); fig, ax = plt.subplots(figsize=(5.8, 3.9))
labels = {"TMB": "Tumour mutational burden", "SBS4": "SBS4 weight (tobacco signature)", "CD274_meth": "CD274 promoter methylation", "IFNG_score": "IFN-γ score (10 genes)",
          "WNT_score": "WNT score (7 genes)", "CD8A": "CD8A expression", "HLA_mean": "HLA mean (5 genes)", "CNA_burden": "Copy-number burden", "CD274_expr": "CD274 expression", "EGFR_mut": "EGFR mutation"}
for yy, (nm, r) in enumerate(u.iterrows()):
    col = ORANGE if nm == "CD274_expr" else BLUE if nm in ("WNT_score", "HLA_mean") else GREY
    mk = "s" if nm == "CD274_expr" else "o"
    ax.plot([r.C_lo, r.C_hi], [yy, yy], color=col, lw=1.6); ax.plot([r.C], [yy], marker=mk, color=col, ms=5.5, mfc=col if nm in ("WNT_score", "HLA_mean", "CD274_expr") else "white", ls="none")
ax.set_yticks(range(len(u))); ax.set_yticklabels([labels[n] for n in u.index]); ax.axvline(0.5, color=INK, lw=1, ls=(0, (4, 3)))
ax.grid(axis="y", visible=False); ax.set_xlabel("Harrell C-index (95% bootstrap CI);  C < 0.5: higher value goes with LONGER survival")
ax.set_title("Each candidate on its own (TCGA-LUAD, n = 487)", loc="left", fontsize=10, fontweight="bold")
ax.text(0.99, 0.02, "Filled = retained by the LASSO or the PD-L1 comparator", transform=ax.transAxes, ha="right", fontsize=7.2, color=MUTED)
save(fig, "fig4_single_marker_c")

# ============ Figure 5: SBS4 vs CD274 by clinical smoking group ============
f = pd.read_csv(C.RESULTS / "tcga_features.csv"); f = f[f.complete]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True); res = {}
for ax, grp, col, mk in zip(axes, ("never", "ever"), (BLUE, ORANGE), ("o", "s")):
    s = f[f.smoking_group == grp]; r_, p_ = stats.pearsonr(s.SBS4, s.CD274_expr)
    lo, hi = su.bootstrap_corr(s.SBS4.values, s.CD274_expr.values, n_boot=C.N_BOOT_CI, seed=C.SEED)[1:]
    res[grp] = (r_, len(s))
    ax.scatter(s.SBS4, s.CD274_expr, s=16 if grp == "ever" else 24, color=col, marker=mk, alpha=0.55 if grp == "ever" else 0.8, lw=0)
    b = np.polyfit(s.SBS4, s.CD274_expr, 1); xs = np.linspace(0, s.SBS4.max(), 20); ax.plot(xs, np.polyval(b, xs), color=INK, lw=1.2)
    ax.set_title(f"{'Never-smokers' if grp == 'never' else 'Ever-smokers'} (n = {len(s)})", loc="left", fontsize=9.5, fontweight="bold")
    ax.text(0.03, 0.04, f"Pearson r = {r_:.2f}\n(95% CI {lo:.2f} to {hi:.2f})", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_xlabel("SBS4 weight (tobacco signature)")
axes[0].set_ylabel("CD274 expression, log2(RSEM + 1)")
z_, pz = su.fisher_z_compare(res["never"][0], res["never"][1], res["ever"][0], res["ever"][1])
fig.suptitle(f"SBS4–CD274 correlation by clinical smoking history; difference between groups: Fisher z p = {pz:.2f}", x=0.01, ha="left", fontsize=9.6, fontweight="bold", y=1.02)
save(fig, "fig5_sbs4_cd274")
