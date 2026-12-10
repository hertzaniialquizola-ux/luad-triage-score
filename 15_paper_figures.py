"""
15_paper_figures.py - Kaplan-Meier figures laid out like the submitted paper's Figure 4 and Figure 6, with the reviewer's requests built in.
Run:  python 15_paper_figures.py        Needs steps 05 and 06 done (results/tcga_triage_risk.csv, results/geo_patients_*.csv).
Writes: results/figures/fig4_tcga_km_triage_vs_cd274.(png|pdf)        panels A (Triage) and B (CD274), BOTH with HR + 95% CI + log-rank p
        results/figures/fig6_gse31210_km_full_vs_never.(png|pdf)      full cohort (n = 204) and never-smokers (n = 105) drawn as separate rows
        results/paper_figure_stats.csv                                every HR / CI / p / n / deaths printed on those figures
Reviewer Minor 3: Fig 4B must report the HR with 95% CI like Fig 4A; Fig 6 must separate the n = 204 analysis from the n = 105 never-smoker analysis.
Choices (state them in your own methods/caption text):
   * TCGA Triage split = the locked TCGA median cutoff (as in 05_triage_tcga.py); TCGA CD274 split = the TCGA median of log2 CD274.
   * GSE31210 splits are medians WITHIN the group drawn (all 204, or the 105 never-smokers), so each panel is internally balanced.
   * HR = high vs low group, unadjusted Cox. Never-smoker panels have 12 deaths: intervals are very wide.
"""
import sys
import numpy as np
import pandas as pd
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
TICKS = [0, 24, 48, 72, 96, 120]
stats_rows = []


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig); print("saved", OUT / f"{name}.png")


def surv_at(km, x):
    i = np.searchsorted(km.time.values, x, side="right") - 1
    return 1.0 if i < 0 else float(km.surv.values[i])


def km_panel(ax, axr, t, e, hi, title, split_text, figure, panel, low_lab="Low", high_lab="High", ylabel=True):
    """One Kaplan-Meier panel with number-at-risk strip. hi: 1 = high group. Returns the stats row."""
    t = np.asarray(t, float); e = np.asarray(e).astype(int); hi = np.asarray(hi).astype(int)
    chi2, p = su.logrank(t, e, hi)
    hr = su.cox_fit(hi.astype(float), t, e, names=["h"]).iloc[0]
    for gval, col, ls, lab in ((0, BLUE, "-", low_lab), (1, ORANGE, (0, (5, 2)), high_lab)):
        m = hi == gval; km = su.kaplan_meier(t[m], e[m])
        ax.step(np.r_[0, km.time.values], np.r_[1, km.surv.values], where="post", color=col, lw=1.8, ls=ls,
                label=f"{lab} (n = {int(m.sum())}, {int(e[m].sum())} deaths)")
        cens = m & (e == 0) & (t <= 120)
        if cens.sum():
            ax.plot(t[cens], [surv_at(km, x) for x in t[cens]], ls="none", marker="|", ms=4, color=col, alpha=0.45)
        for x in TICKS:
            axr.text(x, 0.80 - gval * 0.50, str(int((t[m] >= x).sum())), color=col, ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 120); ax.set_ylim(0, 1.02); ax.set_xticks(TICKS); plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.text(0.03, 0.33, f"HR {hr.HR:.2f} (95% CI {hr.HR_lo:.2f}–{hr.HR_hi:.2f})\nlog-rank {ptxt}\nsplit: {split_text}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=MUTED)
    ax.legend(loc="lower left", fontsize=7.4, handlelength=2.6, bbox_to_anchor=(0.0, 0.0))
    if ylabel:
        ax.set_ylabel("Overall survival probability")
    axr.set_ylim(0, 1.25); axr.set_yticks([]); axr.grid(False); axr.spines["left"].set_visible(False)
    axr.set_xlabel("Months"); axr.set_xticks(TICKS)
    if ylabel:
        axr.text(-0.07, 0.5, "No. at risk", transform=axr.transAxes, ha="right", va="center", fontsize=7.4, color=MUTED)
    stats_rows.append(dict(figure=figure, panel=panel, group=title, n=len(t), deaths=int(e.sum()), n_high=int(hi.sum()), n_low=int((1 - hi).sum()),
                           HR_high_vs_low=hr.HR, HR_lo=hr.HR_lo, HR_hi=hr.HR_hi, logrank_chi2=chi2, logrank_p=p, split=split_text))


# ================= Figure 4 layout: TCGA, Triage (A) and CD274 (B) =================
tc = pd.read_csv(C.RESULTS / "tcga_triage_risk.csv")
fig = plt.figure(figsize=(7.4, 4.8)); outer = fig.add_gridspec(1, 2, wspace=0.26)
cd_hi = (tc.CD274_expr > tc.CD274_expr.median()).astype(int).values
for j, (title, hi, how, lo_l, hi_l, panel) in enumerate([
        ("A  Triage Score (TCGA-LUAD, n = %d)" % len(tc), tc.triage_high.values, "TCGA median of Triage risk (locked)", "Lower risk", "Higher risk", "A"),
        ("B  CD274 expression (TCGA-LUAD, n = %d)" % len(tc), cd_hi, "median log2 CD274", "Low CD274", "High CD274", "B")]):
    inner = outer[0, j].subgridspec(2, 1, height_ratios=[5, 1.1], hspace=0.12)
    ax = fig.add_subplot(inner[0]); axr = fig.add_subplot(inner[1], sharex=ax)
    km_panel(ax, axr, tc.time.values, tc.event.values, hi, title, how, "Fig 4 layout", panel, lo_l, hi_l, ylabel=(j == 0))
fig.suptitle("Kaplan\u2013Meier overall survival, TCGA-LUAD (in-sample split at the median)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=1.0)
save(fig, "fig4_tcga_km_triage_vs_cd274")

# ================= Figure 6 layout: GSE31210, full cohort vs never-smokers (separate rows) =================
g = pd.read_csv(C.RESULTS / "geo_patients_GSE31210.csv", index_col=0)
assert len(g) == 204, f"expected the 204-patient primary GSE31210 cohort, got {len(g)}"
nv = g[g.smoking == "never"]
assert len(nv) == 105, f"expected 105 never-smokers, got {len(nv)}"
fig = plt.figure(figsize=(7.6, 8.8))
outer = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.26)
for r, (d, label) in enumerate(((g, "All patients"), (nv, "Never-smokers only"))):
    for j, (col, title_stub, lo_l, hi_l, how) in enumerate((("risk", "Triage Score", "Lower risk", "Higher risk", "median Triage risk in this group"),
                                                           ("CD274", "CD274 expression", "Low CD274", "High CD274", "median log2 CD274 in this group"))):
        inner = outer[r, j].subgridspec(2, 1, height_ratios=[5, 1.1], hspace=0.12)
        ax = fig.add_subplot(inner[0]); axr = fig.add_subplot(inner[1], sharex=ax)
        hi = (d[col] > d[col].median()).astype(int).values
        panel = "ABCD"[2 * r + j]
        km_panel(ax, axr, d.time.values, d.event.values, hi, f"{panel}  {title_stub}: {label.lower()} (n = {len(d)})", how,
                 "Fig 6 layout", panel, lo_l, hi_l, ylabel=(j == 0))
fig.suptitle("GSE31210 (validation): full cohort and never-smoker subgroup shown separately", x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=0.96)
save(fig, "fig6_gse31210_km_full_vs_never")

out = pd.DataFrame(stats_rows)
out.to_csv(C.RESULTS / "paper_figure_stats.csv", index=False)
print("\nStatistics printed on these figures (also saved to results/paper_figure_stats.csv):")
show = out[["figure", "panel", "group", "n", "deaths", "HR_high_vs_low", "HR_lo", "HR_hi", "logrank_p"]].copy()
for c in ("HR_high_vs_low", "HR_lo", "HR_hi"):
    show[c] = show[c].round(2)
show["logrank_p"] = show["logrank_p"].map(lambda v: f"{v:.2g}")
print(show.to_string(index=False))
