"""
16_extra_figures.py - the two figures the rebuild did not yet draw: paper Figure 1B (signature class by subgroup) and paper Figure 3 (WNT vs IFN-gamma quadrants).
Run:  python 16_extra_figures.py        Needs step 04 done (results/tcga_features.csv).
Writes: results/figures/fig_sigclass_by_subgroup.(png|pdf)     stacked bars, n above each bar
        results/figures/fig_wnt_ifn_quadrants_7gene.(png|pdf)  PRIMARY (the locked 7-gene WNT score)
        results/figures/fig_wnt_ifn_quadrants_8gene.(png|pdf)  sensitivity (the original 8-gene WNT score)
        results/extra_figure_stats.csv                         every count printed on the figures
Choices: z-scores are taken across the 487 model-cohort tumours; quadrants are cut at z = 0 (the cohort mean), as in the Methods.
   Subgroups use clinical smoking history (never n = 66, ever n = 407 among the 487) and EGFR status (mutant n = 61).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

BLUE, ORANGE, GREY, TEAL, INK, MUTED = "#2a78d6", "#eb6834", "#9a9893", "#1f9d8a", "#1a1a19", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42})
OUT = C.RESULTS / "figures"; OUT.mkdir(exist_ok=True)
def save(fig, name):
    fig.savefig(OUT / f"{name}.png"); fig.savefig(OUT / f"{name}.pdf"); plt.close(fig)

f = pd.read_csv(C.RESULTS / "tcga_features.csv"); f = f[f.complete].copy()
assert len(f) == 487, len(f)
stats_rows = []

# ---------- Figure 1B: signature class by subgroup ----------
groups = [("All patients", f), ("Never-smokers", f[f.smoking_group == "never"]), ("Ever-smokers", f[f.smoking_group == "ever"]),
          ("EGFR-mutant", f[f.EGFR_mut == 1]), ("EGFR wild-type", f[f.EGFR_mut == 0])]
classes = [("SBS1/5-dominant", "SBS1/5 (aging)", TEAL), ("SBS4-dominant", "SBS4 (tobacco)", ORANGE), ("Other", "Other", GREY)]
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for i, (name, g) in enumerate(groups):
    bottom = 0
    for key, lab, col in classes:
        n = int((g.sbs_class == key).sum()); pct = 100 * n / len(g)
        ax.bar(i, pct, bottom=bottom, color=col, width=0.62, label=lab if i == 0 else None)
        if pct >= 6: ax.text(i, bottom + pct / 2, f"{pct:.0f}%", ha="center", va="center", fontsize=8, color="white" if col != GREY else INK)
        bottom += pct; stats_rows.append(("sigclass", name, key, n, len(g), round(pct, 1)))
    ax.text(i, 102, f"n = {len(g)}", ha="center", fontsize=8, color=MUTED)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8.5); ax.set_ylim(0, 110)
ax.set_ylabel("Share of tumours (%)"); ax.set_title("Mutational signature class by subgroup (TCGA-LUAD)", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
save(fig, "fig_sigclass_by_subgroup")

# ---------- Figure 3: WNT vs IFN-gamma quadrants ----------
def quad(wnt_col, name):
    z = lambda s: (s - s.mean()) / s.std(ddof=0)
    d = f.copy(); d["zI"], d["zW"] = z(d.IFNG_score), z(d[wnt_col])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    wt, mut = d[d.EGFR_mut == 0], d[d.EGFR_mut == 1]
    size = lambda s: 8 + 7 * (s.CD274_expr - d.CD274_expr.min())
    ax.scatter(wt.zI, wt.zW, s=size(wt), color=GREY, alpha=0.45, lw=0, label=f"EGFR wild-type (n = {len(wt)})")
    ax.scatter(mut.zI, mut.zW, s=size(mut), color=ORANGE, alpha=0.85, lw=0.4, edgecolor="white", label=f"EGFR-mutant (n = {len(mut)})")
    ax.axhline(0, color=INK, lw=0.8, ls=(0, (4, 3))); ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
    lim = ax.get_xlim(), ax.get_ylim()
    labs = {("hi", "lo"): "Inflamed", ("lo", "hi"): "Excluded", ("hi", "hi"): "Mixed", ("lo", "lo"): "Desert"}
    pos = {("hi", "lo"): (0.98, 0.03, "right", "bottom"), ("lo", "hi"): (0.02, 0.97, "left", "top"),
           ("hi", "hi"): (0.98, 0.97, "right", "top"), ("lo", "lo"): (0.02, 0.03, "left", "bottom")}
    for (i, w), lab in labs.items():
        selI = d.zI > 0 if i == "hi" else d.zI <= 0; selW = d.zW > 0 if w == "hi" else d.zW <= 0
        nm = int(((mut.zI > 0) == (i == "hi")).__and__((mut.zW > 0) == (w == "hi")).sum()); n_all = int((selI & selW).sum())
        x, y, ha, va = pos[(i, w)]
        ax.text(x, y, f"{lab}\nEGFR-mutant {nm}/{len(mut)} ({100*nm/len(mut):.1f}%)\nall {n_all}/{len(d)}", transform=ax.transAxes, ha=ha, va=va, fontsize=7.8, color=MUTED)
        stats_rows.append((f"quadrant_{name}", lab, "EGFR-mutant", nm, len(mut), round(100 * nm / len(mut), 1)))
    wn = (mut.zW > 0).mean() * 100; ww = (wt.zW > 0).mean() * 100
    stats_rows.append((f"wnt_high_{name}", "EGFR-mutant vs wild-type", "", round(wn, 1), round(ww, 1), ""))
    ax.set_xlabel("IFN-γ inflammation score (z)"); ax.set_ylabel(f"WNT exclusion score, {name} (z)")
    ax.set_title(f"WNT vs IFN-γ phenotype, {name} WNT score (TCGA-LUAD, n = {len(d)})", loc="left", fontsize=9.6, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, markerscale=0.6)
    ax.text(0.5, -0.30, "Point size = CD274 log2 expression. Cut at z = 0 (cohort mean).", transform=ax.transAxes, ha="center", fontsize=7.5, color=MUTED)
    save(fig, f"fig_wnt_ifn_quadrants_{name}")
quad("WNT_score_7", "7gene"); quad("WNT_score_8", "8gene")

pd.DataFrame(stats_rows, columns=["figure", "group_or_label", "class", "n_or_pct_a", "n_total_or_pct_b", "pct"]).to_csv(C.RESULTS / "extra_figure_stats.csv", index=False)
print("wrote 3 figure sets and results/extra_figure_stats.csv")
