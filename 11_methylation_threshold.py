"""
11_methylation_threshold.py - is a mean-beta threshold of 0.30 defensible? (reviewer Must-fix 3 / Minor 'frozen dataset')
Run: python 11_methylation_threshold.py     Needs step 04.
Writes: results/methylation_threshold_sweep.csv, results/methylation_report.txt, results/figures/fig6_methylation_expression.(png|pdf)
The threshold in the paper was stated as 'based on prior evidence' without a citation.  Here it is examined with the data only
(expression is the biological readout; SURVIVAL is not used, so nothing here is tuned to the outcome).
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C


class GaussianMixture:
    """Minimal 1-D Gaussian mixture (EM, several random starts, best log-likelihood kept).
    Written here so the script does not need scikit-learn (whose import fails when pyarrow is broken)."""
    def __init__(self, k, random_state=0, n_init=5, max_iter=500, tol=1e-8):
        self.k, self.rs, self.n_init, self.max_iter, self.tol = k, random_state, n_init, max_iter, tol
    @staticmethod
    def _logpdf(x, mu, var):
        return -0.5 * (np.log(2 * np.pi * var) + (x[:, None] - mu[None, :]) ** 2 / var[None, :])
    def _estep(self, x, w, mu, var):
        lp = np.log(w)[None, :] + self._logpdf(x, mu, var)
        mx = lp.max(1, keepdims=True); ll = mx[:, 0] + np.log(np.exp(lp - mx).sum(1))
        return np.exp(lp - ll[:, None]), ll.sum()
    def fit(self, X):
        x = np.asarray(X, float).ravel(); n = len(x); rng = np.random.default_rng(self.rs)
        best = None; floor = 1e-6 * x.var() + 1e-9
        for _ in range(self.n_init):
            mu = np.sort(rng.choice(x, self.k, replace=False)) if self.k > 1 else np.array([x.mean()])
            var = np.full(self.k, x.var()); w = np.full(self.k, 1.0 / self.k); old = -np.inf
            for _ in range(self.max_iter):
                r, ll = self._estep(x, w, mu, var)
                nk = r.sum(0) + 1e-12; w = nk / n; mu = (r * x[:, None]).sum(0) / nk
                var = np.maximum((r * (x[:, None] - mu[None, :]) ** 2).sum(0) / nk, floor)
                if abs(ll - old) < self.tol * max(1.0, abs(ll)): break
                old = ll
            _, ll = self._estep(x, w, mu, var)
            if best is None or ll > best[0]: best = (ll, w, mu, var)
        self.ll_, self.weights_, self.means_, self.var_ = best
        self.means_ = self.means_.reshape(-1, 1); self.n_ = n
        return self
    def bic(self, X):
        p = 3 * self.k - 1
        return -2 * self.ll_ + p * np.log(self.n_)
    def predict_proba(self, X):
        x = np.asarray(X, float).ravel()
        return self._estep(x, self.weights_, self.means_.ravel(), self.var_)[0]

R = C.RESULTS; (R / "figures").mkdir(exist_ok=True)
f = pd.read_csv(R / "tcga_features.csv"); d = f[f.complete].copy()
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)
m, ex = d.CD274_meth.values, d.CD274_expr.values
say(f"CD274 mean beta (cg02823866 + cg19724470), n = {len(d)}: mean {m.mean():.3f}, median {np.median(m):.3f}, IQR {np.percentile(m,25):.3f}-{np.percentile(m,75):.3f}, "
    f"5th-95th pct {np.percentile(m,5):.3f}-{np.percentile(m,95):.3f}, min {m.min():.3f}, max {m.max():.3f}")
say(f"Spearman(beta, CD274 expression) = {stats.spearmanr(m, ex)[0]:.2f}  (probes separately: see results/cd274_methylation_step01.csv)")
rows = []
ifn_med = d.IFNG_score.median()
for th in np.arange(0.15, 0.51, 0.05):
    h = m > th
    if h.sum() < 3: continue
    rows.append(dict(threshold=round(th, 2), n_hyper=int(h.sum()), pct=100 * h.mean(), expr_hyper=ex[h].mean(), expr_rest=ex[~h].mean(),
                     diff=ex[h].mean() - ex[~h].mean(), mannwhitney_p=stats.mannwhitneyu(ex[h], ex[~h]).pvalue,
                     pct_hyper_IFN_at_or_below_median=100 * (d.IFNG_score.values[h] <= ifn_med).mean()))
sw = pd.DataFrame(rows); sw.to_csv(R / "methylation_threshold_sweep.csv", index=False)
say("\nSweep of the hypermethylation threshold (expression gap shown only as a descriptive check):"); say(sw.assign(mannwhitney_p=sw.mannwhitney_p.map(lambda v: f"{v:.1e}")).round(3).to_string(index=False))
X = m.reshape(-1, 1); bic = {}; gms = {}
for k in (1, 2, 3):
    gms[k] = GaussianMixture(k, random_state=C.SEED, n_init=5).fit(X); bic[k] = gms[k].bic(X)
say(f"\nGaussian mixture on the mean beta: BIC for 1/2/3 components = {bic[1]:.0f} / {bic[2]:.0f} / {bic[3]:.0f} (lower is better)")
g2 = gms[2]; order = np.argsort(g2.means_.ravel())
say(f"2-component fit: means {g2.means_.ravel()[order].round(3)}, weights {g2.weights_[order].round(3)}")
grid = np.linspace(0.05, 0.6, 1101).reshape(-1, 1); post = g2.predict_proba(grid)[:, order[1]]
cross = grid.ravel()[np.argmin(np.abs(post - 0.5))]
say(f"posterior of the high-methylation component crosses 0.5 at beta = {cross:.3f}")
below = (m > C.METH_BETA_THRESHOLD)
say(f"\nAt the paper's 0.30: {int(below.sum())} tumours ({100*below.mean():.1f}%).  Mann-Whitney p for CD274 expression = {stats.mannwhitneyu(ex[below], ex[~below]).pvalue:.1e}; "
    f"{int((d.IFNG_score.values[below] <= ifn_med).sum())} of {int(below.sum())} sit at or below the median IFN-g score.")
say("Use: report the descriptive statistics above (median, IQR), state that 0.30 was chosen a priori, cite a source if one exists, "
    "and show the sweep so a reader can see the conclusion does not hinge on the exact cut.")
open(R / "methylation_report.txt", "w").write("\n".join(log))

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#6b6a66", "#1a1a19", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.4, 4.2))
terc = pd.qcut(d.IFNG_score, 3, labels=["IFN-γ low", "IFN-γ mid", "IFN-γ high"])
for lab, col, mk in (("IFN-γ low", ORANGE, "s"), ("IFN-γ mid", GREY, "^"), ("IFN-γ high", BLUE, "o")):
    s = d[terc == lab]; ax.scatter(s.CD274_meth, s.CD274_expr, s=14, color=col, marker=mk, alpha=0.6, lw=0, label=lab)
ax.axvline(C.METH_BETA_THRESHOLD, color=INK, lw=1, ls=(0, (4, 3))); ax.axhline(np.percentile(ex, 25), color=MUTED, lw=0.9, ls=(0, (1, 2)))
ax.text(C.METH_BETA_THRESHOLD + 0.005, 1.2, f"β = {C.METH_BETA_THRESHOLD}\n(n = {int(below.sum())} above)", fontsize=8, va="bottom", color=MUTED)
ax.set_xlabel("CD274 promoter methylation, mean β of cg02823866 and cg19724470"); ax.set_ylabel("CD274 expression, log2(RSEM + 1)")
ax.set_title(f"CD274 methylation vs expression (n = {len(d)}; Spearman ρ = {stats.spearmanr(m, ex)[0]:.2f})", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper right", fontsize=8, markerscale=1.3)
for ext in ("png", "pdf"): fig.savefig(R / "figures" / f"fig6_methylation_expression.{ext}")
print("saved results/figures/fig6_methylation_expression.png")
