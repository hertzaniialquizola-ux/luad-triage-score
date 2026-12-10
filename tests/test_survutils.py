import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/tests", 1)[0] + "/src")
import survutils as su
from scipy import optimize

rng = np.random.default_rng(1)
def simulate(n=500, p=10, beta=None, censor=0.35, seed=1):
    r = np.random.default_rng(seed); X = r.normal(size=(n, p))
    beta = np.zeros(p) if beta is None else beta
    T = r.exponential(1 / (0.05 * np.exp(X @ beta)))
    C = r.exponential(1 / (0.05 * censor / (1 - censor)), size=n)
    return X, np.minimum(T, C), (T <= C).astype(int)

# 1. Harrell C: brute force
X, t, e = simulate(120, 3, np.array([.8, -.4, 0]))
risk = X[:, 0]
conc = comp = 0
for i in range(len(t)):
    for j in range(len(t)):
        if e[i] == 1 and (t[i] < t[j] or (t[i] == t[j] and e[j] == 0)):
            comp += 1; conc += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
assert abs(su.harrell_c(t, e, risk) - conc / comp) < 1e-12
assert abs(su.harrell_c(t, e, -risk) - (1 - su.harrell_c(t, e, risk))) < 1e-12   # direction flips C -> 1-C
print("C-index brute force OK:", round(conc / comp, 4))

# 2. KM tiny hand example: times 1,2,3,4 all events -> S=.75,.5,.25,0 ; median=2
km = su.kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1]); assert np.allclose(km.surv, [.75, .5, .25, 0])
assert su.km_median([1, 2, 3, 4], [1, 1, 1, 1])[0] == 2
# censored example: events at 1 and 3, censored at 2 and 4 -> S(1)=.75, S(3)=.75*(1-1/2)=.375
km = su.kaplan_meier([1, 2, 3, 4], [1, 0, 1, 0]); assert np.allclose(km.surv, [.75, .75, .375, .375])
assert su.km_median([1, 2, 3, 4], [1, 0, 1, 0])[0] == 3
# median NOT reached must be NaN, not a number
assert np.isnan(su.km_median([1, 2, 3, 4], [1, 0, 0, 0])[0])
print("KM OK")

# 3. median of observed times != KM median when censoring is heavy (the reviewer's Figure 4 point)
X, t, e = simulate(487, 3, np.array([.5, 0, 0]), censor=0.64, seed=7)
print(f"  heavy censoring: deaths {e.sum()}/{len(e)}, median(observed times)={np.median(t):.1f}, "
      f"KM median={su.km_median(t, e)[0]}, reverse-KM median follow-up={su.median_followup(t, e)[0]:.1f}")

m_, lo_, hi_ = su.km_median(t, e); assert (lo_ <= m_) and (np.isnan(hi_) or m_ <= hi_), (lo_, m_, hi_)  # ci order
# 4. log-rank vs permutation sanity
g = (X[:, 0] > 0).astype(int); chi2, p = su.logrank(t, e, g); assert p < 0.05
g0 = rng.integers(0, 2, len(t)); assert su.logrank(t, e, g0)[1] > 0.001
print("log-rank OK p=", p)

# 5. Cox Newton == direct optimiser; recovers coefficients
X, t, e = simulate(800, 4, np.array([.6, -.5, 0, .3]), seed=3)
fit = su.cox_fit(X, t, e)
cd = su.CoxData(X, t, e)
opt = optimize.minimize(lambda b: cd.nll_grad(b)[0], np.zeros(4), jac=lambda b: cd.nll_grad(b)[1], method="BFGS", options=dict(gtol=1e-10))
assert np.allclose(fit.coef.values, opt.x, atol=1e-5), (fit.coef.values, opt.x)
assert np.all(np.abs(fit.coef.values - np.array([.6, -.5, 0, .3])) < 3 * fit.se.values)
# gradient check
b0 = np.array([.1, -.2, .3, 0.]); eps = 1e-6
num = np.array([(cd.nll(b0 + eps * np.eye(4)[k]) - cd.nll(b0 - eps * np.eye(4)[k])) / (2 * eps) for k in range(4)])
assert np.allclose(num, cd.nll_grad(b0)[1], atol=1e-6)
print("Cox Newton / gradient OK:", fit.coef.round(3).values)

# 6. LASSO: lambda ~0 -> unpenalised; large lambda -> all zero; sparsity along path; recovers support
Xs = (X - X.mean(0)) / X.std(0)
lam, B = su.cox_lasso_path(Xs, t, e, n_lambda=40, ratio=1e-4)
assert np.all(B[0] == 0)
unp = su.cox_fit(Xs, t, e).coef.values
assert np.allclose(B[-1], unp, atol=2e-3), (B[-1], unp)
nz = (B != 0).sum(1); assert np.all(np.diff(nz) >= -1)   # (almost) monotone growth
print("LASSO path OK, nonzeros along path:", nz[::6])

# 7. CV LASSO picks the true two features in an easy problem with 10 candidates; exact zeros
X, t, e = simulate(600, 10, np.array([.6, -.5] + [0] * 8), seed=11)
f = su.fit_cox_lasso_cv(X, t, e, names=[f"f{k}" for k in range(10)], n_folds=10, seed=0)
print(f.coef_table.round(3).T.to_string())
assert f.coef_table.retained[:2].all() and (f.beta_std[2:] == 0).sum() >= 5
# 8. optimism correction: with noise-only predictors apparent C > corrected C ~ 0.5
Xn, tn, en = simulate(250, 10, np.zeros(10), seed=5)
res = su.optimism_corrected_c(su.make_lasso_pipeline(n_folds=5, n_lambda=25), Xn, tn, en, n_boot=15, seed=0)
print(f"noise-only data: apparent={res['apparent']:.3f} optimism={res['optimism']:.3f} corrected={res['corrected']:.3f}")
# 9. paired delta C, bootstrap ci
Xp, tp, ep = simulate(500, 2, np.array([.7, 0]), seed=9)
d = su.paired_delta_c(tp, ep, Xp[:, 0], Xp[:, 1], n_boot=300); assert d["delta"] > 0 and d["lo"] > 0
print("delta C OK:", {k: round(v, 3) for k, v in d.items()})
print("ALL TESTS PASSED")
