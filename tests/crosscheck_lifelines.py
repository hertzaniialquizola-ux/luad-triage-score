"""Run on YOUR machine (needs lifelines):  python tests/crosscheck_lifelines.py
Confirms that survutils.py gives the same numbers as lifelines, which your Methods cite."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, __file__.rsplit("/tests", 1)[0] + "/src")
import survutils as su
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index, median_survival_times
from lifelines.statistics import logrank_test

r = np.random.default_rng(0); n = 400
X = r.normal(size=(n, 3)); T = r.exponential(1 / (0.05 * np.exp(X @ [.6, -.4, 0]))); Cn = r.exponential(30, n)
t, e = np.minimum(T, Cn), (T <= Cn).astype(int)

# C-index: lifelines expects "higher = longer survival", so pass the NEGATIVE of risk
assert abs(concordance_index(t, -X[:, 0], e) - su.harrell_c(t, e, X[:, 0])) < 1e-12; print("C-index matches")
kmf = KaplanMeierFitter().fit(t, e)
assert abs(kmf.median_survival_time_ - su.km_median(t, e)[0]) < 1e-9; print("KM median matches")
ci = median_survival_times(kmf.confidence_interval_)
print("median CI  lifelines:", ci.values.ravel(), "  ours:", su.km_median(t, e)[1:])
g = (X[:, 0] > 0).astype(int)
lr = logrank_test(t[g == 0], t[g == 1], e[g == 0], e[g == 1])
assert abs(lr.test_statistic - su.logrank(t, e, g)[0]) < 1e-6; print("log-rank matches")
df = pd.DataFrame(X, columns=list("abc")).assign(T=t, E=e)
cph = CoxPHFitter().fit(df, "T", "E")
ours = su.cox_fit(X, t, e)
assert np.allclose(cph.params_.values, ours.coef.values, atol=1e-5); print("Cox coefficients match")
print("ALL CROSS-CHECKS PASSED")
