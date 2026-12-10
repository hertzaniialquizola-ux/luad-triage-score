"""
survutils.py  -  survival-analysis helpers for the NHSJS revision.

Everything here uses only numpy / pandas / scipy so that it can be tested anywhere.
tests/crosscheck_lifelines.py compares these functions with lifelines on your own machine.

CONVENTION (fixed once, used everywhere)
----------------------------------------
"risk" = a number where HIGHER means HIGHER predicted hazard (worse survival).
 * Harrell's C is computed from risk with that sign.
 * For CD274 the risk is raw log2 expression (higher expression = higher risk).
 * For the Triage Score the risk is the Cox linear predictor (WNT +, HLA -).
Under this convention C < 0.5 means "higher value goes with LONGER survival".
"""
import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- C-index
def harrell_c(time, event, risk):
    """Harrell's concordance index. risk: higher = worse survival. NaN if no comparable pairs.

    A pair (i, j) is comparable if i had an event and t_i < t_j, or t_i == t_j with i an
    event and j censored. Tied risks count 0.5. Pairs tied in time with two events are skipped.
    """
    t = np.asarray(time, float); e = np.asarray(event).astype(int); r = np.asarray(risk, float)
    ti, tj = t[:, None], t[None, :]
    comp = (e[:, None] == 1) & ((ti < tj) | ((ti == tj) & (e[None, :] == 0)))
    n = comp.sum()
    if n == 0:
        return np.nan
    ri, rj = r[:, None], r[None, :]
    return ((comp & (ri > rj)).sum() + 0.5 * (comp & (ri == rj)).sum()) / n


def bootstrap_c(time, event, risk, n_boot=1000, seed=0):
    """Return (C, lo, hi): point estimate and percentile 95% bootstrap CI."""
    t = np.asarray(time, float); e = np.asarray(event).astype(int); r = np.asarray(risk, float)
    rng = np.random.default_rng(seed); n = len(t); vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = harrell_c(t[idx], e[idx], r[idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return harrell_c(t, e, r), lo, hi


def paired_delta_c(time, event, risk_a, risk_b, n_boot=1000, seed=0):
    """C(a) - C(b) on the SAME patients, with a paired bootstrap CI and two-sided p.

    Returns dict(c_a, c_b, delta, lo, hi, p).
    """
    t = np.asarray(time, float); e = np.asarray(event).astype(int)
    a = np.asarray(risk_a, float); b = np.asarray(risk_b, float)
    rng = np.random.default_rng(seed); n = len(t); d = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        d[k] = harrell_c(t[idx], e[idx], a[idx]) - harrell_c(t[idx], e[idx], b[idx])
    ca, cb = harrell_c(t, e, a), harrell_c(t, e, b)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0)))
    return dict(c_a=ca, c_b=cb, delta=ca - cb, lo=lo, hi=hi, p=max(p, 1.0 / n_boot))


def optimism_corrected_c(fit_fn, X, time, event, n_boot=200, seed=0):
    """Harrell bootstrap optimism correction of the C-index.

    fit_fn(X, time, event) must run the WHOLE modelling pipeline (standardise, choose penalty
    by cross-validation, fit) and return a function predict(Xnew) -> risk.
    Returns dict(apparent, optimism, corrected, optimism_draws).
    """
    X = np.asarray(X, float); t = np.asarray(time, float); e = np.asarray(event).astype(int)
    full = fit_fn(X, t, e)
    apparent = harrell_c(t, e, full(X))
    rng = np.random.default_rng(seed); n = len(t); opt = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 5:
            continue
        m = fit_fn(X[idx], t[idx], e[idx])
        opt.append(harrell_c(t[idx], e[idx], m(X[idx])) - harrell_c(t, e, m(X)))
    opt = np.array(opt)
    return dict(apparent=apparent, optimism=float(np.nanmean(opt)),
                corrected=apparent - float(np.nanmean(opt)), optimism_draws=opt)


# ----------------------------------------------------------------------------- Kaplan-Meier
def kaplan_meier(time, event, alpha=0.05):
    """Kaplan-Meier table with log-log (Greenwood) confidence limits."""
    t = np.asarray(time, float); e = np.asarray(event).astype(int)
    u = np.unique(t)
    n_risk = np.array([(t >= x).sum() for x in u])
    d = np.array([((t == x) & (e == 1)).sum() for x in u])
    s = np.cumprod(1.0 - d / n_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(np.where(n_risk > d, d / (n_risk * (n_risk - d)), np.nan))
        se_ll = np.sqrt(gw) / np.abs(np.log(s))
    z = stats.norm.ppf(1 - alpha / 2)
    with np.errstate(invalid="ignore", over="ignore"):
        lower = s ** np.exp(z * se_ll); upper = s ** np.exp(-z * se_ll)
    lower = np.where(s == 1, 1.0, lower); upper = np.where(s == 1, 1.0, upper)
    return pd.DataFrame(dict(time=u, n_risk=n_risk, n_event=d, surv=s, lower=lower, upper=upper))


def km_median(time, event):
    """(median, ci_lo, ci_hi) of KM survival in time units; NaN where not reached (never report such a value as a number)."""
    km = kaplan_meier(time, event)
    def first(col):
        hit = km.loc[km[col] <= 0.5, "time"]
        return float(hit.iloc[0]) if len(hit) else np.nan
    return first("surv"), first("lower"), first("upper")


def median_followup(time, event):
    """Median follow-up by the reverse Kaplan-Meier method (event indicator flipped)."""
    return km_median(time, 1 - np.asarray(event).astype(int))


def survival_at(time, event, t0):
    km = kaplan_meier(time, event)
    prior = km.loc[km["time"] <= t0]
    return 1.0 if prior.empty else float(prior["surv"].iloc[-1])


def logrank(time, event, group):
    """Two-group log-rank test. Returns (chi2, p)."""
    t = np.asarray(time, float); e = np.asarray(event).astype(int); g = np.asarray(group).astype(int)
    O = Ex = V = 0.0
    for x in np.unique(t[e == 1]):
        at = t >= x; n = at.sum(); n1 = (at & (g == 1)).sum()
        d = ((t == x) & (e == 1)).sum(); d1 = ((t == x) & (e == 1) & (g == 1)).sum()
        O += d1; Ex += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = (O - Ex) ** 2 / V
    return chi2, float(stats.chi2.sf(chi2, 1))


# ----------------------------------------------------------------------------- Cox model
class CoxData:
    """Pre-computed structure for Breslow-tie Cox partial likelihood."""

    def __init__(self, X, time, event):
        self.X = np.asarray(X, float)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        self.t = np.asarray(time, float); self.e = np.asarray(event).astype(float)
        self.n, self.p = self.X.shape
        self.uniq, self.inv = np.unique(self.t, return_inverse=True)
        self.m = len(self.uniq)
        self.d = np.bincount(self.inv, weights=self.e, minlength=self.m)
        self.sumx_events = (self.X * self.e[:, None]).sum(0)

    def _rev(self, per):
        return np.cumsum(per[::-1], axis=0)[::-1]

    def parts(self, beta, hessian=False):
        eta = self.X @ beta
        c = eta.max(); w = np.exp(eta - c)
        s0 = self._rev(np.bincount(self.inv, weights=w, minlength=self.m))
        s1 = np.column_stack([self._rev(np.bincount(self.inv, weights=w * self.X[:, k], minlength=self.m))
                              for k in range(self.p)])
        loglik = float((self.e * eta).sum() - (self.d * (np.log(s0) + c)).sum())
        mean1 = s1 / s0[:, None]
        grad = self.sumx_events - (self.d[:, None] * mean1).sum(0)
        if not hessian:
            return loglik, grad
        H = np.zeros((self.p, self.p))
        for a in range(self.p):
            for b in range(a, self.p):
                s2 = self._rev(np.bincount(self.inv, weights=w * self.X[:, a] * self.X[:, b], minlength=self.m))
                H[a, b] = H[b, a] = (self.d * (s2 / s0 - mean1[:, a] * mean1[:, b])).sum()
        return loglik, grad, H          # H = observed information (positive definite)

    def nll(self, beta):
        return -self.parts(beta)[0] / self.n

    def nll_grad(self, beta):
        ll, g = self.parts(beta)
        return -ll / self.n, -g / self.n


def cox_fit(X, time, event, names=None, ridge=0.0, max_iter=60, tol=1e-10):
    """Unpenalised (or tiny-ridge) Cox PH by Newton-Raphson. Returns summary DataFrame (+ attrs loglik)."""
    cd = CoxData(X, time, event); beta = np.zeros(cd.p)
    ll, g, H = cd.parts(beta, hessian=True); ll -= 0.5 * ridge * beta @ beta
    for _ in range(max_iter):
        step = np.linalg.solve(H + ridge * np.eye(cd.p), g - ridge * beta)
        s = 1.0
        while s > 1e-8:
            nb = beta + s * step
            nll_, ng, nH = cd.parts(nb, hessian=True); nll_ -= 0.5 * ridge * nb @ nb
            if nll_ >= ll - 1e-12:
                break
            s /= 2
        converged = abs(nll_ - ll) < tol
        beta, ll, g, H = nb, nll_, ng - ridge * nb, nH
        if converged:
            break
    cov = np.linalg.inv(H + ridge * np.eye(cd.p)); se = np.sqrt(np.diag(cov))
    z = beta / se
    out = pd.DataFrame(dict(coef=beta, se=se, HR=np.exp(beta), HR_lo=np.exp(beta - 1.96 * se),
                            HR_hi=np.exp(beta + 1.96 * se), z=z, p=2 * stats.norm.sf(np.abs(z))),
                       index=names if names is not None else [f"x{k}" for k in range(cd.p)])
    out.attrs["loglik"] = ll; out.attrs["n"] = cd.n; out.attrs["events"] = int(cd.e.sum())
    return out


# ----------------------------------------------------------------------------- Cox LASSO
def _soft(z, thr):
    return np.sign(z) * np.maximum(np.abs(z) - thr, 0.0)


def cox_lasso_path(Xs, time, event, lambdas=None, n_lambda=50, ratio=1e-3, tol=1e-9, max_iter=5000):
    """LASSO-penalised Cox path (FISTA, exact zeros).

    Minimises  -loglik(beta)/n + lambda * sum|beta|   on STANDARDISED columns Xs.
    Returns (lambdas descending, betas array (n_lambda, p)).
    """
    cd = CoxData(Xs, time, event); p = cd.p; beta = np.zeros(p)
    if lambdas is None:
        g0 = cd.nll_grad(np.zeros(p))[1]
        lam_max = np.max(np.abs(g0))
        lambdas = lam_max * np.logspace(0, np.log10(ratio), n_lambda)
    lambdas = np.asarray(lambdas, float); betas = np.zeros((len(lambdas), p)); step = 1.0
    for li, lam in enumerate(lambdas):
        y = beta.copy(); tk = 1.0; prev = beta.copy()
        for it in range(max_iter):
            fy, gy = cd.nll_grad(y)
            while True:
                z = _soft(y - step * gy, step * lam)
                dz = z - y
                if cd.nll(z) <= fy + gy @ dz + (dz @ dz) / (2 * step) + 1e-14:
                    break
                step *= 0.5
            tk1 = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            y = z + ((tk - 1) / tk1) * (z - prev)
            if np.max(np.abs(z - prev)) < tol:
                prev = z; break
            prev, tk = z, tk1
            step *= 1.1
        beta = prev; betas[li] = beta
    return lambdas, betas


def _stratified_folds(event, n_folds, rng):
    e = np.asarray(event).astype(int); fold = np.empty(len(e), int)
    for val in (0, 1):
        idx = np.where(e == val)[0]; rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


class CoxLassoFit:
    def __init__(self, names, mu, sd, lam, beta_std, cv=None):
        self.names, self.mu, self.sd, self.lam, self.beta_std, self.cv = names, mu, sd, lam, beta_std, cv

    @property
    def coef_table(self):
        return pd.DataFrame(dict(coef_standardised=self.beta_std,
                                 coef_per_raw_unit=self.beta_std / self.sd,
                                 retained=self.beta_std != 0), index=self.names)

    def risk(self, X):
        return ((np.asarray(X, float) - self.mu) / self.sd) @ self.beta_std


def fit_cox_lasso_cv(X, time, event, names=None, n_folds=10, n_lambda=50, ratio=1e-3,
                     rule="min", seed=0, tol=1e-9):
    """Choose lambda by n_folds-fold CV on out-of-fold Harrell C, then refit on all data.

    Standardisation is learned INSIDE each training fold (no leakage).
    rule = "min"  : lambda with the highest mean CV C (ties -> sparsest)
           "1se"  : largest lambda within one SE of the best.
    """
    X = np.asarray(X, float); t = np.asarray(time, float); e = np.asarray(event).astype(int)
    p = X.shape[1]; names = list(names) if names is not None else [f"x{k}" for k in range(p)]
    mu, sd = X.mean(0), X.std(0, ddof=0); sd[sd == 0] = 1.0
    lam_grid, _ = cox_lasso_path((X - mu) / sd, t, e, n_lambda=n_lambda, ratio=ratio, max_iter=1)  # grid only
    rng = np.random.default_rng(seed); fold = _stratified_folds(e, n_folds, rng)
    cvC = np.full((n_folds, len(lam_grid)), np.nan)
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        m_k, s_k = X[tr].mean(0), X[tr].std(0, ddof=0); s_k[s_k == 0] = 1.0
        _, B = cox_lasso_path((X[tr] - m_k) / s_k, t[tr], e[tr], lambdas=lam_grid, tol=tol)
        R = ((X[te] - m_k) / s_k) @ B.T
        for li in range(len(lam_grid)):
            cvC[k, li] = harrell_c(t[te], e[te], R[:, li])
    mean_c = np.nanmean(cvC, 0); se_c = np.nanstd(cvC, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(cvC), 0))
    best = np.nanmax(mean_c)
    if rule == "min":
        ok = np.where(mean_c >= best - 1e-12)[0]
    else:
        i_best = int(np.nanargmax(mean_c)); ok = np.where(mean_c >= best - se_c[i_best])[0]
    li = int(ok.min())                         # lam_grid is descending -> smallest index = largest lambda
    _, Bfull = cox_lasso_path((X - mu) / sd, t, e, lambdas=lam_grid, tol=tol)
    cvtab = pd.DataFrame(dict(lambda_=lam_grid, mean_cv_c=mean_c, se_cv_c=se_c,
                              n_nonzero=(Bfull != 0).sum(1)))
    return CoxLassoFit(names, mu, sd, lam_grid[li], Bfull[li], cv=cvtab)


def make_lasso_pipeline(names=None, **kw):
    """Adapter for optimism_corrected_c: returns fit_fn(X,t,e) -> predict(X)."""
    def fit_fn(X, t, e):
        f = fit_cox_lasso_cv(X, t, e, names=names, **kw)
        return f.risk
    return fit_fn


# ----------------------------------------------------------------------------- misc
def fisher_z_compare(r1, n1, r2, n2):
    """Two-sided test that two independent Pearson correlations differ. Returns (z, p)."""
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def bootstrap_corr(x, y, n_boot=1000, seed=0):
    x = np.asarray(x, float); y = np.asarray(y, float); rng = np.random.default_rng(seed); n = len(x)
    vals = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return float(np.corrcoef(x, y)[0, 1]), *np.percentile(vals, [2.5, 97.5])
