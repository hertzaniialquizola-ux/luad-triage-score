"""
pipeline.py - the WHOLE Triage-Score modelling pipeline as worker functions, so that bootstrap / nested-CV runs can be
spread over CPU cores.  Every task derives its random numbers from (base_seed + task number), so results are identical
no matter how many cores are used.
"""
import numpy as np
import survutils as su

_G = {}


def init(X, t, e, names, kw, base_seed, outer_fold=None):
    _G.update(X=np.asarray(X, float), t=np.asarray(t, float), e=np.asarray(e).astype(int), names=list(names),
              kw=dict(kw), seed=int(base_seed), fold=outer_fold)


def boot_task(b):
    """One Harrell optimism draw: refit the whole pipeline (standardise + 10-fold CV lambda + fit) on a bootstrap sample."""
    X, t, e = _G["X"], _G["t"], _G["e"]
    rng = np.random.default_rng(_G["seed"] + b); n = len(t); idx = rng.integers(0, n, n)
    if e[idx].sum() < 5:
        return None
    f = su.fit_cox_lasso_cv(X[idx], t[idx], e[idx], names=_G["names"], seed=_G["seed"] + 100000 + b, **_G["kw"])
    return dict(b=b, c_boot=su.harrell_c(t[idx], e[idx], f.risk(X[idx])), c_orig=su.harrell_c(t, e, f.risk(X)),
                n_sel=int((f.beta_std != 0).sum()), sel=(f.beta_std != 0).astype(int).tolist())


def nested_task(k):
    """Outer fold k of nested cross-validation: whole pipeline on the training part, C on the untouched held-out part."""
    X, t, e, fold = _G["X"], _G["t"], _G["e"], _G["fold"]
    tr, te = fold != k, fold == k
    f = su.fit_cox_lasso_cv(X[tr], t[tr], e[tr], names=_G["names"], seed=_G["seed"] + 200000 + k, **_G["kw"])
    return dict(fold=k, n_test=int(te.sum()), events_test=int(e[te].sum()),
                c_triage=su.harrell_c(t[te], e[te], f.risk(X[te])), sel=(f.beta_std != 0).astype(int).tolist())


def stability_task(s):
    """Same data, a different random split into CV folds: does the selected set change?"""
    X, t, e = _G["X"], _G["t"], _G["e"]
    f = su.fit_cox_lasso_cv(X, t, e, names=_G["names"], seed=_G["seed"] + 300000 + s, **_G["kw"])
    return dict(s=s, lam=float(f.lam), sel=(f.beta_std != 0).astype(int).tolist(),
                coef=f.beta_std.tolist(), apparent_c=su.harrell_c(t, e, f.risk(X)))


def generic_fit(job):
    """Fit one Cox-LASSO variant: job = dict(name, X, t, e, names, kw, seed). Used by 12_sensitivity.py."""
    f = su.fit_cox_lasso_cv(job["X"], job["t"], job["e"], names=job["names"], seed=job["seed"], **job["kw"])
    risk = f.risk(job["X"]); i = int(np.argmin(np.abs(f.cv.lambda_.values - f.lam)))
    return dict(name=job["name"], n=len(job["t"]), deaths=int(job["e"].sum()), lam=float(f.lam), cv_c=float(f.cv.mean_cv_c[i]),
                coef=f.beta_std.tolist(), names=job["names"], apparent_c=su.harrell_c(job["t"], job["e"], risk))
