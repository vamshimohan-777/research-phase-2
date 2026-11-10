"""The gene-level model of rescue (analysis plan v10, section 3.5).

Each row is one gene of one experiment, carrying its log-likelihood over the
rescue-fraction grid (rescue_lik.RHO). The model predicts the gene's rescue
fraction as rho = rho0_e + f(z_g, w_e): rho0_e is the experiment's own
common-rho estimate and f a LightGBM ensemble of gene properties z (groups
G1-G7) and experiment features w (G8). It is fitted by boosting on the
penalised negative log-likelihood

    -sum_g log L_g(rho_g) + (lambda / 2) sum_g f_g^2,   lambda = 0.1,

with the gradient and Hessian of log L taken from a Catmull-Rom cubic
interpolation of the tabulated values and the Hessian floored at lambda.
SHAP values explain f, the deviation of a gene from its experiment's overall
rescue.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rescue_lik import RHO

LAMBDA = 0.1
STEP = float(RHO[1] - RHO[0])
LO, HI = float(RHO[0]), float(RHO[-1])


def interp(logL, rho):
    """Value, first and second derivative of each row's log-likelihood at
    rho (Catmull-Rom through the four surrounding grid points)."""
    n, K = logL.shape
    r = np.clip(rho, LO, HI - 1e-9)
    pos = (r - LO) / STEP
    k = np.clip(np.floor(pos).astype(np.int64), 1, K - 3)
    s = pos - k
    rows = np.arange(n)
    # tables are stored in float32; the arithmetic is done in float64
    P0 = logL[rows, k - 1].astype(np.float64)
    P1 = logL[rows, k].astype(np.float64)
    P2 = logL[rows, k + 1].astype(np.float64)
    P3 = logL[rows, k + 2].astype(np.float64)
    a = 2 * P1
    b = -P0 + P2
    c = 2 * P0 - 5 * P1 + 4 * P2 - P3
    d = -P0 + 3 * P1 - 3 * P2 + P3
    val = 0.5 * (a + b * s + c * s * s + d * s ** 3)
    d1 = 0.5 * (b + 2 * c * s + 3 * d * s * s) / STEP
    d2 = 0.5 * (2 * c + 6 * d * s) / STEP ** 2
    return val, d1, d2


class Rows:
    """Rows of the model: likelihoods, offsets, features, groups.

    kind "graded" (the primary model) reads each row's tabulated
    log-likelihood over rho; kind "two" (the two-state sensitivity analysis)
    uses only a = log L(1) - log L(0), with the offset on the logit scale of
    the probability that the gene is rescued. w are training and evaluation
    weights (ones unless series are balanced)."""

    def __init__(self, logL, rho0, X, series, experiment, affected,
                 feature_names, groups, kind="graded", w=None):
        # float32 halves the memory of each fold's copies (assemble centres
        # every table on its row maximum, so float32 loses nothing to level)
        self.logL = np.ascontiguousarray(logL, dtype=np.float32)
        self.rho0 = np.asarray(rho0, float)
        self.X = np.asarray(X, np.float32)
        self.series = np.asarray(series)
        self.experiment = np.asarray(experiment)
        self.affected = np.asarray(affected, bool)
        self.feature_names = list(feature_names)
        self.groups = groups               # group name -> list of columns
        self.kind = kind
        self.w = (np.ones(len(self.rho0)) if w is None
                  else np.asarray(w, float))

    def take(self, idx):
        return Rows(self.logL[idx], self.rho0[idx], self.X[idx],
                    self.series[idx], self.experiment[idx],
                    self.affected[idx], self.feature_names, self.groups,
                    self.kind, self.w[idx])


I0 = int(np.argmin(np.abs(RHO - 0.0)))     # grid index of no rescue
I1 = int(np.argmin(np.abs(RHO - 1.0)))     # grid index of complete rescue


def two_state(logL, eta):
    """Two-state log-likelihood log((1 - p) L(0) + p L(1)) - log L(0), with
    p = expit(eta); also the posterior r and prior p of being rescued."""
    a = np.clip(logL[:, I1].astype(np.float64) -
                logL[:, I0].astype(np.float64), -60.0, 60.0)
    lp = -np.logaddexp(0.0, -eta)                # log p
    lq = -np.logaddexp(0.0, eta)                 # log (1 - p)
    ll = np.logaddexp(lq, lp + a)
    return ll, np.exp(lp + a - ll), np.exp(lp)


def loglik(rows, preds):
    """Each row's log-likelihood at the predictions (up to a row constant)."""
    if rows.kind == "two":
        return two_state(rows.logL, preds)[0]
    return interp(rows.logL, preds)[0]


class CachedInterp:
    """Catmull-Rom interpolation of each row's log-likelihood with the
    coefficients of its current grid interval kept between boosting
    iterations: predictions move little per iteration (learning rate 0.02,
    grid step 0.05), so only rows that cross a grid point are gathered
    again. The values are identical to interp()."""

    def __init__(self, logL):
        n, K = logL.shape
        self.K = K
        self.flat = np.ascontiguousarray(logL).reshape(-1)
        self.base = np.arange(n, dtype=np.int64) * K
        self.k = np.full(n, -1, np.int64)
        self.a = np.zeros(n)
        self.b = np.zeros(n)
        self.c = np.zeros(n)
        self.d = np.zeros(n)

    def _refresh(self, idx, k):
        at = self.base[idx] + k
        f = self.flat
        P0 = f[at - 1].astype(np.float64)
        P1 = f[at].astype(np.float64)
        P2 = f[at + 1].astype(np.float64)
        P3 = f[at + 2].astype(np.float64)
        self.a[idx] = 2 * P1
        self.b[idx] = -P0 + P2
        self.c[idx] = 2 * P0 - 5 * P1 + 4 * P2 - P3
        self.d[idx] = -P0 + 3 * P1 - 3 * P2 + P3
        self.k[idx] = k

    def __call__(self, rho, need_val=False, need_der=True):
        r = np.clip(rho, LO, HI - 1e-9)
        pos = (r - LO) / STEP
        k = np.clip(np.floor(pos).astype(np.int64), 1, self.K - 3)
        moved = np.nonzero(k != self.k)[0]
        if len(moved):
            self._refresh(moved, k[moved])
        s = pos - k
        val = (0.5 * (self.a + self.b * s + self.c * s * s + self.d * s ** 3)
               if need_val else None)
        if not need_der:
            return val, None, None
        d1 = 0.5 * (self.b + 2 * self.c * s + 3 * self.d * s * s) / STEP
        d2 = 0.5 * (2 * self.c + 6 * self.d * s) / STEP ** 2
        return val, d1, d2


def _objective(rows):
    cache = CachedInterp(rows.logL) if rows.kind != "two" else None

    def obj(preds, _data):
        f = preds - rows.rho0
        if rows.kind == "two":
            _, r, p = two_state(rows.logL, preds)
            grad = -(r - p) + LAMBDA * f
            hess = np.maximum(p * (1 - p) - r * (1 - r), 0.0) + LAMBDA
        else:
            _, d1, d2 = cache(preds)
            grad = -d1 + LAMBDA * f
            hess = np.maximum(-d2, 0.0) + LAMBDA
        return grad * rows.w, hess * rows.w
    return obj


def _feval(rows):
    cache = CachedInterp(rows.logL) if rows.kind != "two" else None

    def ev(preds, _data):
        if cache is None:
            v = loglik(rows, preds)
        else:
            v = cache(preds, need_val=True, need_der=False)[0]
        return ("neg_loglik", float(-(rows.w * v).sum()), False)
    return ev


def fit(train, valid, params, num_boost_round=2000, early=50, seed=0,
        columns=None):
    """Boost on train rows, stop early on valid rows; returns the booster.
    columns restricts the features used (indices into X)."""
    import lightgbm as lgb
    cols = list(range(train.X.shape[1])) if columns is None else list(columns)
    p = dict(objective=_objective(train), metric="None", verbosity=-1,
             learning_rate=0.02, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, seed=seed, num_threads=params.get("threads", 0),
             num_leaves=params["num_leaves"],
             min_data_in_leaf=params["min_data_in_leaf"],
             min_sum_hessian_in_leaf=1e-3, max_bin=63)
    dtr = lgb.Dataset(train.X[:, cols], init_score=train.rho0,
                      free_raw_data=False)
    dva = lgb.Dataset(valid.X[:, cols], init_score=valid.rho0, reference=dtr,
                      free_raw_data=False)
    # the custom metric sees the validation rows' predictions in row order
    vrows = valid

    ev_valid, ev_train = _feval(vrows), _feval(train)

    def ev(preds, data):
        if data is dva:
            return ev_valid(preds, data)
        return ev_train(preds, data)
    bst = lgb.train(p, dtr, num_boost_round=num_boost_round,
                    valid_sets=[dva], valid_names=["valid"], feval=ev,
                    callbacks=[lgb.early_stopping(early, verbose=False)])
    bst._cols = cols
    return bst


def predict(bst, rows):
    return rows.rho0 + bst.predict(rows.X[:, bst._cols],
                                   num_iteration=bst.best_iteration)


def gain(rows, rho, mask=None):
    """Held-out log-likelihood gain over the experiment offset."""
    m = rows.affected if mask is None else mask
    sub = rows.take(np.where(m)[0])
    return float((sub.w * (loglik(sub, rho[m]) -
                           loglik(sub, sub.rho0))).sum())


def series_folds(series, k, seed):
    """Grouped folds: whole series to one fold, sizes balanced by rows."""
    rng = np.random.default_rng(seed)
    s = pd.Series(series).value_counts()
    order = list(s.index)
    rng.shuffle(order)
    order = sorted(order, key=lambda u: -s[u])
    load = np.zeros(k)
    fold_of = {}
    for u in order:
        j = int(np.argmin(load))
        fold_of[u] = j
        load[j] += s[u]
    return np.array([fold_of[u] for u in series])


GRID = [dict(num_leaves=nl, min_data_in_leaf=md)
        for nl in (7, 15, 31) for md in (200, 1000)]


def choose_params(rows, idx, k_inner, seed, columns=None, threads=0):
    """Inner grouped cross-validation over series: the grid point with the
    largest held-out log-likelihood gain."""
    folds = series_folds(rows.series[idx], k_inner, seed)
    best, best_gain = None, -np.inf
    for p in GRID:
        p = dict(p, threads=threads)
        g = 0.0
        for j in range(k_inner):
            trr = rows.take(idx[folds != j])
            ter = rows.take(idx[folds == j])
            bst = fit(trr, ter, p, seed=seed, columns=columns)
            g += gain(ter, predict(bst, ter))
        if g > best_gain:
            best, best_gain = p, g
    return best


def cross_validate(rows, k, seed, params=None, columns=None, k_inner=3,
                   threads=0, return_models=False):
    """Outer grouped cross-validation over series. In each outer fold the
    hyperparameters are chosen by inner cross-validation (unless given),
    the model is fitted on the training series with one inner fold held out
    for early stopping, and predictions are made for the held-out series."""
    folds = series_folds(rows.series, k, seed)
    rho_hat = rows.rho0.copy()
    models, chosen = [], []
    for j in range(k):
        te = np.where(folds == j)[0]
        tr = np.where(folds != j)[0]
        p = params[j] if isinstance(params, list) else params
        if p is not None:
            # the caller's thread count, not the one the params were
            # chosen with (OMP_NUM_THREADS=1 makes 0 mean one thread)
            p = dict(p, threads=threads)
        if p is None:
            p = choose_params(rows, tr, k_inner, seed + j, columns, threads)
        chosen.append(p)
        # one inner fold of the training series stops the boosting; rows are
        # taken from the full table once (memory)
        inner = series_folds(rows.series[tr], max(k_inner, 2), seed + 100 + j)
        bst = fit(rows.take(tr[inner != 0]), rows.take(tr[inner == 0]), p,
                  seed=seed + j, columns=columns)
        rho_hat[te] = predict(bst, rows.take(te))
        if return_models:
            models.append((bst, te))
    out = dict(rho_hat=rho_hat, folds=folds, params=chosen,
               gain=gain(rows, rho_hat))
    if return_models:
        out["models"] = models
    return out


def permute_within(rows, columns, rng):
    """The same rows with the given feature columns permuted jointly across
    genes within each experiment."""
    X = rows.X.copy()
    for e in np.unique(rows.experiment):
        i = np.where(rows.experiment == e)[0]
        X[np.ix_(i, columns)] = X[np.ix_(rng.permutation(i), columns)]
    # the likelihoods and offsets are shared, not copied
    return Rows(rows.logL, rows.rho0, X, rows.series, rows.experiment,
                rows.affected, rows.feature_names, rows.groups, rows.kind,
                rows.w)


def shap_values(models, rows, background_n=1000, seed=0):
    """Interventional TreeSHAP of every out-of-fold affected row, from the
    model of its fold; returns (row indices, SHAP matrix over all features)."""
    import shap
    rng = np.random.default_rng(seed)
    idx_all, vals = [], []
    for bst, te in models:
        te = te[rows.affected[te]]
        if len(te) == 0:
            continue
        cols = bst._cols
        bg = rows.X[rng.choice(len(rows.rho0), min(background_n,
                                                    len(rows.rho0)),
                               replace=False)][:, cols]
        ex = shap.TreeExplainer(bst, data=bg,
                                feature_perturbation="interventional",
                                model_output="raw")
        sv = ex.shap_values(rows.X[te][:, cols], check_additivity=False)
        full = np.zeros((len(te), rows.X.shape[1]))
        full[:, cols] = sv
        idx_all.append(te)
        vals.append(full)
    return np.concatenate(idx_all), np.vstack(vals)


def group_importance(sv, rows, cols_of_group):
    return {g: float(np.mean(np.abs(sv[:, c].sum(1))))
            for g, c in cols_of_group.items()}
