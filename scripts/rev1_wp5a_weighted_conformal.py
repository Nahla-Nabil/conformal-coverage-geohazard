"""
Revision-1 WP5a (EXPLORATORY, pre-registered as such): weighted split conformal prediction under
covariate shift (Tibshirani, Barber, Candes & Ramdas 2019) as a label-free remedy.

Likelihood ratio w(x) = p_target(x) / p_source(x) estimated with a domain classifier (logistic
regression on the model's standardized input features, plus a gradient-boosting variant) trained to
separate Italy calibration points (source) from target points, using 2-fold cross-fitting over the
target points so a point's own weight never comes from a classifier that saw it. Odds are rescaled by
n_source / n_target.
For each target point x: q_hat(x) = weighted (1-alpha) quantile of {calibration scores, +inf} with
weights w(X_i) / (sum_j w(X_j) + w(x)) and w(x) / (...) on +inf. Prediction set = {y : 1 - p(y|x) <= q_hat(x)}.
Reported: pooled and low-slope coverage, landslide-class coverage, mean set size, singleton rate,
effective sample size of the weights; both harmonization schemes.
Output: results/rev1_wp5a_weighted_conformal.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, load_regions, split_italy, hybrid_regions,
                         tercile_cutpoints, assign_bin, csv_roundtrip, FEATURES, ALPHAS, RANDOM_STATE)

assert_baseline()


def model_inputs(scheme):
    it, ind, wa = load_regions() if scheme == 'per_region' else hybrid_regions()
    tr, ca, _ = split_italy(it)
    sc = StandardScaler().fit(tr[FEATURES])
    X_cal = sc.transform(ca[FEATURES])
    if scheme == 'per_region':
        X = {'Indonesia': StandardScaler().fit_transform(ind[FEATURES]),
             'Washington': StandardScaler().fit_transform(wa[FEATURES])}
    else:
        X = {'Indonesia': sc.transform(ind[FEATURES]), 'Washington': sc.transform(wa[FEATURES])}
    return X_cal, X


def crossfit_weights(X_src, X_tgt, clf_fn, rng):
    """Return (w_src [n_s], w_tgt [n_t]) with 2-fold cross-fitting over target points."""
    n_s, n_t = len(X_src), len(X_tgt)
    fold = rng.permutation(n_t) % 2
    w_t = np.empty(n_t)
    w_s = np.zeros(n_s)
    for f in (0, 1):
        trn = fold != f
        Xd = np.vstack([X_src, X_tgt[trn]])
        yd = np.r_[np.zeros(n_s), np.ones(trn.sum())]
        sw = np.r_[np.full(n_s, 0.5 / n_s), np.full(trn.sum(), 0.5 / trn.sum())]  # balance domains
        clf = clf_fn().fit(Xd, yd, sample_weight=sw * len(yd))
        p_t = np.clip(clf.predict_proba(X_tgt[~trn])[:, 1], 1e-6, 1 - 1e-6)
        p_s = np.clip(clf.predict_proba(X_src)[:, 1], 1e-6, 1 - 1e-6)
        w_t[~trn] = p_t / (1 - p_t)
        w_s += 0.5 * p_s / (1 - p_s)
    return w_s, w_t


def weighted_qhat(scores_sorted, w_sorted_cum, w_total_src, w_x, alpha):
    """Smallest score s such that (cum weight up to s) / (w_total_src + w_x) >= 1 - alpha."""
    target = (1 - alpha) * (w_total_src + w_x)
    k = np.searchsorted(w_sorted_cum, target, side='left')
    return np.where(k >= len(scores_sorted), np.inf, scores_sorted[np.minimum(k, len(scores_sorted) - 1)])


CLFS = {'logistic': lambda: LogisticRegression(max_iter=2000),
        'hgb': lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                      random_state=RANDOM_STATE)}
rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    X_cal, X_t = model_inputs(scheme)
    assert np.allclose(run['model'].predict_proba(X_cal)[:, 1], run['proba_cal'][:, 1])
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    order = np.argsort(run['scores_cal'])
    s_sorted = run['scores_cal'][order]
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        assert np.allclose(run['model'].predict_proba(X_t[ds])[:, 1], s['proba'][:, 1])
        p1 = csv_roundtrip(s['proba'][:, 1])
        p = np.column_stack([1 - p1, p1])
        y = s['y'].astype(int)
        low = assign_bin(s['slope'], c1, c2) == 'low'
        for cname, cfn in CLFS.items():
            w_s, w_t = crossfit_weights(X_cal, X_t[ds], cfn, np.random.default_rng(42))
            w_cum = np.cumsum(w_s[order])
            ess = w_s.sum() ** 2 / (w_s ** 2).sum()
            for alpha in ALPHAS:
                q = weighted_qhat(s_sorted, w_cum, w_s.sum(), w_t, alpha)
                inset = (1 - p) <= q[:, None]
                cov = inset[np.arange(len(y)), y]
                sz = inset.sum(1)
                for grp, m in (('pooled', np.ones(len(y), bool)), ('low-slope', low)):
                    rows.append(dict(scheme=scheme, region=ds, domain_classifier=cname, nominal=1 - alpha,
                                     group=grp, n=int(m.sum()), coverage=cov[m].mean(),
                                     coverage_landslide=cov[m & (y == 1)].mean(),
                                     mean_set_size=sz[m].mean(), singleton_rate=(sz[m] == 1).mean(),
                                     frac_infinite_qhat=np.isinf(q[m]).mean(), ess_calibration=ess))
        print(f'{scheme}/{ds} done')

out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp5a_weighted_conformal.csv', index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
