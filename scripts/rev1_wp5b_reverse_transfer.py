"""
Revision-1 WP5b (EXPLORATORY): reverse transfer. Train and calibrate on Washington (70/15/15 split,
stratified, random_state=42, same RF and LAC procedure), evaluate on Washington test (in-distribution),
Italy (all 7,360 slope units) and Indonesia. Mondrian slope terciles from the Washington calibration
set. Two harmonization schemes, mirroring the main analysis with Washington as source:
  per_region : each evaluation region standardized with its own scaler
  source-units (hybrid) : slope/aspect on the Washington-train scale; curvature standardized within
                          each region and mapped onto Washington's curvature scale
Question: are the failure signatures tied to the specific source (Italy), or do low-slope landslide
failures reappear when the source changes?
Output: results/rev1_wp5b_reverse_transfer.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from rev1_common import (load_regions, default_model, conformal_qhat, proba_true, tercile_cutpoints,
                         assign_bin, bootstrap_ci, FEATURES, TARGET, ALPHAS, RANDOM_STATE)

it, ind, wa = load_regions()
w_tr, w_rem = train_test_split(wa, test_size=0.30, stratify=wa[TARGET], random_state=RANDOM_STATE)
w_cal, w_te = train_test_split(w_rem, test_size=0.50, stratify=w_rem[TARGET], random_state=RANDOM_STATE)
sc = StandardScaler().fit(w_tr[FEATURES])
model = default_model().fit(sc.transform(w_tr[FEATURES]), w_tr[TARGET].values)
p_cal = model.predict_proba(sc.transform(w_cal[FEATURES]))
scores = 1 - proba_true(p_cal, w_cal[TARGET].values)
cal_slope = w_cal['slope'].values
c1, c2 = tercile_cutpoints(cal_slope)
cal_bin = assign_bin(cal_slope, c1, c2)
print(f'Washington-calibration slope terciles: {c1:.2f}, {c2:.2f} deg')
mu, sd = w_tr['curvature'].mean(), w_tr['curvature'].std(ddof=0)


def map_curv(d):
    d = d.copy()
    z = (d['curvature'] - d['curvature'].mean()) / d['curvature'].std(ddof=0)
    d['curvature'] = z * sd + mu
    return d


rows = []
for scheme in ('per_region', 'source-units'):
    sets = {'Washington test': (w_te, sc.transform(w_te[FEATURES]))}
    for name, d in (('Italy', it), ('Indonesia', ind)):
        X = StandardScaler().fit_transform(d[FEATURES]) if scheme == 'per_region' else sc.transform(map_curv(d)[FEATURES])
        sets[name] = (d, X)
    for name, (d, X) in sets.items():
        p = model.predict_proba(X)
        y = d[TARGET].values
        pt = proba_true(p, y)
        b = assign_bin(d['slope'].values, c1, c2)
        auc = roc_auc_score(y, p[:, 1])
        for alpha in ALPHAS:
            q = conformal_qhat(scores, alpha)
            cov = pt >= 1 - q
            rec = dict(scheme=scheme, eval_set=name, nominal=1 - alpha, auc=auc, n=len(y), pooled=cov.mean())
            for lab in ('low', 'mid', 'high'):
                qb = conformal_qhat(scores[cal_bin == lab], alpha)
                m = b == lab
                cb = pt[m] >= 1 - qb
                rec[f'{lab}_n'] = int(m.sum())
                rec[f'{lab}_cov'] = cb.mean()
                rec[f'{lab}_cov_landslide'] = cb[y[m] == 1].mean() if (y[m] == 1).any() else np.nan
                if lab == 'low':
                    rec['low_ci_lo'], rec['low_ci_hi'] = bootstrap_ci(cb)
            rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp5b_reverse_transfer.csv', index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
