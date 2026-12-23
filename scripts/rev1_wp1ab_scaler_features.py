"""
Revision-1 WP1a/WP1b (R3.2, R3.3, R1.3): scaler-mode and feature-set ablations.

Variants (pre-registered in revision/preregistration.md):
  baseline : 4 features, per-region scaler
  1a       : 4 features, Italy-train scaler applied to every region
  1a'      : 1a without curvature
  1b-i     : slope, northness, eastness (no curvature), per-region scaler
  1b-ii    : slope, curvature (no aspect terms), per-region scaler
  1b-iii   : slope only, per-region scaler
Slope is unchanged in every variant, so the Mondrian cutpoints (Italy-cal terciles,
7.079 / 10.803 deg) are identical across variants.

Exploratory (post-hoc, deviation #3 in revision/preregistration.md, added after seeing 1a):
  1a-hybrid: slope/northness/eastness on the Italy-train scale (same physical units in every
             region); curvature standardized within each region and mapped onto Italy's
             curvature scale (its definition differs between regions).

Output: results/rev1_wp1ab_scaler_features.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_pipeline, pooled_coverage, mondrian,
                         bootstrap_ci, bootstrap_diff_ci, FEATURES)

assert_baseline()

VARIANTS = [
    ('baseline', FEATURES, 'per_region'),
    ('1a_italy_scaler', FEATURES, 'italy'),
    ("1a'_italy_scaler_no_curv", ['slope', 'northness', 'eastness'], 'italy'),
    ('1b-i_no_curvature', ['slope', 'northness', 'eastness'], 'per_region'),
    ('1b-ii_no_aspect', ['slope', 'curvature'], 'per_region'),
    ('1b-iii_slope_only', ['slope'], 'per_region'),
]

from rev1_common import load_regions, split_italy

_it, _ind, _wa = load_regions()
_tr, _, _ = split_italy(_it)
_mu, _sd = _tr['curvature'].mean(), _tr['curvature'].std(ddof=0)
HYB = {}
for _key, _d in (('indonesia', _ind), ('washington', _wa)):
    _d = _d.copy()
    _z = (_d['curvature'] - _d['curvature'].mean()) / _d['curvature'].std(ddof=0)
    _d['curvature'] = _z * _sd + _mu
    HYB[_key] = _d
VARIANTS.append(('1a-hybrid_EXPLORATORY', FEATURES, 'italy'))

rows = []
for name, feats, scaler in VARIANTS:
    extra = dict(indonesia=HYB['indonesia'], washington=HYB['washington']) if 'hybrid' in name else {}
    run = run_pipeline(features=feats, scaler_mode=scaler, **extra)
    pooled = pooled_coverage(run)
    mond, cov, bins = mondrian(run)
    auc = {ds: roc_auc_score(s['y'], s['proba'][:, 1]) for ds, s in run['sets'].items()}
    for pct in (90, 95):
        nom = pct / 100
        rec = dict(variant=name, features='+'.join(feats), scaler=scaler, nominal=nom,
                   auc_italy_test=auc['Italy test'], auc_indonesia=auc['Indonesia'],
                   auc_washington=auc['Washington'])
        for ds in ('Italy test', 'Indonesia', 'Washington'):
            rec[f'pooled_{ds.split()[0].lower()}'] = pooled[(pooled.dataset == ds) &
                                                            np.isclose(pooled.nominal, nom)]['coverage'].iloc[0]
        low = {}
        for ds in ('Indonesia', 'Washington'):
            m = bins[ds] == 'low'
            c = cov[(ds, pct)][m]
            lo, hi = bootstrap_ci(c)
            r = mond[(mond.dataset == ds) & (mond.bin == 'low') & np.isclose(mond.nominal, nom)].iloc[0]
            key = ds.lower()[:3]
            rec.update({f'{key}_low_n': int(m.sum()), f'{key}_low_cov': c.mean(),
                        f'{key}_low_ci_lo': lo, f'{key}_low_ci_hi': hi,
                        f'{key}_low_singleton': r['singleton_rate']})
            for b in ('mid', 'high'):
                rb = mond[(mond.dataset == ds) & (mond.bin == b) & np.isclose(mond.nominal, nom)].iloc[0]
                rec[f'{key}_{b}_cov'] = rb['coverage']
            low[ds] = c
        dlo, dhi = bootstrap_diff_ci(low['Washington'], low['Indonesia'])
        rec.update(diff_was_minus_ind=low['Washington'].mean() - low['Indonesia'].mean(),
                   diff_ci_lo=dlo, diff_ci_hi=dhi,
                   ind_gap_persists=rec['ind_low_ci_hi'] < nom,
                   region_contrast_persists=dlo > 0)
        for ds in ('Indonesia', 'Washington'):
            key = ds.lower()[:3]
            m = bins[ds] == 'low'
            y = run['sets'][ds]['y'][m]
            c = cov[(ds, pct)][m]
            rec[f'{key}_low_cov_landslide'] = c[y == 1].mean()
            rec[f'{key}_low_cov_nonlandslide'] = c[y == 0].mean()
        rows.append(rec)
        print(f"{name:26s} {pct}%  AUC(it/ind/wa)={auc['Italy test']:.3f}/{auc['Indonesia']:.3f}/{auc['Washington']:.3f}  "
              f"IND low {rec['ind_low_cov']:.3f} [{lo if False else rec['ind_low_ci_lo']:.3f},{rec['ind_low_ci_hi']:.3f}]  "
              f"WAS low {rec['was_low_cov']:.3f}  diff {rec['diff_was_minus_ind']:+.3f} [{dlo:+.3f},{dhi:+.3f}]")

out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp1ab_scaler_features.csv', index=False)
print('Saved -> results/rev1_wp1ab_scaler_features.csv')
