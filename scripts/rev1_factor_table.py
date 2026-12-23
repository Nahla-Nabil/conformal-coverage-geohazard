"""
Revision-1: assemble the factor-decomposition table (low-slope Mondrian coverage per variant, region,
harmonization scheme, nominal level) from the rev1_* result files, and fill the one gap: feature-subset
variants (WP1b) under the hybrid (source-unit) scheme, which are computed here.
Output: results/rev1_factor_decomposition.csv (tidy: variant, factor, scheme, region, nominal,
        coverage, ci_lo, ci_hi, coverage_landslide, n)
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, bootstrap_ci

assert_baseline()
rows = []


def add(variant, factor, scheme, region, nom, cov, lo, hi, cls, n):
    rows.append(dict(variant=variant, factor=factor, scheme=scheme, region=region, nominal=nom,
                     coverage=cov, ci_lo=lo, ci_hi=hi, coverage_landslide=cls, n=n))


# WP1a/b (per-region rows + hybrid baseline)
a = pd.read_csv('results/rev1_wp1ab_scaler_features.csv')
name = {'baseline': ('Paper pipeline', 'reference'),
        '1b-i_no_curvature': ('Without curvature', 'feature definition'),
        '1b-ii_no_aspect': ('Without aspect terms', 'feature set'),
        '1b-iii_slope_only': ('Slope only', 'feature set'),
        '1a-hybrid_EXPLORATORY': ('Paper pipeline', 'reference')}
for _, r in a.iterrows():
    if r['variant'] not in name:
        continue
    v, f = name[r['variant']]
    sch = 'hybrid' if 'hybrid' in r['variant'] else 'per_region'
    for reg, k in (('Indonesia', 'ind'), ('Washington', 'was')):
        add(v, f, sch, reg, r['nominal'], r[f'{k}_low_cov'], r[f'{k}_low_ci_lo'], r[f'{k}_low_ci_hi'],
            r[f'{k}_low_cov_landslide'], r[f'{k}_low_n'])

# feature subsets under hybrid (computed here)
for v, feats in (('Without curvature', ['slope', 'northness', 'eastness']),
                 ('Without aspect terms', ['slope', 'curvature']), ('Slope only', ['slope'])):
    run = run_scheme('hybrid', features=feats)
    mond, cov, bins = mondrian(run)
    for reg in ('Indonesia', 'Washington'):
        m = bins[reg] == 'low'
        y = run['sets'][reg]['y'][m]
        for pct in (90, 95):
            c = cov[(reg, pct)][m]
            lo, hi = bootstrap_ci(c)
            add(v, 'feature definition' if 'curv' in v else 'feature set', 'hybrid', reg, pct / 100,
                c.mean(), lo, hi, c[y == 1].mean(), int(m.sum()))

# WP1c/d
cd = pd.read_csv('results/rev1_wp1cd_support_curvature.csv')
cname = {'1c-curv': ('Curvature recomputed (25 m, one algorithm)', 'feature definition'),
         '1c-all': ('All features recomputed (25 m, one algorithm)', 'feature definition'),
         '1d-375m': ('Focal mean 375 m', 'spatial support'),
         '1d-750m': ('Focal mean 750 m (slope-unit scale)', 'spatial support'),
         '1d-1500m': ('Focal mean 1,500 m', 'spatial support')}
for _, r in cd.iterrows():
    if r['variant'] not in cname:
        continue
    v, f = cname[r['variant']]
    for reg, k in (('Indonesia', 'ind'), ('Washington', 'was')):
        add(v, f, r['scheme'], reg, r['nominal'], r[f'{k}_low_cov'], r[f'{k}_low_ci_lo'], r[f'{k}_low_ci_hi'],
            r[f'{k}_low_cov_landslide'], r[f'{k}_low_n'])

# WP1e (10 draws: range shown as interval, mean as point)
e = pd.read_csv('results/rev1_wp1e_pseudoabsence_draws.csv')
for (b, sch, nom), g in e.groupby(['buffer_m', 'scheme', 'nominal']):
    for reg, k in (('Indonesia', 'ind'), ('Washington', 'was')):
        add(f'Pseudo-absences, {b} m buffer (10 draws)', 'pseudo-absences', sch, reg, nom,
            g[f'{k}_low_cov'].mean(), g[f'{k}_low_cov'].min(), g[f'{k}_low_cov'].max(),
            g[f'{k}_low_cov_landslide'].mean(), int(g[f'{k}_low_n'].mean()))

# WP2 classifiers
c2 = pd.read_csv('results/rev1_wp2_classifiers.csv')
mname = {'logistic_regression': 'Logistic regression', 'hgb_tuned': 'Tuned gradient boosting'}
for _, r in c2.iterrows():
    if r['model'] not in mname:
        continue
    for reg, k in (('Indonesia', 'ind'), ('Washington', 'was')):
        add(mname[r['model']], 'classifier', r['scheme'], reg, r['nominal'], r[f'{k}_low_cov'],
            r[f'{k}_low_ci_lo'], r[f'{k}_low_ci_hi'], r[f'{k}_low_cov_landslide'], np.nan)

out = pd.DataFrame(rows)
out.to_csv('results/rev1_factor_decomposition.csv', index=False)
pd.set_option('display.width', 220)
print(out[out.nominal == 0.95].pivot_table(index=['factor', 'variant'], columns=['scheme', 'region'],
                                           values='coverage').round(3).to_string())
