"""
Prediction-set efficiency metrics (peer-review round 2, item 2).

Coverage alone does not characterize prediction-set quality: a degenerate
classifier can hit high coverage by always returning both classes (exactly
the failure mode already demonstrated for non-randomized APS in
Section 5.6 of main.tex). This script adds mean prediction-set size,
singleton rate, and full/two-class rate alongside the coverage numbers
already reported in Table~\ref{tab:coverage} (pooled: Italy test, Indonesia,
Washington) and Table~\ref{tab:mondrian} (Indonesia low/mid/high slope
bins).

It does NOT recompute coverage. Pooled-region metrics are derived from the
set_size_dist already saved in results/coverage_results.csv (pipeline_core.py).
Mondrian-bin metrics are derived by reconstructing each bin's per-point
prediction-set inclusion from the already-persisted Indonesia probabilities
(results/indonesia_eval.csv) and the already-computed per-bin q_hat
thresholds (results/mondrian_slope_stratified.csv) -- i.e., the exact
per-bin thresholds Table~\ref{tab:mondrian} already reports, not a fresh
pooled threshold. The Italy calibration reconstruction (tercile cutpoints)
is copied verbatim from mondrian_slope_stratified.py so bin assignment is
identical to what produced the committed Mondrian results.

Sanity assertions (per repo convention: every script touching model output
must verify against already-committed results before its output is
trusted):
  (a) pooled: dist[0]+dist[1]+dist[2] == n_total, and the size-weighted mean
      from set_size_dist matches the already-saved avg_set_size column.
  (b) Mondrian bins: empirical coverage recomputed here from the per-point
      inclusion masks matches the already-committed empirical_coverage in
      mondrian_slope_stratified.csv, within float tolerance.
"""

import ast

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TOL = 1e-9

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

rows = []

# ---------------------------------------------------------------------------
# A. Pooled regions from Table 2 (tab:coverage): Italy test, Indonesia,
#    Washington -- reuse avg_set_size / set_size_dist already saved by
#    pipeline_core.py, do not recompute coverage.
# ---------------------------------------------------------------------------
cov = pd.read_csv('results/coverage_results.csv')

for _, r in cov.iterrows():
    dist = ast.literal_eval(r['set_size_dist'])
    n_total = int(r['n_total'])
    assert dist[0] + dist[1] + dist[2] == n_total, (
        f"set_size_dist does not sum to n_total for {r['dataset']} @ {r['nominal_coverage']}"
    )
    mean_from_dist = (dist[1] * 1 + dist[2] * 2) / n_total
    assert abs(mean_from_dist - r['avg_set_size']) < 1e-6, (
        f"recomputed mean set size {mean_from_dist:.6f} does not match saved "
        f"avg_set_size {r['avg_set_size']:.6f} for {r['dataset']} @ {r['nominal_coverage']}"
    )
    rows.append({
        'group': r['dataset'],
        'nominal_coverage': r['nominal_coverage'],
        'n': n_total,
        'empirical_coverage': r['empirical_coverage'],
        'mean_set_size': r['avg_set_size'],
        'prop_empty': dist[0] / n_total,
        'prop_singleton': dist[1] / n_total,
        'prop_full_two_class': dist[2] / n_total,
    })

print('=== POOLED (Table 2 regions) -- sanity assertions passed ===')
print(pd.DataFrame(rows).to_string(index=False))
print()

# ---------------------------------------------------------------------------
# B. Mondrian slope bins (Table 5, Indonesia only) -- reconstruct per-point
#    set-size using the already-computed per-bin q_hat thresholds.
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy['target'], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem['target'], random_state=RANDOM_STATE
)
ita_cal_slope = ita_cal['slope'].values
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Reconstructed slope tercile cutpoints: c1={c1:.3f}, c2={c2:.3f} '
      f'(expect 7.079, 10.803, matching results/mondrian_slope_stratified.csv)')

def assign_bin(slope_vals, c1, c2):
    return np.where(slope_vals <= c1, 'low', np.where(slope_vals <= c2, 'mid', 'high'))

indo = pd.read_csv('results/indonesia_eval.csv')
indo_bin = assign_bin(indo['slope'].values, c1, c2)
proba1 = indo['proba_class1'].values
proba0 = 1 - proba1
y_indo = indo['target'].values.astype(int)

mondrian = pd.read_csv('results/mondrian_slope_stratified.csv')
mondrian_bins = mondrian[mondrian['bin'].isin(['low', 'mid', 'high'])]

for _, mrow in mondrian_bins.iterrows():
    b = mrow['bin']
    nominal = mrow['nominal_coverage']
    q_hat = mrow['q_hat']
    mask = indo_bin == b
    n_bin = int(mask.sum())
    assert n_bin == int(mrow['n_indonesia']), f'bin size mismatch for {b} @ {nominal}'

    incl0 = proba0[mask] >= (1 - q_hat)
    incl1 = proba1[mask] >= (1 - q_hat)
    set_size = incl0.astype(int) + incl1.astype(int)

    incl_true = np.where(y_indo[mask] == 1, incl1, incl0)
    emp_cov_recomputed = incl_true.mean()
    assert abs(emp_cov_recomputed - mrow['empirical_coverage']) < TOL, (
        f"recomputed empirical coverage {emp_cov_recomputed:.6f} does not match "
        f"committed mondrian_slope_stratified.csv value {mrow['empirical_coverage']:.6f} "
        f"for bin={b} nominal={nominal}"
    )

    rows.append({
        'group': f'Indonesia {b}-slope bin (Mondrian)',
        'nominal_coverage': nominal,
        'n': n_bin,
        'empirical_coverage': emp_cov_recomputed,
        'mean_set_size': set_size.mean(),
        'prop_empty': (set_size == 0).mean(),
        'prop_singleton': (set_size == 1).mean(),
        'prop_full_two_class': (set_size == 2).mean(),
    })

print()
print('=== MONDRIAN BINS (Table 5, Indonesia) -- sanity assertions passed '
      '(recomputed coverage matches committed mondrian_slope_stratified.csv) ===')
mondrian_out = pd.DataFrame(rows[len(cov):])
print(mondrian_out.to_string(index=False))
print()

out = pd.DataFrame(rows)
out.to_csv('results/prediction_set_efficiency.csv', index=False)
print('Saved -> results/prediction_set_efficiency.csv')
print()
print('=== FULL TABLE ===')
print(out.to_string(index=False))
