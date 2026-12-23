"""
Washington slope-stratified (Mondrian) prediction-set efficiency (task
request, 2026-08-26): extends prediction_set_efficiency.py's existing
Indonesia-bin block to Washington's three slope-tercile bins (low/mid/high),
which Table~\\ref{tab:efficiency} (Table 7) currently omits.

Reuses the SAME per-bin q_hat thresholds already computed and committed in
results/mondrian_slope_stratified.csv (derived purely from Italy calibration
data in that bin; the identical threshold mondrian_slope_stratified.py
already applies to Washington to get its wa_empirical_coverage column) --
does not recompute or re-derive any threshold. Cutpoints (7.079, 10.803) are
reconstructed identically to mondrian_slope_stratified.py / prediction_set_
efficiency.py so bin assignment is bit-for-bit the same split.

Sanity assertions before trusting output:
  (a) bin sizes match n_washington already committed in
      mondrian_slope_stratified.csv for that (bin, nominal) row.
  (b) empirical coverage recomputed here from the per-point inclusion masks
      matches the already-committed wa_empirical_coverage in
      mondrian_slope_stratified.csv, within float tolerance.
  (c) mean|C(x)| == 2 - singleton_fraction for every row (sets are never
      empty in this binary LAC setting, same invariant already checked in
      prediction_set_efficiency.csv's Indonesia rows).

Output: results/washington_mondrian_efficiency.csv, same column schema as
results/prediction_set_efficiency.csv so the two can be concatenated to
extend Table 7.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TOL = 1e-9

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Reconstruct slope tercile cutpoints EXACTLY as mondrian_slope_stratified.py
# / prediction_set_efficiency.py do -- from the Italy calibration set's raw
# slope distribution, full float precision (not the rounded 7.079/10.803
# display values, which are precise enough for prose but not for bin
# reassignment: a hardcoded rounded cutpoint mis-assigns any Washington point
# whose slope falls between the rounded and true cutpoint).
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy['target'], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem['target'], random_state=RANDOM_STATE
)
c1, c2 = np.quantile(ita_cal['slope'].values, [1 / 3, 2 / 3])
print(f'Reconstructed slope tercile cutpoints: c1={c1!r}, c2={c2!r} (expect ~7.079, ~10.803)')
print()

wa = pd.read_csv('results/thirdregion_eval.csv')
mondrian = pd.read_csv('results/mondrian_slope_stratified.csv')
per_bin = mondrian[mondrian['bin'].isin(['low', 'mid', 'high'])].copy()


def assign_bin(slope_vals, c1, c2):
    return np.where(slope_vals <= c1, 'low', np.where(slope_vals <= c2, 'mid', 'high'))


wa_bin = assign_bin(wa['slope'].values, c1, c2)
proba1 = wa['proba_class1'].values
proba0 = 1 - proba1
y_wa = wa['target'].values.astype(int)

rows = []
for _, mrow in per_bin.iterrows():
    b = mrow['bin']
    nominal = mrow['nominal_coverage']
    q_hat = mrow['q_hat']
    mask = wa_bin == b
    n_bin = int(mask.sum())
    assert n_bin == int(mrow['n_washington']), (
        f"bin size mismatch for {b} @ {nominal}: recomputed n={n_bin} vs "
        f"committed n_washington={mrow['n_washington']}"
    )

    incl0 = proba0[mask] >= (1 - q_hat)
    incl1 = proba1[mask] >= (1 - q_hat)
    set_size = incl0.astype(int) + incl1.astype(int)

    incl_true = np.where(y_wa[mask] == 1, incl1, incl0)
    emp_cov_recomputed = incl_true.mean()
    assert abs(emp_cov_recomputed - mrow['wa_empirical_coverage']) < TOL, (
        f"recomputed empirical coverage {emp_cov_recomputed:.6f} does not match "
        f"committed mondrian_slope_stratified.csv wa_empirical_coverage "
        f"{mrow['wa_empirical_coverage']:.6f} for bin={b} nominal={nominal}"
    )

    n_empty = int((set_size == 0).sum())
    n_singleton = int((set_size == 1).sum())
    n_full = int((set_size == 2).sum())
    assert n_empty == 0, f'unexpected empty set(s) in bin={b} nominal={nominal} (LAC sets should never be empty here)'

    prop_singleton = n_singleton / n_bin
    prop_full = n_full / n_bin
    mean_set_size = set_size.mean()
    # sanity check: mean|C(x)| == 2 - singleton_fraction (sets are never empty)
    expected_mean = 2 - prop_singleton
    assert abs(mean_set_size - expected_mean) < 1e-9, (
        f"mean|C(x)| sanity check failed for bin={b} nominal={nominal}: "
        f"{mean_set_size:.6f} != 2 - singleton_fraction ({expected_mean:.6f})"
    )

    rows.append({
        'group': f'Washington {b}-slope bin (Mondrian)',
        'nominal_coverage': nominal,
        'n': n_bin,
        'empirical_coverage': emp_cov_recomputed,
        'mean_set_size': mean_set_size,
        'prop_empty': n_empty / n_bin,
        'prop_singleton': prop_singleton,
        'prop_full_two_class': prop_full,
    })

out = pd.DataFrame(rows)
print('=== WASHINGTON MONDRIAN-BIN PREDICTION-SET EFFICIENCY -- sanity assertions passed '
      '(bin sizes and recomputed coverage match committed mondrian_slope_stratified.csv; '
      'mean|C(x)| = 2 - singleton_fraction verified for every row) ===')
print(out.to_string(index=False))
print()

out.to_csv('results/washington_mondrian_efficiency.csv', index=False)
print('Saved -> results/washington_mondrian_efficiency.csv')
print()

# ---------------------------------------------------------------------------
# Verdict: informative (mostly singleton) vs degenerate (mostly full) over-coverage
# ---------------------------------------------------------------------------
low_95 = out[(out['group'] == 'Washington low-slope bin (Mondrian)') & (out['nominal_coverage'] == 0.95)].iloc[0]
low_90 = out[(out['group'] == 'Washington low-slope bin (Mondrian)') & (out['nominal_coverage'] == 0.90)].iloc[0]
print('=== VERDICT: is Washington low-slope over-coverage informative or degenerate? ===')
print(f"90% nominal: empirical={low_90['empirical_coverage']:.4f}, mean|C(x)|={low_90['mean_set_size']:.4f}, "
      f"singleton%={low_90['prop_singleton']*100:.2f}%, full%={low_90['prop_full_two_class']*100:.2f}%")
print(f"95% nominal: empirical={low_95['empirical_coverage']:.4f}, mean|C(x)|={low_95['mean_set_size']:.4f}, "
      f"singleton%={low_95['prop_singleton']*100:.2f}%, full%={low_95['prop_full_two_class']*100:.2f}%")
