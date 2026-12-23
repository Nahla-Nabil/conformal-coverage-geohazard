"""
Task 2 (round-2 verification request, 2026-08-26): rarity-matched Washington
control for the compositional-confound question raised by
results/lowbin_percentile_by_region.csv (prior round): Indonesia's
low-slope bin is a sparse tail of Indonesia's OWN slope distribution
(11.24% of its data, n=167), while Washington's low-slope bin (defined by
the shared 7.079deg cutpoint) is a well-populated, near-Italy-typical part
of Washington's OWN distribution (30.86%, n=7,523).

This script asks: what happens to Washington's low-slope pattern if we
select on RARITY instead of the absolute cutpoint -- i.e., take the bottom
~11.24% of Washington's own slope distribution (matching Indonesia's own
compositional rarity), rather than everything below 7.079deg?

Threshold used: the SAME per-bin q_hat already computed for the official
low-slope Mondrian bin (Italy-calibration-derived, from
results/mondrian_slope_stratified.csv: q_hat=0.726667 at 90% nominal,
q_hat=0.820000 at 95% nominal) -- deliberately NOT re-derived from a new
Italy calibration subset restricted to Italy's own bottom-11.24%. This is
a design choice, stated explicitly: the point of this control is to
isolate ONE variable -- which Washington points are selected (rarity-
matched vs absolute-cutpoint) -- while holding the evaluation threshold
fixed to the same one already used for the official low bin. Re-deriving
a fresh Italy-side threshold from a differently-selected Italy subset
would confound "different points evaluated" with "different threshold
applied," and would no longer isolate the compositional-rarity question
this control exists to test.

Sanity checks before trusting output:
  (a) n_below_rarity_cutoff / n_washington_total falls within a few points
      of Indonesia's exact fraction (167/1486 = 0.112382...) -- confirms
      the quantile selection worked as intended.
  (b) mean|C(x)| == 2 - singleton_fraction for every row (LAC sets are
      never empty in this binary setting, same invariant checked
      throughout this repo).
  (c) the rarity-matched subsample is a STRICT SUBSET check against the
      existing 7.079deg low bin is not required (the rarity cutoff is
      necessarily tighter/lower than 7.079deg, since only 11.24% < 30.86%
      of Washington's own data qualifies) but is verified anyway below,
      since a compositional control that silently included higher-slope
      points would defeat its own purpose.

Output: results/washington_rarity_matched_control.csv
"""

import numpy as np
import pandas as pd

TOL = 1e-9

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# 0. Reuse the exact q_hat values already committed for Washington's
#    official low-slope Mondrian bin (Italy-calibration-derived).
# ---------------------------------------------------------------------------
mondrian = pd.read_csv('results/mondrian_slope_stratified.csv')
low_rows = mondrian[mondrian['bin'] == 'low']
Q_HAT = {row['nominal_coverage']: row['q_hat'] for _, row in low_rows.iterrows()}
print(f'Reusing official low-slope-bin q_hat values: {Q_HAT}')
print()

# ---------------------------------------------------------------------------
# 1. Rarity-matched Washington subsample: bottom 167/1486 = 11.2382% of
#    Washington's OWN slope distribution (matching Indonesia's exact
#    compositional rarity fraction, not the shared 7.079deg cutpoint).
# ---------------------------------------------------------------------------
INDONESIA_LOW_N = 167
INDONESIA_TOTAL_N = 1486
RARITY_FRACTION = INDONESIA_LOW_N / INDONESIA_TOTAL_N
print(f'Target rarity fraction (Indonesia low-bin share of Indonesia\'s own data): '
      f'{INDONESIA_LOW_N}/{INDONESIA_TOTAL_N} = {RARITY_FRACTION:.6f}')

wa = pd.read_csv('results/thirdregion_eval.csv')
n_wa_total = len(wa)
rarity_cutoff_deg = np.quantile(wa['slope'].values, RARITY_FRACTION)
rarity_mask = wa['slope'].values <= rarity_cutoff_deg
n_rarity = int(rarity_mask.sum())
achieved_fraction = n_rarity / n_wa_total

print(f'Washington rarity-matched slope cutoff: {rarity_cutoff_deg:.4f} deg '
      f'(vs. the shared Italy-derived cutpoint of 7.0788 deg used for the official low bin)')
print(f'Washington rarity-matched subsample: n={n_rarity} of {n_wa_total} '
      f'({achieved_fraction:.4%}, target {RARITY_FRACTION:.4%})')
assert abs(achieved_fraction - RARITY_FRACTION) < 0.001, (
    f'Rarity-matching failed to land within 0.1pp of the target fraction: '
    f'achieved {achieved_fraction:.4%} vs target {RARITY_FRACTION:.4%}'
)
assert rarity_cutoff_deg < 7.078829922199999, (
    'Sanity check failed: the rarity-matched cutoff should be strictly tighter '
    'than the shared 7.079deg cutpoint, since Washington\'s low bin (30.86% of '
    'its data) is far less rare than Indonesia\'s (11.24%).'
)
print('Sanity checks passed: rarity-matched fraction lands within target tolerance, '
      'and the resulting slope cutoff is strictly tighter than the shared 7.079deg cutpoint '
      '(confirms this is a genuinely different, stricter selection, not a relabeling of the same bin).')
print()

wa_rarity = wa[rarity_mask].reset_index(drop=True)
proba1 = wa_rarity['proba_class1'].values
proba0 = 1 - proba1
y_rarity = wa_rarity['target'].values.astype(int)

# ---------------------------------------------------------------------------
# 2. Evaluate coverage + prediction-set efficiency on the rarity-matched
#    subsample, at both nominal levels, using the fixed low-bin q_hat.
# ---------------------------------------------------------------------------
rows = []
for nominal, q_hat in sorted(Q_HAT.items()):
    incl0 = proba0 >= (1 - q_hat)
    incl1 = proba1 >= (1 - q_hat)
    set_size = incl0.astype(int) + incl1.astype(int)
    incl_true = np.where(y_rarity == 1, incl1, incl0)
    emp_cov = incl_true.mean()
    gap = emp_cov - nominal

    n_empty = int((set_size == 0).sum())
    n_singleton = int((set_size == 1).sum())
    n_full = int((set_size == 2).sum())
    assert n_empty == 0, 'unexpected empty LAC set(s) -- should not happen in this binary setting'
    prop_singleton = n_singleton / n_rarity
    prop_full = n_full / n_rarity
    mean_set_size = set_size.mean()
    expected_mean = 2 - prop_singleton
    assert abs(mean_set_size - expected_mean) < 1e-9, (
        f'mean|C(x)| sanity check failed @ nominal={nominal}: {mean_set_size:.6f} != '
        f'2 - singleton_fraction ({expected_mean:.6f})'
    )

    rows.append({
        'group': 'Washington rarity-matched low-slope subsample (bottom 11.24% of own distribution)',
        'nominal_coverage': nominal,
        'q_hat': q_hat,
        'n': n_rarity,
        'slope_cutoff_deg': rarity_cutoff_deg,
        'empirical_coverage': emp_cov,
        'coverage_gap': gap,
        'mean_set_size': mean_set_size,
        'prop_singleton': prop_singleton,
        'prop_full_two_class': prop_full,
    })

out = pd.DataFrame(rows)
print('=== WASHINGTON RARITY-MATCHED CONTROL (sanity assertions passed) ===')
print(out.to_string(index=False))
print()
out.to_csv('results/washington_rarity_matched_control.csv', index=False)
print('Saved -> results/washington_rarity_matched_control.csv')
print()

# ---------------------------------------------------------------------------
# 3. Three-way comparison table (printed for the summary doc): rarity-
#    matched Washington vs. full 7.079deg Washington low bin vs. Indonesia
#    low bin, both nominal levels. Pulls the other two from already-
#    committed files (does not recompute or modify them).
# ---------------------------------------------------------------------------
wa_full_low = pd.read_csv('results/washington_mondrian_efficiency.csv')
wa_full_low = wa_full_low[wa_full_low['group'] == 'Washington low-slope bin (Mondrian)']

indo_low = pd.read_csv('results/prediction_set_efficiency.csv')
indo_low = indo_low[indo_low['group'] == 'Indonesia low-slope bin (Mondrian)']

compare_rows = []
for nominal in [0.90, 0.95]:
    r_rarity = out[out['nominal_coverage'] == nominal].iloc[0]
    r_full = wa_full_low[wa_full_low['nominal_coverage'] == nominal].iloc[0]
    r_indo = indo_low[indo_low['nominal_coverage'] == nominal].iloc[0]
    compare_rows.append({
        'nominal_coverage': nominal,
        'group': f'Washington rarity-matched (bottom 11.24% of own dist., n={n_rarity})',
        'n': n_rarity, 'empirical_coverage': r_rarity['empirical_coverage'],
        'coverage_gap': r_rarity['coverage_gap'],
        'mean_set_size': r_rarity['mean_set_size'], 'prop_singleton': r_rarity['prop_singleton'],
        'prop_full_two_class': r_rarity['prop_full_two_class'],
    })
    compare_rows.append({
        'nominal_coverage': nominal,
        'group': 'Washington full low-slope bin (<=7.079deg, n=7523)',
        'n': int(r_full['n']), 'empirical_coverage': r_full['empirical_coverage'],
        'coverage_gap': r_full['empirical_coverage'] - nominal,
        'mean_set_size': r_full['mean_set_size'], 'prop_singleton': r_full['prop_singleton'],
        'prop_full_two_class': r_full['prop_full_two_class'],
    })
    compare_rows.append({
        'nominal_coverage': nominal,
        'group': 'Indonesia low-slope bin (<=7.079deg, n=167)',
        'n': int(r_indo['n']), 'empirical_coverage': r_indo['empirical_coverage'],
        'coverage_gap': r_indo['empirical_coverage'] - nominal,
        'mean_set_size': r_indo['mean_set_size'], 'prop_singleton': r_indo['prop_singleton'],
        'prop_full_two_class': r_indo['prop_full_two_class'],
    })

compare_df = pd.DataFrame(compare_rows)
print('=== THREE-WAY COMPARISON: rarity-matched WA vs full-bin WA vs Indonesia ===')
print(compare_df.to_string(index=False))
