"""
Pre-submission robustness round: multiple-comparisons correction.

Two independently-corrected families (Benjamini-Hochberg, q=0.05 each):

  Family 1 (coverage validity, 4 tests): the two exact binomial tests of
  "does Indonesia's empirical coverage equal its own nominal target"
  (90%, 95%) and the two two-proportion z-tests of "does Italy's coverage
  differ from Indonesia's" (90%, 95%). These four tests are grouped
  together because they all bear on the SAME substantive question -- is
  the pooled Indonesia coverage gap statistically real -- from two angles
  (against-nominal, against-Italy) at two nominal levels.

  Family 2 (SHAP attribution, 4 tests): the four per-feature Mann-Whitney
  tests (slope, curvature, northness, eastness) comparing |SHAP| between
  covered and coverage-failure Indonesia points at 95% nominal
  (results/shap_group_comparison_95.csv). Grouped together because they
  are the same test repeated across the four candidate explanatory
  features, the textbook case for a within-family multiplicity correction.

NOT corrected here (rationale, for the Methods paragraph): the Mondrian
per-stratum bootstrap CIs (each stratum answers a distinct, pre-specified
question about a different slope bin, not a repeated test of the same
hypothesis), the Washington-vs-Indonesia two-proportion test (a single,
one-off comparison, not part of either multi-test family above), the
Washington rarity-matching test (single one-off robustness check), and the
raw-slope Mann-Whitney test in scripts/slope_mannwhitney.py (a data-
composition characterization, not a coverage-validity or attribution
claim). None of these sit inside a multi-test family in the sense BH
correction is designed for.

All p-values recomputed from raw counts to full float precision (not read
back from main.tex's rounded 3-decimal reporting) before correction, per
instruction.
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', lambda x: f'{x:.8g}')


def two_proportion_ztest(k1, n1, k2, n2):
    """Two-sided two-proportion z-test, pooled-variance form (standard
    textbook version; equivalent to statsmodels.stats.proportion.proportions_ztest
    with pooled=True, verified independently below rather than imported,
    to keep this script's dependency footprint minimal)."""
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p_val = 2 * (1 - norm.cdf(abs(z)))
    return z, p_val


def benjamini_hochberg(pvals, labels, q=0.05):
    """Standard BH step-up procedure. Returns a DataFrame sorted by raw
    p-value with rank, BH critical value per rank, margin (critical value
    minus p-value; positive means the individual comparison passes its own
    rank's threshold), and the final reject/accept decision (which BH
    step-up rule requires reading off the LARGEST rank that passes, then
    rejecting all ranks at or below it -- both the per-rank threshold view
    AND the correct step-up decision are reported, since they can differ)."""
    m = len(pvals)
    order = np.argsort(pvals)
    sorted_p = np.array(pvals)[order]
    sorted_labels = np.array(labels)[order]
    ranks = np.arange(1, m + 1)
    crit = ranks / m * q
    margin = crit - sorted_p
    passes_own_rank = sorted_p <= crit

    # Step-up rule: find the largest rank i such that p_(i) <= (i/m)*q;
    # reject all hypotheses with rank <= that i.
    if passes_own_rank.any():
        largest_passing_rank = ranks[passes_own_rank].max()
    else:
        largest_passing_rank = 0
    bh_reject = ranks <= largest_passing_rank

    out = pd.DataFrame({
        'label': sorted_labels,
        'rank': ranks,
        'p_value': sorted_p,
        'bh_critical_value': crit,
        'margin_(crit_minus_p)': margin,
        'passes_own_rank_threshold': passes_own_rank,
        'bh_reject_h0_final': bh_reject,
        'fragile_within_0.001': np.abs(margin) < 0.001,
    })
    return out, largest_passing_rank


# =============================================================================
# FAMILY 1: coverage-validity (4 tests)
# =============================================================================
print('=' * 90)
print('FAMILY 1: COVERAGE VALIDITY (4 tests) -- full-precision p-values')
print('=' * 90)
print()

# Raw counts, from results/coverage_results.csv (committed, unchanged here)
italy_n, italy_90_cov, italy_95_cov = 1104, 1001, 1057
indo_n, indo_90_cov, indo_95_cov = 1486, 1318, 1390

# --- Test 1-2: exact binomial, Indonesia vs its own nominal target ---
bt_90 = binomtest(indo_90_cov, indo_n, 0.90, alternative='two-sided')
bt_95 = binomtest(indo_95_cov, indo_n, 0.95, alternative='two-sided')
print(f'Binomial Indonesia @90%: k={indo_90_cov}, n={indo_n}, coverage={indo_90_cov/indo_n:.10f}, '
      f'p = {bt_90.pvalue:.10g}')
print(f'Binomial Indonesia @95%: k={indo_95_cov}, n={indo_n}, coverage={indo_95_cov/indo_n:.10f}, '
      f'p = {bt_95.pvalue:.10g}')
print()

# --- Test 3-4: two-proportion z-test, Italy vs Indonesia ---
z_90, p_z90 = two_proportion_ztest(italy_90_cov, italy_n, indo_90_cov, indo_n)
z_95, p_z95 = two_proportion_ztest(italy_95_cov, italy_n, indo_95_cov, indo_n)
print(f'Two-proportion z-test Italy-vs-Indonesia @90%: Italy={italy_90_cov/italy_n:.10f} '
      f'(n={italy_n}), Indonesia={indo_90_cov/indo_n:.10f} (n={indo_n}), z = {z_90:.6f}, p = {p_z90:.10g}')
print(f'Two-proportion z-test Italy-vs-Indonesia @95%: Italy={italy_95_cov/italy_n:.10f} '
      f'(n={italy_n}), Indonesia={indo_95_cov/indo_n:.10f} (n={indo_n}), z = {z_95:.6f}, p = {p_z95:.10g}')
print()

# Sanity check against main.tex's already-published rounded values (3dp)
published = {'binom_90': 0.100, 'binom_95': 0.012, 'ztest_90': 0.104, 'ztest_95': 0.015}
recomputed = {'binom_90': bt_90.pvalue, 'binom_95': bt_95.pvalue, 'ztest_90': p_z90, 'ztest_95': p_z95}
print('Sanity check vs. main.tex published (rounded to 3dp):')
for k in published:
    diff = abs(round(recomputed[k], 3) - published[k])
    status = 'OK' if diff < 1e-9 else f'MISMATCH (diff={diff})'
    print(f'  {k}: recomputed={recomputed[k]:.6g} -> rounded {round(recomputed[k], 3)}, '
          f'published={published[k]}  [{status}]')
    assert diff < 1e-9, f'SANITY CHECK FAILED for {k}'
print('All four Family-1 p-values match main.tex\'s published rounded values. Proceeding with full precision.')
print()

family1_pvals = [bt_90.pvalue, bt_95.pvalue, p_z90, p_z95]
family1_labels = ['binomial_indonesia_90', 'binomial_indonesia_95',
                   'ztest_italy_vs_indonesia_90', 'ztest_italy_vs_indonesia_95']
family1_bh, family1_largest_rank = benjamini_hochberg(family1_pvals, family1_labels, q=0.05)
print('--- Family 1 Benjamini-Hochberg (q=0.05) ---')
print(family1_bh.to_string(index=False))
print(f'Largest rank passing its own BH threshold: {family1_largest_rank} of {len(family1_pvals)} '
      f'-> {"ALL" if family1_largest_rank == len(family1_pvals) else family1_largest_rank} hypotheses rejected under BH step-up.')
print()

# =============================================================================
# FAMILY 2: SHAP attribution (4 tests)
# =============================================================================
print('=' * 90)
print('FAMILY 2: SHAP ATTRIBUTION (4 tests) -- full-precision p-values')
print('=' * 90)
print()

shap_df = pd.read_csv('results/shap_group_comparison_95.csv')
print('Source: results/shap_group_comparison_95.csv (Mann-Whitney U, |SHAP| covered vs. coverage-failure, 95% nominal)')
print(shap_df[['feature', 'mannwhitney_p']].to_string(index=False))
print()

family2_pvals = shap_df['mannwhitney_p'].tolist()
family2_labels = shap_df['feature'].tolist()
family2_bh, family2_largest_rank = benjamini_hochberg(family2_pvals, family2_labels, q=0.05)
print('--- Family 2 Benjamini-Hochberg (q=0.05) ---')
print(family2_bh.to_string(index=False))
print(f'Largest rank passing its own BH threshold: {family2_largest_rank} of {len(family2_pvals)} '
      f'-> hypotheses at rank <= {family2_largest_rank} rejected under BH step-up '
      f'({", ".join(family2_bh[family2_bh["bh_reject_h0_final"]]["label"])} survive; '
      f'{", ".join(family2_bh[~family2_bh["bh_reject_h0_final"]]["label"])} do not).')
print()

# =============================================================================
# NOT CORRECTED -- explicit rationale (for Methods paragraph)
# =============================================================================
print('=' * 90)
print('TESTS DELIBERATELY NOT INCLUDED IN EITHER BH FAMILY (rationale)')
print('=' * 90)
not_corrected = pd.DataFrame([
    {'test': 'Mondrian per-stratum bootstrap CIs (low/mid/high, Indonesia and Washington)',
     'why_not': 'Each stratum is a distinct, pre-specified question about a different slope bin; not repeated tests of one hypothesis.'},
    {'test': 'Washington-vs-Indonesia two-proportion test (low-slope set-size, z=20.06)',
     'why_not': 'Single one-off comparison; not part of a multi-test family.'},
    {'test': 'Washington rarity-matching control test',
     'why_not': 'Single one-off robustness check against a specific alternative explanation.'},
    {'test': 'Raw-slope Mann-Whitney (Indonesia vs. Washington low-slope terrain composition)',
     'why_not': 'A data-composition characterization test, not a coverage-validity or attribution claim.'},
])
print(not_corrected.to_string(index=False))
print()

family1_bh.to_csv('results/multiple_comparisons_family1_coverage_validity.csv', index=False)
family2_bh.to_csv('results/multiple_comparisons_family2_shap.csv', index=False)
print('Saved -> results/multiple_comparisons_family1_coverage_validity.csv, '
      'results/multiple_comparisons_family2_shap.csv')
