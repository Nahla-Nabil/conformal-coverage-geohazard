"""
Task 1: Mann-Whitney U test on the slope comparison between the 95%-nominal
coverage-failure group and the correctly-covered group on Indonesia --
the same grouping used to produce tab:shap / fig:shap
(results/shap_group_comparison_95.csv, results/shap_coverage_failure_slope.png).
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

indo = pd.read_csv('results/indonesia_eval.csv')

failure = indo[indo['covered_95'] == False]
covered = indo[indo['covered_95'] == True]

mean_failure = failure['slope'].mean()
mean_covered = covered['slope'].mean()

# Sanity check: recompute group means, confirm ~12.9 / ~19.3 (+/- 0.05 deg)
print(f'Group sizes: failure n={len(failure)}, covered n={len(covered)}')
print(f'Recomputed means: failure={mean_failure:.4f}, covered={mean_covered:.4f}')
assert abs(mean_failure - 12.9) <= 0.05, f'Sanity check FAILED: failure mean {mean_failure} not within 0.05 of 12.9'
assert abs(mean_covered - 19.3) <= 0.05, f'Sanity check FAILED: covered mean {mean_covered} not within 0.05 of 19.3'
print('SANITY CHECK PASSED (means match previously reported 12.9 deg / 19.3 deg within tolerance).')
print()

u_stat, p_value = mannwhitneyu(failure['slope'], covered['slope'], alternative='two-sided')

result = pd.DataFrame([{
    'group_failure_n': len(failure),
    'group_covered_n': len(covered),
    'mean_failure': mean_failure,
    'mean_covered': mean_covered,
    'U_stat': u_stat,
    'p_value': p_value,
}])

print(result.to_string(index=False))
result.to_csv('results/slope_mannwhitney.csv', index=False)
print()
print('Saved -> results/slope_mannwhitney.csv')
