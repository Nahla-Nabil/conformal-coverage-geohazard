"""
Task 4 (round-2 verification request, 2026-08-26): formal two-proportion
test comparing Indonesia's and Washington's low-slope-bin SINGLETON rates
at 95% nominal -- i.e., is the "informative vs. degenerate" contrast
flagged in round 1 (Indonesia low bin: 90.4% singleton despite under-
covering; Washington low bin: 23.0% singleton despite over-covering) a
statistically real difference in prediction-set composition, not just a
descriptive observation?

Test convention: standard POOLED-VARIANCE two-proportion z-test, two-
sided. This is the SAME formula that reproduces main.tex's own already-
reported Italy-vs-Indonesia coverage z-test exactly (p=0.104 at 90% nominal,
p=0.015 at 95% nominal, from n/n_covered in Table 3/tab:coverage) -- no
z-test script exists elsewhere in this repo to import from directly, so
the formula was reverse-verified against those two already-published
p-values before being trusted here (see verification block below).

Effect size: Cohen's h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2)), same
formula and tier cutoffs (|h|<0.2 negligible, <0.5 small, <0.8 medium,
else large) as scripts/add_cohens_h_effect_sizes.py.

Counts (n singleton / n total) are read directly from the already-
committed results/prediction_set_efficiency.csv (Indonesia) and
results/washington_mondrian_efficiency.csv (Washington, from the prior
round) -- not recomputed from raw predictions, since the singleton
counts are unambiguous integers recoverable from n * prop_singleton, and
this keeps the test strictly downstream of already-verified numbers.

Output: results/singleton_rate_region_comparison.csv (new file; does NOT
modify the already-committed washington_mondrian_efficiency.csv or
prediction_set_efficiency.csv).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def two_prop_z_pooled(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p = 2 * (1 - norm.cdf(abs(z)))
    return z, p


def two_sided_p_log10(z):
    """log10(p) for a two-sided normal-tail p-value, via the log-survival
    function -- needed because |z| this large (~20) underflows norm.cdf's
    double-precision complement to exactly 0.0, which would misreport a
    real (if astronomically small) p-value as identically zero."""
    return (norm.logsf(abs(z)) + np.log(2)) / np.log(10)


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def effect_tier(h):
    ah = abs(h)
    if ah < 0.2:
        return 'negligible'
    elif ah < 0.5:
        return 'small'
    elif ah < 0.8:
        return 'medium'
    return 'large'


# ---------------------------------------------------------------------------
# 0. FORMULA VERIFICATION -- reproduce main.tex's already-published
#    Italy-vs-Indonesia coverage z-test p-values before trusting this
#    formula on new data (repo convention: verify against a known-good
#    number before trusting a new computation).
# ---------------------------------------------------------------------------
z90, p90 = two_prop_z_pooled(1001, 1104, 1318, 1486)
z95, p95 = two_prop_z_pooled(1057, 1104, 1390, 1486)
print('=== FORMULA VERIFICATION (reproduce main.tex Table 3 z-test) ===')
print(f'90% nominal: z={z90:.4f}, p={p90:.4f} (main.tex reports p=0.104)')
print(f'95% nominal: z={z95:.4f}, p={p95:.4f} (main.tex reports p=0.015)')
assert abs(p90 - 0.104) < 0.001, 'pooled two-proportion z-test formula does not reproduce main.tex\'s published 90% p-value -- STOPPING.'
assert abs(p95 - 0.015) < 0.001, 'pooled two-proportion z-test formula does not reproduce main.tex\'s published 95% p-value -- STOPPING.'
print('Formula verified: reproduces both already-published p-values to 3 decimal places.')
print()

# ---------------------------------------------------------------------------
# 1. Pull singleton counts from already-committed CSVs
# ---------------------------------------------------------------------------
indo_eff = pd.read_csv('results/prediction_set_efficiency.csv')
indo_row = indo_eff[(indo_eff['group'] == 'Indonesia low-slope bin (Mondrian)') & (indo_eff['nominal_coverage'] == 0.95)].iloc[0]
n_indo = int(indo_row['n'])
x_indo = round(indo_row['prop_singleton'] * n_indo)

wa_eff = pd.read_csv('results/washington_mondrian_efficiency.csv')
wa_row = wa_eff[(wa_eff['group'] == 'Washington low-slope bin (Mondrian)') & (wa_eff['nominal_coverage'] == 0.95)].iloc[0]
n_wa = int(wa_row['n'])
x_wa = round(wa_row['prop_singleton'] * n_wa)

print(f'Indonesia low-slope bin @ 95% nominal: {x_indo}/{n_indo} singleton ({x_indo/n_indo:.4%})')
print(f'Washington low-slope bin @ 95% nominal: {x_wa}/{n_wa} singleton ({x_wa/n_wa:.4%})')
print()

# sanity check: recovered integer counts round-trip to the committed proportions
assert abs(x_indo / n_indo - indo_row['prop_singleton']) < 1e-6
assert abs(x_wa / n_wa - wa_row['prop_singleton']) < 1e-6

# ---------------------------------------------------------------------------
# 2. Two-proportion z-test + Cohen's h on the singleton rate comparison
# ---------------------------------------------------------------------------
z_stat, p_val = two_prop_z_pooled(x_indo, n_indo, x_wa, n_wa)
p_val_log10 = two_sided_p_log10(z_stat)
h = cohens_h(x_indo / n_indo, x_wa / n_wa)
tier = effect_tier(h)

print('=== SINGLETON-RATE COMPARISON: Indonesia vs Washington, low-slope bin, 95% nominal ===')
print(f'z = {z_stat:.4f}, p = {p_val:.3e} (float64 underflows to this at |z|~20; '
      f'log10(p) = {p_val_log10:.2f}, i.e. p ~ 10^{p_val_log10:.1f}), Cohen\'s h = {h:+.4f} ({tier})')
print()

out = pd.DataFrame([{
    'comparison': 'singleton_rate: Indonesia low-slope bin vs Washington low-slope bin',
    'nominal_coverage': 0.95,
    'n_indonesia': n_indo, 'x_singleton_indonesia': x_indo, 'p_singleton_indonesia': x_indo / n_indo,
    'n_washington': n_wa, 'x_singleton_washington': x_wa, 'p_singleton_washington': x_wa / n_wa,
    'z_statistic': z_stat, 'p_value_float64': p_val, 'p_value_log10': p_val_log10,
    'cohens_h': h, 'effect_tier': tier,
}])
out.to_csv('results/singleton_rate_region_comparison.csv', index=False)
print(out.to_string(index=False))
print()
print('Saved -> results/singleton_rate_region_comparison.csv')
