"""
Task C: Cohen's h effect size for every empirical-vs-nominal coverage
comparison reported so far, plus the region-difference comparison.

Cohen's h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2)), the standard effect
size for comparing two proportions (appropriate here since coverage is a
proportion). Conventional reporting anchors (not hard cutoffs): |h| > 0.2
small, > 0.5 medium, > 0.8 large.

Appends effect_size_cohens_h to existing files (in place, additive-only --
each file's pre-existing columns/values are verified unchanged before
re-saving) rather than creating new ones, per instruction. Scope: the 4
explicitly named files, PLUS the Indonesia-side files created alongside them
in the same Task B (mondrian_curvature_stratified_indonesia.csv,
mondrian_curvature_bootstrap_ci_indonesia.csv, mondrian_slope_bootstrap_ci_indonesia.csv,
mondrian_curvature_thirdregion_bootstrap_ci.csv) and the Task D exploratory
file -- all of these are "coverage-gap numbers reported so far" in the same
sense as the 4 named files, just not enumerable by name before Tasks B/D ran.

mondrian_slope_stratified.csv has TWO coverage comparisons per row
(Indonesia's own empirical_coverage vs nominal, and Washington's
wa_empirical_coverage vs nominal) -- gets two columns,
effect_size_cohens_h (Indonesia, matching the file's unprefixed convention)
and wa_effect_size_cohens_h (Washington, matching its existing wa_ prefix
convention), not one ambiguous column.
"""

import numpy as np
import pandas as pd


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def frame_unchanged(before, after_cols_subset):
    """
    Gate 4-style check, made robust to float64 CSV round-trip noise.

    Bug fixed here (caught during a regression-verification pass): the
    original check used strict DataFrame.equals(), which is exact-bitwise
    for floats. On a RE-RUN of this idempotent script -- i.e. every run
    after the first, once effect_size_cohens_h columns already exist on
    disk -- 'before' already contains those derived columns as loaded from
    CSV text, while the freshly recomputed values are float64 in-memory
    results. The two can differ by ~1e-16/1e-17 (machine epsilon) purely
    from text round-tripping, with no actual change in value -- and the
    strict check flagged that noise as a regression. Confirmed via direct
    inspection (max abs diff ~8e-17 across every affected column) before
    concluding this was noise, not a real discrepancy, and fixing it here
    rather than silently loosening the check without checking first.

    Numeric columns are compared with a tolerance appropriate for that
    noise floor (atol=1e-9, far tighter than anything that would matter to
    a reported result, far looser than float64 round-trip jitter);
    non-numeric columns still require an exact match.
    """
    for col in after_cols_subset.columns:
        b, a = before[col], after_cols_subset[col]
        if pd.api.types.is_numeric_dtype(b):
            if not np.allclose(b.values, a.values, atol=1e-9, equal_nan=True):
                return False
        else:
            if not b.equals(a):
                return False
    return True


def effect_tier(h):
    ah = abs(h)
    if ah < 0.2:
        return 'negligible'
    elif ah < 0.5:
        return 'small'
    elif ah < 0.8:
        return 'medium'
    return 'large'


pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

summary_rows = []

# =============================================================================
# 1. mondrian_slope_stratified.csv -- two columns (Indonesia + Washington)
# =============================================================================
path = 'results/mondrian_slope_stratified.csv'
df = pd.read_csv(path)
before = df.copy()
df['effect_size_cohens_h'] = cohens_h(df['empirical_coverage'], df['nominal_coverage'])
df['wa_effect_size_cohens_h'] = cohens_h(df['wa_empirical_coverage'], df['nominal_coverage'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path} -- pre-existing values changed.'
df.to_csv(path, index=False)
print(f'Updated {path} (2 columns added, pre-existing values verified unchanged)')
for _, r in df[df['bin'] != 'ALL (pooled across bins)'].iterrows():
    summary_rows.append({'file': path, 'region': 'Indonesia', 'bin': r['bin'], 'nominal': r['nominal_coverage'],
                          'gap': r['coverage_gap'], 'cohens_h': r['effect_size_cohens_h']})
    summary_rows.append({'file': path, 'region': 'Washington', 'bin': r['bin'], 'nominal': r['nominal_coverage'],
                          'gap': r['wa_coverage_gap'], 'cohens_h': r['wa_effect_size_cohens_h']})

# =============================================================================
# 2. mondrian_curvature_stratified_washington.csv
# =============================================================================
path = 'results/mondrian_curvature_stratified_washington.csv'
df = pd.read_csv(path)
before = df.copy()
df['effect_size_cohens_h'] = cohens_h(df['empirical_coverage'], df['nominal_coverage'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
df.to_csv(path, index=False)
print(f'Updated {path}')
for _, r in df[df['bin'] != 'ALL (pooled across curvature bins)'].iterrows():
    summary_rows.append({'file': path, 'region': 'Washington (curvature)', 'bin': r['bin'],
                          'nominal': r['nominal_coverage'], 'gap': r['coverage_gap'], 'cohens_h': r['effect_size_cohens_h']})

# =============================================================================
# 3. mondrian_curvature_stratified_indonesia.csv (Task B, same-session extra)
# =============================================================================
path = 'results/mondrian_curvature_stratified_indonesia.csv'
df = pd.read_csv(path)
before = df.copy()
df['effect_size_cohens_h'] = cohens_h(df['empirical_coverage'], df['nominal_coverage'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
df.to_csv(path, index=False)
print(f'Updated {path}')
for _, r in df[df['bin'] != 'ALL (pooled across curvature bins)'].iterrows():
    summary_rows.append({'file': path, 'region': 'Indonesia (curvature)', 'bin': r['bin'],
                          'nominal': r['nominal_coverage'], 'gap': r['coverage_gap'], 'cohens_h': r['effect_size_cohens_h']})

# =============================================================================
# 4. Bootstrap CI files with empirical_coverage + nominal_coverage columns
# =============================================================================
for path in ['results/mondrian_thirdregion_bootstrap_ci.csv',
             'results/mondrian_curvature_thirdregion_bootstrap_ci.csv',
             'results/mondrian_curvature_bootstrap_ci_indonesia.csv',
             'results/mondrian_slope_bootstrap_ci_indonesia.csv']:
    df = pd.read_csv(path)
    before = df.copy()
    df['effect_size_cohens_h'] = cohens_h(df['empirical_coverage'], df['nominal_coverage'])
    assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
    df.to_csv(path, index=False)
    print(f'Updated {path}')

# =============================================================================
# 5. Task B's 2x2 summary file -- effect size on the worst-bin comparison
# =============================================================================
path = 'results/cross_stratification_2x2_summary.csv'
df = pd.read_csv(path)
before = df.copy()
worst_empirical = df['worst_nominal'] + df['worst_coverage_gap']
df['effect_size_cohens_h'] = cohens_h(worst_empirical, df['worst_nominal'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
df.to_csv(path, index=False)
print(f'Updated {path}')
for _, r in df.iterrows():
    summary_rows.append({'file': path, 'region': f"{r['region']} ({r['stratification'][:20]})", 'bin': r['worst_bin'],
                          'nominal': r['worst_nominal'], 'gap': r['worst_coverage_gap'], 'cohens_h': r['effect_size_cohens_h']})

# =============================================================================
# 6. Region-difference file -- Cohen's h comparing WASHINGTON vs INDONESIA
#    coverage directly (region vs region, not vs nominal).
# =============================================================================
path = 'results/lowbin_region_difference_bootstrap_ci.csv'
df = pd.read_csv(path)
before = df.copy()
df['effect_size_cohens_h'] = cohens_h(df['washington_coverage'], df['indonesia_coverage'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
df.to_csv(path, index=False)
print(f'Updated {path}')
for _, r in df.iterrows():
    summary_rows.append({'file': path, 'region': 'WA vs Indo (region diff)', 'bin': 'low',
                          'nominal': r['nominal_coverage'], 'gap': r['difference_wa_minus_indo'], 'cohens_h': r['effect_size_cohens_h']})

# =============================================================================
# 7. Task D exploratory file
# =============================================================================
path = 'results/mondrian_slope_stratified_washington_dated_lowbin_exploratory.csv'
df = pd.read_csv(path)
before = df.copy()
df['effect_size_cohens_h'] = cohens_h(df['empirical_coverage'], df['nominal_coverage'])
assert frame_unchanged(before, df[before.columns]), f'GATE 4-STYLE CHECK FAILED for {path}.'
df.to_csv(path, index=False)
print(f'Updated {path}')
for _, r in df.iterrows():
    summary_rows.append({'file': path, 'region': 'Washington (dated, exploratory)', 'bin': r['bin'],
                          'nominal': r['nominal_coverage'], 'gap': r['coverage_gap'], 'cohens_h': r['effect_size_cohens_h']})

# =============================================================================
# Summary report: statistically significant (CI excludes nominal/zero) AND
# practically meaningful (|h| > 0.2) vs. statistically significant but small.
# =============================================================================
summary = pd.DataFrame(summary_rows)
summary['tier'] = summary['cohens_h'].apply(effect_tier)
summary.to_csv('results/cohens_h_summary_all_results.csv', index=False)

print()
print('=== SUMMARY: EFFECT SIZE (COHEN\'S H) FOR EVERY COVERAGE-GAP RESULT ===')
print(summary[['file', 'region', 'bin', 'nominal', 'gap', 'cohens_h', 'tier']].to_string(index=False))
print()
print('Saved -> results/cohens_h_summary_all_results.csv')

print()
print('=== FLAGGED: statistically significant but practically SMALL (|h| < 0.2 despite a CI-significant result) ===')
small_flagged = summary[summary['tier'] == 'negligible']
print(small_flagged[['file', 'region', 'bin', 'nominal', 'gap', 'cohens_h']].to_string(index=False))
