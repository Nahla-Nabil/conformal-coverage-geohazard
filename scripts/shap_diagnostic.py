"""
SHAP diagnostic: which of the 4 common predictors is most associated with
conformal coverage failure on the Indonesia (OOD) set, at the 95% nominal
level. Extended here to also run on Washington (own output files, Indonesia's
untouched), plus a cross-region comparison specifically for the low-slope
bin.

IMPORTANT INTERPRETIVE CAUTION (per explicit instruction): a prior check
(scripts/lowbin_terrain_comparison.py) found that Indonesia's and
Washington's low-slope (<=7.079 deg) bins are statistically indistinguishable
in curvature/northness/eastness (all |Cohen's d| < 0.1, Mann-Whitney
p > 0.27 despite Washington's n=7,523 giving that test ample power to detect
even small real differences). That rules out "different terrain composition"
as the explanation for the two regions' opposite low-slope coverage results.
Given that, if the cross-region SHAP comparison below ALSO shows similar
attribution patterns, the coverage reversal is NOT explained by feature
attribution at all and a different mechanism must be sought. If SHAP
attributions DIFFER meaningfully between regions despite matched terrain,
that IS genuine evidence of model-behavior divergence under domain shift --
stated as such only because the confound was already ruled out first, not
asserted from the SHAP numbers alone.

Loads the artifacts persisted by pipeline_core.py (trained RF model +
Indonesia/Washington eval tables with standardized features, target, and
per-alpha coverage flags) rather than re-fitting anything.

This script computes numbers only -- no final figure file is written yet,
per instruction to report back before generating it.

COMPUTATIONAL NOTE (found empirically, not assumed): exact TreeExplainer SHAP
on the full Washington set (n=24,380) against this specific RF (300 trees,
mean depth ~33, up to 46, ~1,035 leaves/tree on average) did not complete in
a reasonable time -- a first attempt was left running >30 minutes, consumed
CPU time that stalled almost completely after the first few minutes, and was
killed. Tree SHAP's cost scales with (n_trees * n_leaves * depth^2) per
sample, and this forest's leaf/depth combination makes the full n=24,380 run
intractable in practice, not merely slow. This is a genuine RF-depth problem,
not a bug in the extension code (Indonesia's original n=1,486 run was never
slow, consistent with the same scaling). Fix: SHAP is computed on a
RANDOM_STATE=42 stratified random subsample of Washington's points (stratified
by covered_95, to preserve the same covered/failure ratio as the full set),
sized comfortably larger than Indonesia's own full n=1,486 -- subsampling
only affects the precision of the aggregate group-mean SHAP estimate, and
SHAP itself remains exact per sampled point. All non-SHAP Washington numbers
elsewhere in this project (coverage, Mondrian, terrain comparison) still use
the full n=24,380 set -- only this specific SHAP step is subsampled, and only
because it is computationally intractable in full, not for convenience.
"""

import numpy as np
import pandas as pd
import joblib
import shap
from scipy.stats import mannwhitneyu

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
C1 = 7.079  # low-slope tercile cutpoint (Italy-calibration-derived)
WA_SHAP_SUBSAMPLE_N = 2500  # per subsample below (full-set diagnostic, and separately the low-slope-bin one)

# ---------------------------------------------------------------------------
# 1. Load persisted model + Indonesia eval table (full Indonesia set, n=1486)
# ---------------------------------------------------------------------------
model = joblib.load('results/model_rf.joblib')
indo = pd.read_csv('results/indonesia_eval.csv')

std_cols = [f'{f}_std' for f in FEATURES]
X_indo_std = indo[std_cols].values
y_indo = indo['target'].values

assert list(model.classes_) == [0, 1]

# ---------------------------------------------------------------------------
# 2. Coverage flag at 95% nominal (already computed in pipeline_core.py)
#    "covered correctly" = true label WAS in the 95% prediction set
#    "coverage failure"  = true label was NOT in the 95% prediction set
# ---------------------------------------------------------------------------
covered = indo['covered_95'].astype(bool).values
n_covered = covered.sum()
n_miss = (~covered).sum()
print(f'=== GROUP SIZES (95% nominal level, full Indonesia set n={len(indo)}) ===')
print(f'covered correctly : {n_covered}  ({n_covered/len(indo):.4f})')
print(f'coverage failure   : {n_miss}  ({n_miss/len(indo):.4f})')
print()

# ---------------------------------------------------------------------------
# 3. SHAP values (TreeExplainer, exact for RandomForestClassifier)
#    Explaining P(target=1) i.e. class-1 (landslide presence) output.
# ---------------------------------------------------------------------------
explainer = shap.TreeExplainer(model)
raw_shap = explainer.shap_values(X_indo_std)

# Handle both shap API shapes: list[class][n,features] (older) or
# array (n, features, classes) (newer shap versions).
if isinstance(raw_shap, list):
    shap_class1 = raw_shap[1]
elif raw_shap.ndim == 3:
    shap_class1 = raw_shap[:, :, 1]
else:
    shap_class1 = raw_shap  # already (n, features) for a single-output explainer

shap_df = pd.DataFrame(shap_class1, columns=FEATURES)
shap_df['covered_95'] = covered

# sanity check: additivity (base_value + sum(shap) ~= predicted prob of class 1)
base_value = explainer.expected_value
base_value = base_value[1] if hasattr(base_value, '__len__') else base_value
reconstructed = base_value + shap_class1.sum(axis=1)
actual_proba = indo['proba_class1'].values
max_add_err = np.max(np.abs(reconstructed - actual_proba))
print(f'SHAP additivity check: max |reconstructed - actual predicted prob| = {max_add_err:.6f}')
print()

# ---------------------------------------------------------------------------
# 4. Compare SHAP distributions: covered-correctly group vs coverage-failure group
# ---------------------------------------------------------------------------
rows = []
for feat in FEATURES:
    vals_cov = shap_df.loc[shap_df['covered_95'], feat].values
    vals_miss = shap_df.loc[~shap_df['covered_95'], feat].values

    mean_abs_cov = np.abs(vals_cov).mean()
    mean_abs_miss = np.abs(vals_miss).mean()
    mean_signed_cov = vals_cov.mean()
    mean_signed_miss = vals_miss.mean()

    # Mann-Whitney U test on |SHAP| distributions between the two groups
    u_stat, p_val = mannwhitneyu(np.abs(vals_cov), np.abs(vals_miss), alternative='two-sided')

    rows.append({
        'feature': feat,
        'mean_abs_shap_covered': mean_abs_cov,
        'mean_abs_shap_miss': mean_abs_miss,
        'abs_diff': mean_abs_miss - mean_abs_cov,
        'ratio_miss_over_covered': mean_abs_miss / mean_abs_cov if mean_abs_cov > 0 else np.nan,
        'mean_signed_shap_covered': mean_signed_cov,
        'mean_signed_shap_miss': mean_signed_miss,
        'mannwhitney_p': p_val,
    })

summary = pd.DataFrame(rows).sort_values('abs_diff', key=lambda s: s.abs(), ascending=False)
print('=== MEAN |SHAP| PER FEATURE, BY COVERAGE GROUP (95% nominal) ===')
print(summary.to_string(index=False))
print()

top_feature = summary.iloc[0]['feature']
print(f'--> Feature with the largest |mean|SHAP|| gap between groups: {top_feature}')
print()

# ---------------------------------------------------------------------------
# 5. Raw feature-value context for the two groups (helps interpret the SHAP gap)
# ---------------------------------------------------------------------------
print('=== RAW FEATURE VALUES BY GROUP (for context) ===')
raw_compare = indo.groupby(indo['covered_95'].map({True: 'covered', False: 'coverage_failure'}))[FEATURES].agg(['mean', 'std'])
print(raw_compare)
print()

# ---------------------------------------------------------------------------
# 6. Persist SHAP values + grouping for the plotting step (not yet plotted)
# ---------------------------------------------------------------------------
shap_out = shap_df.copy()
for feat in FEATURES:
    shap_out[f'{feat}_raw'] = indo[feat].values
shap_out['target'] = y_indo
shap_out['proba_class1'] = indo['proba_class1'].values
shap_out.to_csv('results/shap_indonesia.csv', index=False)
summary.to_csv('results/shap_group_comparison_95.csv', index=False)
print('Saved -> results/shap_indonesia.csv, results/shap_group_comparison_95.csv')
print('(No figure file generated yet, per instruction to report back first.)')
print()

# =============================================================================
# WASHINGTON EXTENSION -- identical methodology, own output files (Indonesia's
# results/shap_indonesia.csv and results/shap_group_comparison_95.csv above
# are untouched by anything below). SHAP computed on a stratified subsample --
# see COMPUTATIONAL NOTE in the module docstring for why.
# =============================================================================
wa_full = pd.read_csv('results/thirdregion_eval.csv')

wa_covered_full = wa_full['covered_95'].astype(bool).values
n_wa_covered_full = wa_covered_full.sum()
n_wa_miss_full = (~wa_covered_full).sum()
print(f'=== GROUP SIZES (95% nominal level, FULL Washington set n={len(wa_full)}, exact, no subsampling) ===')
print(f'covered correctly : {n_wa_covered_full}  ({n_wa_covered_full/len(wa_full):.4f})')
print(f'coverage failure   : {n_wa_miss_full}  ({n_wa_miss_full/len(wa_full):.4f})')
print()

# Stratified subsample for SHAP only, preserving the exact covered/failure ratio above.
# (Manual mask-based split rather than groupby().apply() -- newer pandas can
# silently drop the grouping column from what's passed to the apply function.)
wa_group_cov = wa_full[wa_covered_full]
wa_group_miss = wa_full[~wa_covered_full]
n_sub_cov = min(len(wa_group_cov), max(1, round(WA_SHAP_SUBSAMPLE_N * len(wa_group_cov) / len(wa_full))))
n_sub_miss = min(len(wa_group_miss), max(1, round(WA_SHAP_SUBSAMPLE_N * len(wa_group_miss) / len(wa_full))))
wa = pd.concat([
    wa_group_cov.sample(n=n_sub_cov, random_state=RANDOM_STATE),
    wa_group_miss.sample(n=n_sub_miss, random_state=RANDOM_STATE),
]).reset_index(drop=True)
X_wa_std = wa[std_cols].values
y_wa = wa['target'].values

wa_covered = wa['covered_95'].astype(bool).values
n_wa_covered = wa_covered.sum()
n_wa_miss = (~wa_covered).sum()
print(f'=== GROUP SIZES (95% nominal level, SHAP SUBSAMPLE n={len(wa)}, stratified, RANDOM_STATE={RANDOM_STATE}) ===')
print(f'covered correctly : {n_wa_covered}  ({n_wa_covered/len(wa):.4f}, full-set ratio {n_wa_covered_full/len(wa_full):.4f})')
print(f'coverage failure   : {n_wa_miss}  ({n_wa_miss/len(wa):.4f}, full-set ratio {n_wa_miss_full/len(wa_full):.4f})')
print()

raw_shap_wa = explainer.shap_values(X_wa_std)  # same explainer, same trained (Italy-only) model
if isinstance(raw_shap_wa, list):
    shap_class1_wa = raw_shap_wa[1]
elif raw_shap_wa.ndim == 3:
    shap_class1_wa = raw_shap_wa[:, :, 1]
else:
    shap_class1_wa = raw_shap_wa

shap_df_wa = pd.DataFrame(shap_class1_wa, columns=FEATURES)
shap_df_wa['covered_95'] = wa_covered

reconstructed_wa = base_value + shap_class1_wa.sum(axis=1)
actual_proba_wa = wa['proba_class1'].values
max_add_err_wa = np.max(np.abs(reconstructed_wa - actual_proba_wa))
print(f'SHAP additivity check (Washington): max |reconstructed - actual predicted prob| = {max_add_err_wa:.6f}')
print()

rows_wa = []
for feat in FEATURES:
    vals_cov = shap_df_wa.loc[shap_df_wa['covered_95'], feat].values
    vals_miss = shap_df_wa.loc[~shap_df_wa['covered_95'], feat].values
    mean_abs_cov = np.abs(vals_cov).mean()
    mean_abs_miss = np.abs(vals_miss).mean()
    u_stat, p_val = mannwhitneyu(np.abs(vals_cov), np.abs(vals_miss), alternative='two-sided')
    rows_wa.append({
        'feature': feat,
        'mean_abs_shap_covered': mean_abs_cov,
        'mean_abs_shap_miss': mean_abs_miss,
        'abs_diff': mean_abs_miss - mean_abs_cov,
        'ratio_miss_over_covered': mean_abs_miss / mean_abs_cov if mean_abs_cov > 0 else np.nan,
        'mean_signed_shap_covered': vals_cov.mean(),
        'mean_signed_shap_miss': vals_miss.mean(),
        'mannwhitney_p': p_val,
    })
summary_wa = pd.DataFrame(rows_wa).sort_values('abs_diff', key=lambda s: s.abs(), ascending=False)
print('=== MEAN |SHAP| PER FEATURE, BY COVERAGE GROUP -- WASHINGTON (95% nominal) ===')
print(summary_wa.to_string(index=False))
print()
top_feature_wa = summary_wa.iloc[0]['feature']
print(f'--> Washington: feature with the largest |mean|SHAP|| gap between groups: {top_feature_wa}')
print(f'--> (Indonesia, for comparison, was: {top_feature})')
print()

shap_out_wa = shap_df_wa.copy()
for feat in FEATURES:
    shap_out_wa[f'{feat}_raw'] = wa[feat].values
shap_out_wa['target'] = y_wa
shap_out_wa['proba_class1'] = wa['proba_class1'].values
shap_out_wa.to_csv('results/shap_washington.csv', index=False)
summary_wa.to_csv('results/shap_group_comparison_95_washington.csv', index=False)
print('Saved -> results/shap_washington.csv, results/shap_group_comparison_95_washington.csv')
print()

# =============================================================================
# CROSS-REGION LOW-SLOPE-BIN SHAP COMPARISON -- the actual test for
# "genuine model-behavior divergence" vs "no divergence found here either".
# Restricts BOTH regions' SHAP values to the same slope-matched bin
# (slope <= 7.079, the Italy-calibration cutpoint used throughout) and
# compares mean |SHAP| and mean signed SHAP per feature between regions,
# using the same Mann-Whitney + Cohen's d approach as the terrain-composition
# confound check, for direct methodological consistency.
#
# Uses a DEDICATED subsample drawn straight from Washington's low-slope bin
# (not whatever fraction happened to land there in the general-diagnostic
# subsample above) -- so this comparison's sample size and composition are
# purpose-built and controlled, not incidental.
# =============================================================================
indo_low_mask = indo['slope'].values <= C1
wa_full_low = wa_full[wa_full['slope'] <= C1].reset_index(drop=True)
wa_low_n_full = len(wa_full_low)
wa_low_subsample_n = min(wa_low_n_full, WA_SHAP_SUBSAMPLE_N)
wa_low = wa_full_low.sample(n=wa_low_subsample_n, random_state=RANDOM_STATE).reset_index(drop=True)

print(f'=== CROSS-REGION LOW-SLOPE BIN (<= {C1} deg) SHAP COMPARISON ===')
print(f'Indonesia low-slope n={indo_low_mask.sum()} (exact, full set)   '
      f'Washington low-slope n={wa_low_n_full} full / n={len(wa_low)} SHAP subsample (RANDOM_STATE={RANDOM_STATE})')
print('(Prior check, scripts/lowbin_terrain_comparison.py: curvature/northness/eastness distributions '
      'in this same bin are statistically indistinguishable between regions -- all |Cohen\'s d| < 0.1, '
      'Mann-Whitney p > 0.27. So any SHAP difference found here is NOT attributable to different terrain '
      'composition within the bin.)')
print()

raw_shap_wa_low = explainer.shap_values(wa_low[std_cols].values)
if isinstance(raw_shap_wa_low, list):
    shap_wa_low = raw_shap_wa_low[1]
elif raw_shap_wa_low.ndim == 3:
    shap_wa_low = raw_shap_wa_low[:, :, 1]
else:
    shap_wa_low = raw_shap_wa_low
shap_df_wa_low = pd.DataFrame(shap_wa_low, columns=FEATURES)

rows_cross = []
for feat in FEATURES:
    a = shap_df.loc[indo_low_mask, feat].values      # Indonesia, low-slope bin (full, n=167)
    b = shap_df_wa_low[feat].values                  # Washington, low-slope bin (dedicated subsample)
    u_stat, p_val = mannwhitneyu(a, b, alternative='two-sided')
    pooled_std = np.sqrt(((len(a) - 1) * a.std(ddof=1)**2 + (len(b) - 1) * b.std(ddof=1)**2) / (len(a) + len(b) - 2))
    d = (b.mean() - a.mean()) / pooled_std if pooled_std > 0 else np.nan
    rows_cross.append({
        'feature': feat,
        'indo_low_mean_signed_shap': a.mean(), 'indo_low_mean_abs_shap': np.abs(a).mean(),
        'wa_low_mean_signed_shap': b.mean(), 'wa_low_mean_abs_shap': np.abs(b).mean(),
        'mannwhitney_p': p_val, 'cohens_d_wa_minus_indo': d,
    })
cross_summary = pd.DataFrame(rows_cross)
print(cross_summary.to_string(index=False))
print()
for _, r in cross_summary.iterrows():
    d = abs(r['cohens_d_wa_minus_indo'])
    tier = 'negligible' if d < 0.2 else ('small' if d < 0.5 else ('medium' if d < 0.8 else 'large'))
    print(f"  {r['feature']:10s}: d={r['cohens_d_wa_minus_indo']:+.3f} ({tier}); Mann-Whitney p={r['mannwhitney_p']:.2e}")
print()
cross_summary.to_csv('results/shap_lowbin_cross_region_comparison.csv', index=False)
print('Saved -> results/shap_lowbin_cross_region_comparison.csv')
