"""
SHAP characterization of Washington's false negatives SPECIFICALLY -- not
the general covered-vs-failure comparison shap_diagnostic.py already
computed, which pools BOTH failure types together (688 false negatives,
target=1, WITH 469 false-positive-style failures, target=0 -- see
false_negative_mechanism_comparison.py's Sanity Check 1). That pooled
comparison cannot say whether curvature (Washington's region-wide dominant
driver) or slope (Indonesia's driver) is actually what's driving THIS
specific false-negative pattern, since the two failure types could easily
be driven by different features and average out in the pooled group.

The existing general Washington SHAP subsample (results/shap_washington.csv,
n=2,500, stratified by covered_95 only) contains just 73 false-negative
points by chance -- too few and not purpose-drawn for an independent
characterization. Per this project's own established precedent
(shap_highbin_washington.py, shap_lowbin_slope_matched.py both computed
FRESH, purpose-sized subsamples for their specific subgroups rather than
reusing the general sample), this script does the same: exact TreeExplainer
SHAP on the FULL false-negative population (n=688, small enough for exact
computation, comparable cost to Indonesia's original n=1,486 run) plus a
RANDOM_STATE=42 sample of n=2,500 from the correctly-covered target=1
population (matching the established WA_SHAP_SUBSAMPLE_N convention) as
the comparison group.
"""

import numpy as np
import pandas as pd
import joblib
import shap
from scipy.stats import mannwhitneyu

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
COMPARISON_SAMPLE_N = 2500  # matches WA_SHAP_SUBSAMPLE_N convention elsewhere in this project

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Load model + Washington eval table
# ---------------------------------------------------------------------------
model = joblib.load('results/rf_model_italy.joblib')
assert list(model.classes_) == [0, 1]
wa = pd.read_csv('results/thirdregion_eval.csv')

std_cols = [f'{f}_std' for f in FEATURES]
wa_fn = wa[(wa['covered_95'] == False) & (wa[TARGET] == 1)].reset_index(drop=True)
wa_covered_pool = wa[(wa['covered_95'] == True) & (wa[TARGET] == 1)]
wa_covered_sample = wa_covered_pool.sample(n=COMPARISON_SAMPLE_N, random_state=RANDOM_STATE).reset_index(drop=True)

print(f'False negatives (full population): n={len(wa_fn)}')
print(f'Correctly-covered comparison sample: n={len(wa_covered_sample)} (of {len(wa_covered_pool)} available)')
print()

X_fn = wa_fn[std_cols].values
X_cov = wa_covered_sample[std_cols].values

explainer = shap.TreeExplainer(model)

print('Computing exact TreeExplainer SHAP for false-negative group (n=688)...')
raw_shap_fn = explainer.shap_values(X_fn)
shap_fn = raw_shap_fn[:, :, 1] if (hasattr(raw_shap_fn, 'ndim') and raw_shap_fn.ndim == 3) else (
    raw_shap_fn[1] if isinstance(raw_shap_fn, list) else raw_shap_fn)
print('Done.')

print('Computing exact TreeExplainer SHAP for correctly-covered comparison sample (n=2500)...')
raw_shap_cov = explainer.shap_values(X_cov)
shap_cov = raw_shap_cov[:, :, 1] if (hasattr(raw_shap_cov, 'ndim') and raw_shap_cov.ndim == 3) else (
    raw_shap_cov[1] if isinstance(raw_shap_cov, list) else raw_shap_cov)
print('Done.')
print()

# ---------------------------------------------------------------------------
# Additivity check (same standard this project uses everywhere SHAP is
# computed, before trusting anything downstream)
# ---------------------------------------------------------------------------
base_val = explainer.expected_value
base_val = base_val[1] if isinstance(base_val, (list, np.ndarray)) and np.ndim(base_val) > 0 else base_val
proba_fn_pred = base_val + shap_fn.sum(axis=1)
proba_fn_actual = wa_fn['proba_class1'].values
max_add_err = np.abs(proba_fn_pred - proba_fn_actual).max()
print(f'SHAP additivity check (Washington FN group): max |reconstructed - actual predicted prob| = {max_add_err:.6f}')
assert max_add_err < 1e-4, 'ADDITIVITY CHECK FAILED -- STOPPING, do not trust downstream SHAP numbers.'
print()

# ---------------------------------------------------------------------------
# Mean |SHAP| per feature, FN vs correctly-covered comparison sample
# ---------------------------------------------------------------------------
rows = []
for i, feat in enumerate(FEATURES):
    abs_fn = np.abs(shap_fn[:, i])
    abs_cov = np.abs(shap_cov[:, i])
    u, p = mannwhitneyu(abs_fn, abs_cov, alternative='two-sided')
    rows.append({
        'feature': feat,
        'mean_abs_shap_fn': abs_fn.mean(), 'mean_abs_shap_covered': abs_cov.mean(),
        'abs_diff': abs_fn.mean() - abs_cov.mean(),
        'ratio_fn_over_covered': abs_fn.mean() / abs_cov.mean(),
        'mean_signed_shap_fn': shap_fn[:, i].mean(), 'mean_signed_shap_covered': shap_cov[:, i].mean(),
        'mannwhitney_p': p,
    })

summary = pd.DataFrame(rows).sort_values('abs_diff', ascending=False).reset_index(drop=True)
print('=== MEAN |SHAP| BY FEATURE: Washington false negatives vs. correctly-covered comparison sample ===')
print(summary.to_string(index=False))
print()
top_feature = summary.iloc[0]['feature']
print(f'--> Feature with the largest |mean|SHAP|| gap for Washington\'s FALSE NEGATIVES specifically: {top_feature}')
print(f'    (For comparison: Washington\'s region-wide dominant driver, from the general covered-vs-failure '
      f'comparison pooling both failure types, was curvature. Indonesia\'s false-negative-specific driver, '
      f'from the original shap_diagnostic.py cross-region low-slope comparison, was slope.)')
print()

summary.to_csv('results/washington_falsenegative_shap.csv', index=False)
print('Saved -> results/washington_falsenegative_shap.csv')
