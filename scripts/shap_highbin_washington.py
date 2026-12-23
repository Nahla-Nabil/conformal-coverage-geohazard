"""
Lightweight characterization of Washington's high-slope bin (> 10.803 deg)
90%-nominal under-coverage (-0.86 points, CI-confirmed: [0.8864, 0.8965]
excludes nominal). Same covered-vs-failure SHAP methodology as
shap_diagnostic.py's main diagnostic, restricted to the high bin.

IMPORTANT FIX (caught before reporting, not after): the CI-confirmed -0.86pp
gap was computed under MONDRIAN's per-bin threshold
(mondrian_slope_stratified.py: q_hat=0.723333 for the high bin at 90%
nominal, from Italy calibration). thirdregion_eval.csv's own `covered_90`
column uses the POOLED GLOBAL threshold instead (a different, larger
calibration set spanning all bins) -- a different failure set entirely
(88.75% vs the Mondrian-based 89.14%). Grouping by the wrong threshold's
failure set would characterize the wrong effect. This script recomputes
`covered` directly from the Mondrian per-bin q_hat, not the eval CSV's
pooled-threshold column.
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
std_cols = [f'{f}_std' for f in FEATURES]
C2 = 10.803
Q_HAT_HIGH_90 = 0.7233333333333334  # Mondrian per-bin q_hat, high bin, 90% nominal (Italy cal, from mondrian_slope_stratified.csv)
SHAP_SUBSAMPLE_N = 2500

model = joblib.load('results/model_rf.joblib')
explainer = shap.TreeExplainer(model)

wa_full = pd.read_csv('results/thirdregion_eval.csv')
wa_high_full = wa_full[wa_full['slope'] > C2].reset_index(drop=True)
print(f'Washington high-slope bin: n={len(wa_high_full)} (full set)')

# Mondrian-correct coverage flag: proba_true >= (1 - q_hat), using the
# per-bin q_hat above -- NOT the eval CSV's pooled-threshold covered_90 column.
proba_true = np.where(wa_high_full['target'] == 1, wa_high_full['proba_class1'], 1 - wa_high_full['proba_class1'])
covered_full = (proba_true >= (1 - Q_HAT_HIGH_90))
wa_high_full['covered_mondrian_90'] = covered_full  # distinct name -- do NOT confuse with the pre-existing pooled-threshold covered_90 column
n_cov_full, n_miss_full = covered_full.sum(), (~covered_full).sum()
print(f'covered (Mondrian per-bin q_hat={Q_HAT_HIGH_90:.4f}) : {n_cov_full}  ({n_cov_full/len(wa_high_full):.4f}, '
      f'expect ~0.8914 matching mondrian_slope_stratified.csv)')
print(f'coverage failure                                  : {n_miss_full}  ({n_miss_full/len(wa_high_full):.4f})')
print()

# Stratified subsample (by the Mondrian-correct covered flag) for SHAP --
# same disclosed approach as the main diagnostic; full high bin (n~14,451) is
# again too large for exact TreeExplainer on this forest.
if len(wa_high_full) > SHAP_SUBSAMPLE_N:
    grp_cov = wa_high_full[covered_full]
    grp_miss = wa_high_full[~covered_full]
    n_sub_cov = min(len(grp_cov), max(1, round(SHAP_SUBSAMPLE_N * len(grp_cov) / len(wa_high_full))))
    n_sub_miss = min(len(grp_miss), max(1, round(SHAP_SUBSAMPLE_N * len(grp_miss) / len(wa_high_full))))
    wa_high = pd.concat([
        grp_cov.sample(n=n_sub_cov, random_state=RANDOM_STATE),
        grp_miss.sample(n=n_sub_miss, random_state=RANDOM_STATE),
    ]).reset_index(drop=True)
    print(f'Subsampled for SHAP: n={len(wa_high)} (RANDOM_STATE={RANDOM_STATE}, stratified by Mondrian-correct coverage)')
else:
    wa_high = wa_high_full
    print(f'Full high bin small enough for exact SHAP: n={len(wa_high)}')
print()

covered = wa_high['covered_mondrian_90'].astype(bool).values
raw_shap = explainer.shap_values(wa_high[std_cols].values)
if isinstance(raw_shap, list):
    shap_class1 = raw_shap[1]
elif raw_shap.ndim == 3:
    shap_class1 = raw_shap[:, :, 1]
else:
    shap_class1 = raw_shap
shap_df = pd.DataFrame(shap_class1, columns=FEATURES)
shap_df['covered_90'] = covered

rows = []
for feat in FEATURES:
    vals_cov = shap_df.loc[shap_df['covered_90'], feat].values
    vals_miss = shap_df.loc[~shap_df['covered_90'], feat].values
    mean_abs_cov = np.abs(vals_cov).mean()
    mean_abs_miss = np.abs(vals_miss).mean()
    u_stat, p_val = mannwhitneyu(np.abs(vals_cov), np.abs(vals_miss), alternative='two-sided')
    rows.append({
        'feature': feat,
        'mean_abs_shap_covered': mean_abs_cov,
        'mean_abs_shap_miss': mean_abs_miss,
        'abs_diff': mean_abs_miss - mean_abs_cov,
        'mean_signed_shap_covered': vals_cov.mean(),
        'mean_signed_shap_miss': vals_miss.mean(),
        'mannwhitney_p': p_val,
    })
summary = pd.DataFrame(rows).sort_values('abs_diff', key=lambda s: s.abs(), ascending=False)
print('=== HIGH-SLOPE BIN (Washington, > 10.803 deg): MEAN |SHAP| BY COVERAGE_90 OUTCOME ===')
print(summary.to_string(index=False))
print()
print(f"--> Dominant driver: {summary.iloc[0]['feature']}")
print()

raw_compare = wa_high.groupby(wa_high['covered_mondrian_90'].map({True: 'covered', False: 'coverage_failure'}))[FEATURES].agg(['mean', 'std'])
print('=== RAW FEATURE VALUES BY GROUP (context) ===')
print(raw_compare)
print()

summary.to_csv('results/shap_highbin_washington_comparison.csv', index=False)
print('Saved -> results/shap_highbin_washington_comparison.csv')
