"""
Task 5 supplement (verification request, 2026-08-26): SHAP characterization
of Washington's LOW-SLOPE bin specifically -- covered vs. coverage-failure,
at 95% nominal (the headline 97.0% figure) and 90% nominal, using the
Mondrian per-bin q_hat (not the pooled global threshold in thirdregion_eval
.csv's covered_95/covered_90 columns, which would identify a different,
wrong failure set for this bin -- same fix already established and
disclosed in shap_highbin_washington.py for the high bin).

This is narrower than (and a supplement to, not a replacement for) the
already-existing results/shap_group_comparison_95_washington.csv (whole-
Washington covered-vs-failure, which already mirrors Indonesia's Table 4
methodology exactly) and results/shap_lowbin_cross_region_comparison.csv
(Washington-low-bin-vs-Indonesia-low-bin, cross-region). Purpose here:
within Washington's own low bin, does any feature distinguish the covered
majority from the minority still missing coverage -- directly relevant to
whether the bin's heavy full-two-class-set rate (Task 1) is feature-driven
hedging or undifferentiated/uniform hedging.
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
C1 = 7.078829922199999
Q_HAT_LOW_90 = 0.7266666666666667   # Mondrian per-bin q_hat, low bin, 90% nominal (from mondrian_slope_stratified.csv)
Q_HAT_LOW_95 = 0.8200000000000001   # Mondrian per-bin q_hat, low bin, 95% nominal
SHAP_SUBSAMPLE_N = 2500

model = joblib.load('results/model_rf.joblib')
explainer = shap.TreeExplainer(model)
base_value = explainer.expected_value
base_value = base_value[1] if hasattr(base_value, '__len__') else base_value

wa_full = pd.read_csv('results/thirdregion_eval.csv')
wa_low_full = wa_full[wa_full['slope'] <= C1].reset_index(drop=True)
print(f'Washington low-slope bin: n={len(wa_low_full)} (full set, expect 7523)')
assert len(wa_low_full) == 7523
print()

proba_true = np.where(wa_low_full['target'] == 1, wa_low_full['proba_class1'], 1 - wa_low_full['proba_class1'])

all_summaries = {}
for nominal_pct, q_hat in [(90, Q_HAT_LOW_90), (95, Q_HAT_LOW_95)]:
    covered_full = proba_true >= (1 - q_hat)
    n_cov, n_miss = int(covered_full.sum()), int((~covered_full).sum())
    print(f'=== LOW BIN @ {nominal_pct}% nominal (Mondrian q_hat={q_hat:.4f}) ===')
    print(f'covered: {n_cov} ({n_cov/len(wa_low_full):.4f}, expect ~{"0.9696" if nominal_pct==95 else "0.9192"} '
          f'matching mondrian_slope_stratified.csv wa_empirical_coverage)')
    print(f'failure: {n_miss} ({n_miss/len(wa_low_full):.4f})')

    wa_low = wa_low_full.copy()
    wa_low['covered'] = covered_full
    if len(wa_low) > SHAP_SUBSAMPLE_N:
        grp_cov = wa_low[covered_full]
        grp_miss = wa_low[~covered_full]
        n_sub_cov = min(len(grp_cov), max(1, round(SHAP_SUBSAMPLE_N * len(grp_cov) / len(wa_low))))
        n_sub_miss = min(len(grp_miss), max(1, round(SHAP_SUBSAMPLE_N * len(grp_miss) / len(wa_low))))
        wa_low_sub = pd.concat([
            grp_cov.sample(n=n_sub_cov, random_state=RANDOM_STATE),
            grp_miss.sample(n=n_sub_miss, random_state=RANDOM_STATE),
        ]).reset_index(drop=True)
        print(f'Subsampled for SHAP: n={len(wa_low_sub)} (RANDOM_STATE={RANDOM_STATE}, stratified by coverage)')
    else:
        wa_low_sub = wa_low
        print(f'Full low bin small enough for exact SHAP: n={len(wa_low_sub)}')

    covered_sub = wa_low_sub['covered'].astype(bool).values
    raw_shap = explainer.shap_values(wa_low_sub[std_cols].values)
    if isinstance(raw_shap, list):
        shap_class1 = raw_shap[1]
    elif raw_shap.ndim == 3:
        shap_class1 = raw_shap[:, :, 1]
    else:
        shap_class1 = raw_shap

    reconstructed = base_value + shap_class1.sum(axis=1)
    actual = wa_low_sub['proba_class1'].values
    max_add_err = np.max(np.abs(reconstructed - actual))
    print(f'SHAP additivity check: max |reconstructed - actual| = {max_add_err:.6f}')
    assert max_add_err < 1e-4, 'ADDITIVITY CHECK FAILED -- STOPPING.'

    shap_df = pd.DataFrame(shap_class1, columns=FEATURES)
    shap_df['covered'] = covered_sub

    rows = []
    for feat in FEATURES:
        vals_cov = shap_df.loc[shap_df['covered'], feat].values
        vals_miss = shap_df.loc[~shap_df['covered'], feat].values
        mean_abs_cov = np.abs(vals_cov).mean()
        mean_abs_miss = np.abs(vals_miss).mean()
        u_stat, p_val = mannwhitneyu(np.abs(vals_cov), np.abs(vals_miss), alternative='two-sided')
        rows.append({
            'nominal_coverage': nominal_pct / 100,
            'feature': feat,
            'mean_abs_shap_covered': mean_abs_cov,
            'mean_abs_shap_miss': mean_abs_miss,
            'abs_diff': mean_abs_miss - mean_abs_cov,
            'mean_signed_shap_covered': vals_cov.mean(),
            'mean_signed_shap_miss': vals_miss.mean(),
            'mannwhitney_p': p_val,
        })
    summary = pd.DataFrame(rows).sort_values('abs_diff', key=lambda s: s.abs(), ascending=False)
    print(summary.to_string(index=False))
    print(f"--> Dominant driver within low bin @ {nominal_pct}%: {summary.iloc[0]['feature']}")
    print()
    all_summaries[nominal_pct] = summary

combined = pd.concat(all_summaries.values(), ignore_index=True)
combined.to_csv('results/shap_lowbin_washington_internal.csv', index=False)
print('Saved -> results/shap_lowbin_washington_internal.csv')
