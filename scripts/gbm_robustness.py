"""
Task 3: robustness check with a second base classifier (Gradient Boosting)
to test whether the coverage collapse is a property of conformal prediction
under domain shift, or an artifact of Random Forest specifically. Extended
here to Washington (explicit third branch, mirroring exactly how
pipeline_core.py and mondrian_slope_stratified.py were extended -- not a
refactor), to test whether the low-slope non-replication finding also holds
under GBM, not just RF.

Copies the exact data-loading / feature-standardization / train_test_split
blocks from the RF pipeline (pipeline_core.py) verbatim; swaps only the
classifier for GradientBoostingClassifier(random_state=42) with scikit-learn
defaults (no additional hyperparameter tuning performed -- 5-fold CV Brier
score is still reported for direct comparison to the existing LR=0.24485 /
RF=0.23458 numbers).

Output file convention for this extension, per explicit instruction: the
original 2-region results/gbm_robustness_coverage.csv is left untouched (not
re-written) -- a Gate 4 check compares this run's freshly-computed
Italy/Indonesia numbers against the git-committed baseline instead of
re-saving over it. The full 3-region table (Italy/Indonesia unchanged +
new Washington rows) goes to a new file, results/gbm_robustness_coverage_3region.csv.
"""

import io
import subprocess

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from scipy.stats import mannwhitneyu

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [0.10, 0.05]

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Verbatim data-loading / split / standardization blocks (from pipeline_core.py)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)
washington = df[df['region'] == 'USA-WA'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

italy_scaler = StandardScaler().fit(ita_train[FEATURES])
X_train = italy_scaler.transform(ita_train[FEATURES])
X_cal = italy_scaler.transform(ita_cal[FEATURES])
X_test = italy_scaler.transform(ita_test[FEATURES])

indonesia_scaler = StandardScaler().fit(indonesia[FEATURES])
X_indo = indonesia_scaler.transform(indonesia[FEATURES])

washington_scaler = StandardScaler().fit(washington[FEATURES])
X_wa = washington_scaler.transform(washington[FEATURES])

y_train = ita_train[TARGET].values
y_cal = ita_cal[TARGET].values
y_test = ita_test[TARGET].values
y_indo = indonesia[TARGET].values
y_wa = washington[TARGET].values

# ---------------------------------------------------------------------------
# GBM: default hyperparameters, 5-fold CV Brier score reported for comparison
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
gbm = GradientBoostingClassifier(random_state=RANDOM_STATE)
gbm_proba_cv = cross_val_predict(gbm, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
gbm_brier = brier_score_loss(y_train, gbm_proba_cv)

print('=== MODEL SELECTION CONTEXT (5-fold CV Brier score, Italy train) ===')
print(f'Logistic Regression (existing) : 0.24485')
print(f'Random Forest       (existing) : 0.23458')
print(f'Gradient Boosting   (this run) : {gbm_brier:.5f}  (sklearn defaults, no tuning)')
print()

gbm.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# Split conformal calibration (LAC, identical formula to pipeline_core.py)
# ---------------------------------------------------------------------------
def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')

def prediction_sets(proba, q_hat):
    return proba >= (1 - q_hat)

def evaluate(proba, y_true, q_hat):
    incl = prediction_sets(proba, q_hat)
    set_sizes = incl.sum(axis=1)
    covered = incl[np.arange(len(y_true)), y_true.astype(int)]
    return {
        'n_total': len(y_true),
        'n_covered': int(covered.sum()),
        'empirical_coverage': covered.mean(),
        'avg_set_size': set_sizes.mean(),
        'set_size_dist': {s: int((set_sizes == s).sum()) for s in [0, 1, 2]},
    }

proba_cal = gbm.predict_proba(X_cal)
assert list(gbm.classes_) == [0, 1]
scores_cal = 1 - proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]

proba_test = gbm.predict_proba(X_test)
proba_indo = gbm.predict_proba(X_indo)
proba_wa = gbm.predict_proba(X_wa)

results = []
for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    res_test = evaluate(proba_test, y_test, q_hat)
    res_indo = evaluate(proba_indo, y_indo, q_hat)
    results.append({'nominal_coverage': nominal, 'q_hat': q_hat, 'dataset': 'Italy test (in-distribution)', **res_test})
    results.append({'nominal_coverage': nominal, 'q_hat': q_hat, 'dataset': 'Indonesia (out-of-distribution)', **res_indo})

# Washington appended in a separate loop, same convention as pipeline_core.py,
# so the first 4 rows (Gate 4-checked below) keep their original order/values.
for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    res_wa = evaluate(proba_wa, y_wa, q_hat)
    results.append({'nominal_coverage': nominal, 'q_hat': q_hat, 'dataset': 'Washington (out-of-distribution)', **res_wa})

results_df = pd.DataFrame(results)
results_df['coverage_gap'] = results_df['empirical_coverage'] - results_df['nominal_coverage']

print('=== GBM COVERAGE RESULTS (3 regions) ===')
print(results_df[['nominal_coverage', 'dataset', 'n_total', 'n_covered', 'empirical_coverage',
                   'coverage_gap', 'avg_set_size']].to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Sanity check: Italy in-distribution coverage must be >= nominal at both
# levels before trusting the Indonesia/Washington numbers.
# ---------------------------------------------------------------------------
italy_rows = results_df[results_df['dataset'] == 'Italy test (in-distribution)']
sanity_ok = (italy_rows['empirical_coverage'] >= italy_rows['nominal_coverage']).all()
print(f'SANITY CHECK: Italy in-distribution coverage >= nominal at both levels? {sanity_ok}')
if not sanity_ok:
    raise SystemExit('SANITY CHECK FAILED -- GBM in-distribution coverage below nominal; STOPPING, do not trust Indonesia/Washington numbers.')
print('SANITY CHECK PASSED.')
print()

# ---------------------------------------------------------------------------
# GATE 4 REGRESSION CHECK -- Italy/Indonesia rows must be unchanged vs. the
# git-committed 2-region baseline. The original file is NOT re-written here
# (kept untouched per instruction); only the 3-region file is saved below.
# ---------------------------------------------------------------------------
try:
    old_csv_text = subprocess.run(
        ['git', 'show', 'HEAD:results/gbm_robustness_coverage.csv'],
        capture_output=True, text=True, check=True,
    ).stdout
except subprocess.CalledProcessError as e:
    raise SystemExit(f'GATE 4 CHECK COULD NOT RUN -- failed to read committed baseline: {e.stderr}. STOPPING.')

old_df = pd.read_csv(io.StringIO(old_csv_text))
new_2region = results_df[results_df['dataset'].isin(
    ['Italy test (in-distribution)', 'Indonesia (out-of-distribution)']
)].reset_index(drop=True)
merged = old_df.merge(new_2region, on=['nominal_coverage', 'dataset'], suffixes=('_old', '_new'), how='outer', indicator=True)
unmatched = merged[merged['_merge'] != 'both']
print('=== GATE 4 REGRESSION CHECK (Italy/Indonesia GBM numbers vs. committed gbm_robustness_coverage.csv) ===')
if len(unmatched) > 0:
    print(unmatched)
    raise SystemExit('GATE 4 REGRESSION FAILED -- row mismatch vs. committed baseline. STOPPING.')
numeric_cols = ['q_hat', 'n_total', 'n_covered', 'empirical_coverage', 'avg_set_size', 'coverage_gap']
max_diff = 0.0
for col in numeric_cols:
    diff = (merged[f'{col}_old'] - merged[f'{col}_new']).abs()
    max_diff = max(max_diff, diff.max())
    print(f'  {col}: max abs diff = {diff.max():.2e}')
print(f'Max absolute discrepancy: {max_diff:.2e}')
if max_diff > 1e-9:
    raise SystemExit(f'GATE 4 REGRESSION FAILED -- Italy/Indonesia GBM numbers changed by up to {max_diff:.2e}. '
                      f'STOPPING -- original file NOT overwritten.')
print('GATE 4 REGRESSION CHECK PASSED -- Italy/Indonesia GBM numbers are bit-for-bit unchanged.')
print('(Original results/gbm_robustness_coverage.csv left untouched, per instruction.)\n')

results_df.to_csv('results/gbm_robustness_coverage_3region.csv', index=False)
print('Saved -> results/gbm_robustness_coverage_3region.csv')

# ---------------------------------------------------------------------------
# SHAP attribution comparison (covered vs coverage-failure, 95% nominal),
# same structure as results/shap_group_comparison_95.csv
# ---------------------------------------------------------------------------
q_hat_95 = conformal_qhat(scores_cal, 0.05)
incl_95 = prediction_sets(proba_indo, q_hat_95)
covered_95 = incl_95[np.arange(len(y_indo)), y_indo.astype(int)]

explainer = shap.TreeExplainer(gbm)
raw_shap = explainer.shap_values(X_indo)
# GradientBoostingClassifier is a single-output (margin for class 1) model in
# sklearn's binary case -- shap.TreeExplainer returns a single (n, features)
# array here, not a per-class list/3D array like the multi-output RF case.
if isinstance(raw_shap, list):
    shap_class1 = raw_shap[1]
elif raw_shap.ndim == 3:
    shap_class1 = raw_shap[:, :, 1]
else:
    shap_class1 = raw_shap
print(f'SHAP output shape handling: raw shape = {np.shape(raw_shap)} -> using as-is (single-output binary model).')

shap_df = pd.DataFrame(shap_class1, columns=FEATURES)
shap_df['covered_95'] = covered_95

rows = []
for feat in FEATURES:
    vals_cov = shap_df.loc[shap_df['covered_95'], feat].values
    vals_miss = shap_df.loc[~shap_df['covered_95'], feat].values
    mean_abs_cov = np.abs(vals_cov).mean()
    mean_abs_miss = np.abs(vals_miss).mean()
    u_stat, p_val = mannwhitneyu(np.abs(vals_cov), np.abs(vals_miss), alternative='two-sided')
    rows.append({
        'feature': feat,
        'mean_abs_shap_covered': mean_abs_cov,
        'mean_abs_shap_miss': mean_abs_miss,
        'abs_diff': mean_abs_miss - mean_abs_cov,
        'ratio_miss_over_covered': mean_abs_miss / mean_abs_cov if mean_abs_cov > 0 else np.nan,
        'mean_signed_shap_covered': vals_cov.mean(),
        'mean_signed_shap_miss': vals_miss.mean(),
        'mannwhitney_p': p_val,
    })
shap_summary = pd.DataFrame(rows).sort_values('abs_diff', key=lambda s: s.abs(), ascending=False)

print('=== GBM SHAP GROUP COMPARISON (95% nominal) ===')
print(shap_summary.to_string(index=False))
print()

shap_summary.to_csv('results/gbm_robustness_shap.csv', index=False)

# ---------------------------------------------------------------------------
# Side-by-side comparison: RF gap vs GBM gap, both nominal levels, all 3 regions
# ---------------------------------------------------------------------------
rf_cov = pd.read_csv('results/coverage_results.csv')
rf_ood = rf_cov[rf_cov['dataset'].isin(['Indonesia (out-of-distribution)', 'Washington (out-of-distribution)'])][
    ['nominal_coverage', 'dataset', 'coverage_gap']].rename(columns={'coverage_gap': 'RF_gap'})
gbm_ood = results_df[results_df['dataset'].isin(['Indonesia (out-of-distribution)', 'Washington (out-of-distribution)'])][
    ['nominal_coverage', 'dataset', 'coverage_gap']].rename(columns={'coverage_gap': 'GBM_gap'})
compare = rf_ood.merge(gbm_ood, on=['nominal_coverage', 'dataset'])

print('=== RF vs GBM: Indonesia & Washington coverage gap comparison ===')
print(compare.to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Does Washington's low-slope non-replication hold under GBM too? Per-bin
# Mondrian-style check, mirroring mondrian_slope_stratified.py's design
# (same full-precision Italy-calibration cutpoints, per-bin q_hat from
# Italy calibration points in that bin) but using THIS script's own locally
# fit GBM instead of the persisted RF model.
# ---------------------------------------------------------------------------
c1, c2 = np.quantile(ita_cal['slope'].values, [1 / 3, 2 / 3])
print(f'Slope cutpoints (full precision, same as elsewhere): c1={c1!r}, c2={c2!r} (rounded 7.079/10.803)\n')

def assign_bin(vals, c1, c2):
    return np.where(vals <= c1, 'low', np.where(vals <= c2, 'mid', 'high'))

ita_cal_bin = assign_bin(ita_cal['slope'].values, c1, c2)
wa_bin = assign_bin(washington['slope'].values, c1, c2)
bin_labels = ['low', 'mid', 'high']

gbm_mondrian_rows = []
for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal[cal_mask]
    wa_mask = wa_bin == b
    n_wa_bin = wa_mask.sum()
    wa_proba_true_bin = proba_wa[wa_mask][np.arange(n_wa_bin), y_wa[wa_mask].astype(int)]

    for alpha in ALPHAS:
        nominal = 1 - alpha
        q_hat = conformal_qhat(bin_scores_cal, alpha)
        covered = wa_proba_true_bin >= (1 - q_hat)
        emp_cov = covered.mean()
        gbm_mondrian_rows.append({
            'bin': b, 'n_italy_cal': int(cal_mask.sum()), 'n_washington': int(n_wa_bin),
            'nominal_coverage': nominal, 'q_hat': q_hat, 'empirical_coverage': emp_cov,
            'coverage_gap': emp_cov - nominal,
        })

gbm_mondrian_wa = pd.DataFrame(gbm_mondrian_rows)
print('=== WASHINGTON PER-BIN SLOPE-STRATIFIED COVERAGE UNDER GBM (does non-replication hold?) ===')
print(gbm_mondrian_wa.to_string(index=False))
print()
low_gap_90 = gbm_mondrian_wa[(gbm_mondrian_wa.bin == 'low') & (gbm_mondrian_wa.nominal_coverage == 0.90)]['coverage_gap'].iloc[0]
low_gap_95 = gbm_mondrian_wa[(gbm_mondrian_wa.bin == 'low') & (gbm_mondrian_wa.nominal_coverage == 0.95)]['coverage_gap'].iloc[0]
non_replication_holds = low_gap_90 > -0.05 and low_gap_95 > -0.05
print(f'Low-bin gaps: 90%={low_gap_90:+.4f}, 95%={low_gap_95:+.4f}')
print(f'Non-replication (no severe collapse, RF-comparable pattern) holds under GBM too? {non_replication_holds}')
print(f'(For comparison, RF\'s low-bin gaps were +0.0192/+0.0196 -- see results/mondrian_slope_stratified.csv)')
print()

gbm_mondrian_wa.to_csv('results/gbm_robustness_mondrian_washington.csv', index=False)
print('Saved -> results/gbm_robustness_mondrian_washington.csv')
print()

# ---------------------------------------------------------------------------
# In-domain difficulty characterization: 5-fold CV Brier score for GBM AND
# RF, fit and evaluated ENTIRELY WITHIN Washington's own low-slope-bin data
# (not cross-region) -- if both classifiers show similarly modest
# performance on this in-domain task, that supports "distinguishing
# landslide/non-landslide with just 4 generic predictors in this terrain is
# a hard problem," not an implementation weakness specific to Random Forest.
# ---------------------------------------------------------------------------
wa_low = washington[wa_bin == 'low'].reset_index(drop=True)
X_wa_low_raw = wa_low[FEATURES]
wa_low_scaler = StandardScaler().fit(X_wa_low_raw)
X_wa_low = wa_low_scaler.transform(X_wa_low_raw)
y_wa_low = wa_low[TARGET].values
print(f'Washington low-slope bin, in-domain difficulty check: n={len(wa_low)}')

cv_wa = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
gbm_indomain = GradientBoostingClassifier(random_state=RANDOM_STATE)
rf_indomain = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)

gbm_wa_low_proba = cross_val_predict(gbm_indomain, X_wa_low, y_wa_low, cv=cv_wa, method='predict_proba')[:, 1]
rf_wa_low_proba = cross_val_predict(rf_indomain, X_wa_low, y_wa_low, cv=cv_wa, method='predict_proba')[:, 1]
gbm_wa_low_brier = brier_score_loss(y_wa_low, gbm_wa_low_proba)
rf_wa_low_brier = brier_score_loss(y_wa_low, rf_wa_low_proba)

print('=== IN-DOMAIN 5-FOLD CV BRIER SCORE, WASHINGTON LOW-SLOPE BIN (context for "hard problem" vs "RF-specific weakness") ===')
print(f'Gradient Boosting: {gbm_wa_low_brier:.5f}')
print(f'Random Forest    : {rf_wa_low_brier:.5f}')
print(f'(For comparison, Italy-train, all-slope-range Brier scores: LR=0.24485, RF=0.23458, GBM(this run)={gbm_brier:.5f})')
similarly_modest = abs(gbm_wa_low_brier - rf_wa_low_brier) < 0.03
print(f'Similarly modest performance across both classifiers (|diff| < 0.03)? {similarly_modest}')

indomain_summary = pd.DataFrame([
    {'classifier': 'GradientBoosting', 'n': len(wa_low), 'brier_score_5fold_cv': gbm_wa_low_brier},
    {'classifier': 'RandomForest', 'n': len(wa_low), 'brier_score_5fold_cv': rf_wa_low_brier},
])
indomain_summary.to_csv('results/gbm_rf_indomain_brier_washington_lowbin.csv', index=False)
print('Saved -> results/gbm_rf_indomain_brier_washington_lowbin.csv')
print()
print('Saved -> results/gbm_robustness_coverage_3region.csv, results/gbm_robustness_shap.csv '
      '(original results/gbm_robustness_coverage.csv untouched)')
