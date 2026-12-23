"""
Formal two-sample bootstrap test: is the DIFFERENCE between Indonesia's and
Washington's low-slope-bin coverage gaps itself statistically distinguishable
from zero? Two individually-confirmed bootstrap CIs (Indonesia's low bin
excludes nominal on the low side; Washington's excludes nominal on the high
side) is suggestive but not the same as a single formal number for the
reversal itself -- this is that number.

Uses the MONDRIAN per-bin threshold (q_hat derived from Italy calibration
points in the low bin only, via mondrian_slope_stratified.py's exact design),
NOT the pooled-threshold covered_90/covered_95 columns already sitting in
indonesia_eval.csv/thirdregion_eval.csv -- the cited comparison numbers
(77.25%/78.44% Indonesia, 91.92%/96.96% Washington) are Mondrian per-bin
results, not pooled-threshold results, so this script must reproduce that
exact methodology to be testing the same quantity, not a different one.

Method: resample WITHIN each region separately (same unit as the existing
per-region CIs -- individual evaluation points, with replacement), compute
each resample's empirical coverage in the shared low-slope bin (slope <=
7.079 deg, the Italy-calibration cutpoint used throughout), and take the
difference (Washington - Indonesia) each iteration. The resulting 2.5/97.5
percentiles of that difference distribution are the 95% CI on the region
difference itself.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [(0.10, 0.90), (0.05, 0.95)]
N_BOOT = 10000

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration set + the low-bin q_hat (verbatim split,
#    same as mondrian_slope_stratified.py), then load both regions' eval data.
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
assert list(model.classes_) == [0, 1]

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal

# Recompute the EXACT full-precision cutpoint from Italy's calibration slope
# distribution -- NOT a rounded literal like "7.079". A rounded literal can
# sit on the wrong side of the true boundary for a point whose slope is very
# close to it, silently shifting bin membership by one point (caught here:
# an earlier draft hardcoded C1=7.079 and got Washington n=7524 instead of
# the committed 7523 -- a precision mismatch, not a different dataset).
C1 = np.quantile(ita_cal['slope'].values, 1 / 3)
print(f'Recomputed low-slope cutpoint (full precision): {C1!r} (rounded: {C1:.3f}, expect 7.079)')
ita_cal_low_mask = ita_cal['slope'].values <= C1
print(f'Italy calibration low-slope bin: n={ita_cal_low_mask.sum()} (expect 368)')

indo = pd.read_csv('results/indonesia_eval.csv')
wa = pd.read_csv('results/thirdregion_eval.csv')
indo_low = indo[indo['slope'] <= C1].reset_index(drop=True)
wa_low = wa[wa['slope'] <= C1].reset_index(drop=True)
print(f'Indonesia low-slope bin: n={len(indo_low)} (expect 167)')
print(f'Washington low-slope bin: n={len(wa_low)} (expect 7523, matching mondrian_slope_stratified.csv)')
print()

# ---------------------------------------------------------------------------
# 2. Per-alpha: recompute the low-bin q_hat (sanity-checked against the
#    already-committed mondrian_slope_stratified.csv value), then compute
#    per-point covered flags for both regions using that SAME threshold.
# ---------------------------------------------------------------------------
mondrian_csv = pd.read_csv('results/mondrian_slope_stratified.csv')
mondrian_low = mondrian_csv[mondrian_csv['bin'] == 'low']

results = []
boot_rows = []
rng_master = np.random.default_rng(RANDOM_STATE)

for alpha, nominal in ALPHAS:
    q_hat = conformal_qhat(scores_cal_italy[ita_cal_low_mask], alpha)
    committed_q_hat = mondrian_low[mondrian_low['nominal_coverage'] == nominal]['q_hat'].iloc[0]
    print(f'alpha={alpha:.2f} (nominal {nominal:.0%}): recomputed q_hat={q_hat:.6f}, '
          f'committed q_hat={committed_q_hat:.6f}')
    assert abs(q_hat - committed_q_hat) < 1e-9, \
        f'GATE 4-STYLE CHECK FAILED: recomputed q_hat does not match the committed Mondrian result -- STOP.'

    indo_proba_true = np.where(indo_low[TARGET] == 1, indo_low['proba_class1'], 1 - indo_low['proba_class1'])
    wa_proba_true = np.where(wa_low[TARGET] == 1, wa_low['proba_class1'], 1 - wa_low['proba_class1'])
    indo_covered = (indo_proba_true >= (1 - q_hat))
    wa_covered = (wa_proba_true >= (1 - q_hat))

    indo_point_est = indo_covered.mean()
    wa_point_est = wa_covered.mean()
    diff_point_est = wa_point_est - indo_point_est

    committed_indo = mondrian_low[mondrian_low['nominal_coverage'] == nominal]['empirical_coverage'].iloc[0]
    committed_wa = mondrian_low[mondrian_low['nominal_coverage'] == nominal]['wa_empirical_coverage'].iloc[0]
    print(f'  Indonesia point estimate: {indo_point_est:.6f} (committed: {committed_indo:.6f})')
    print(f'  Washington point estimate: {wa_point_est:.6f} (committed: {committed_wa:.6f})')
    assert abs(indo_point_est - committed_indo) < 1e-9, 'Indonesia point estimate does not match committed result.'
    assert abs(wa_point_est - committed_wa) < 1e-9, 'Washington point estimate does not match committed result.'

    # -----------------------------------------------------------------------
    # Two-sample bootstrap: resample WITHIN each region separately (same unit
    # as the existing per-region CIs), take the difference each iteration.
    # -----------------------------------------------------------------------
    n_indo, n_wa = len(indo_covered), len(wa_covered)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        indo_sample = rng_master.choice(indo_covered, size=n_indo, replace=True)
        wa_sample = rng_master.choice(wa_covered, size=n_wa, replace=True)
        diffs[i] = wa_sample.mean() - indo_sample.mean()
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    excludes_zero = not (ci_lo <= 0 <= ci_hi)

    print(f'  Difference (WA - Indonesia) point estimate: {diff_point_est:+.4f} '
          f'(expected ~{"+0.147" if nominal == 0.90 else "+0.185"})')
    print(f'  Bootstrap 95% CI on the difference: [{ci_lo:+.4f}, {ci_hi:+.4f}]')
    print(f'  Excludes zero: {excludes_zero}')
    print()

    results.append({
        'nominal_coverage': nominal, 'q_hat': q_hat,
        'n_indonesia': n_indo, 'n_washington': n_wa,
        'indonesia_coverage': indo_point_est, 'washington_coverage': wa_point_est,
        'difference_wa_minus_indo': diff_point_est,
        'diff_ci_95_lower': ci_lo, 'diff_ci_95_upper': ci_hi,
        'excludes_zero': excludes_zero,
    })

results_df = pd.DataFrame(results)
print('=== FORMAL TWO-SAMPLE BOOTSTRAP TEST: region difference in low-slope-bin coverage ===')
print(results_df.to_string(index=False))

assert results_df['excludes_zero'].all(), \
    'SANITY CHECK FAILED -- expected both CIs to exclude zero given the two regions\' individually ' \
    'confirmed CIs already point in opposite directions relative to nominal. STOPPING -- investigate.'
print('\nSANITY CHECK PASSED: both CIs exclude zero, as expected given the two regions\' individually '
      'confirmed CIs already point in opposite directions relative to nominal.')

results_df.to_csv('results/lowbin_region_difference_bootstrap_ci.csv', index=False)
print('\nSaved -> results/lowbin_region_difference_bootstrap_ci.csv')
