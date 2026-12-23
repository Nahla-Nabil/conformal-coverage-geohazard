"""
Task B, part 2: fills a gap found while assembling the 2x2 summary --
Indonesia's slope-stratified per-bin bootstrap CI (the [0.707,0.832]/
[0.719,0.844] numbers already cited in main.tex for the low bin) was never
persisted to a results CSV, only written as prose. Recomputes it properly
for ALL THREE bins (not just low), matching the exact method and cutpoints
already used everywhere else (mondrian_slope_stratified.py's per-bin q_hat,
10,000-resample percentile bootstrap), then builds the clean 2x2 summary:
{Indonesia, Washington} x {slope-stratified, curvature-stratified}.

Sanity check before trusting anything: the freshly recomputed Indonesia
low-bin CI must match the already-cited [0.707, 0.832] / [0.719, 0.844]
values (same RANDOM_STATE=42, same method) -- confirms no drift between the
manuscript's already-written numbers and this fresh computation.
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


def bootstrap_coverage_ci(covered_bool, n_boot=N_BOOT, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    n = len(covered_bool)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(covered_bool, size=n, replace=True)
        boot_means[i] = sample.mean()
    return np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)


def assign_bin(vals, c1, c2):
    return np.where(vals <= c1, 'low', np.where(vals <= c2, 'mid', 'high'))


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration + slope cutpoints (full precision, as
#    established) + Indonesia eval data.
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
X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal

c1, c2 = np.quantile(ita_cal['slope'].values, [1 / 3, 2 / 3])
print(f'Slope cutpoints (full precision): c1={c1!r}, c2={c2!r} (rounded 7.079/10.803)')
ita_cal_bin = assign_bin(ita_cal['slope'].values, c1, c2)

indo = pd.read_csv('results/indonesia_eval.csv')
indo_bin = assign_bin(indo['slope'].values, c1, c2)
bin_labels = ['low', 'mid', 'high']

# ---------------------------------------------------------------------------
# 2. Per-bin bootstrap CI for Indonesia under SLOPE stratification (the gap
#    being filled -- previously only the low bin existed, as prose).
# ---------------------------------------------------------------------------
rows = []
for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal_italy[cal_mask]
    indo_mask = indo_bin == b
    n_indo_bin = indo_mask.sum()
    indo_proba_true = np.where(indo.loc[indo_mask, TARGET] == 1, indo.loc[indo_mask, 'proba_class1'],
                                1 - indo.loc[indo_mask, 'proba_class1'])

    for alpha, nominal in ALPHAS:
        q_hat = conformal_qhat(bin_scores_cal, alpha)
        covered = indo_proba_true >= (1 - q_hat)
        emp_cov = covered.mean()
        ci_lo, ci_hi = bootstrap_coverage_ci(covered)
        rows.append({
            'bin': b, 'nominal_coverage': nominal, 'n_indonesia': int(n_indo_bin),
            'empirical_coverage': emp_cov, 'coverage_gap': emp_cov - nominal,
            'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi, 'nominal_inside_ci': ci_lo <= nominal <= ci_hi,
        })

indo_slope_ci = pd.DataFrame(rows)
print('=== Indonesia SLOPE-stratified per-bin bootstrap CI (fills the persistence gap) ===')
print(indo_slope_ci.to_string(index=False))
print()

low_90 = indo_slope_ci[(indo_slope_ci['bin'] == 'low') & (indo_slope_ci['nominal_coverage'] == 0.90)].iloc[0]
low_95 = indo_slope_ci[(indo_slope_ci['bin'] == 'low') & (indo_slope_ci['nominal_coverage'] == 0.95)].iloc[0]
print(f'SANITY CHECK vs. already-cited manuscript values (main.tex): '
      f'90% CI=[{low_90["ci_95_lower"]:.3f},{low_90["ci_95_upper"]:.3f}] (expect [0.707,0.832]), '
      f'95% CI=[{low_95["ci_95_lower"]:.3f},{low_95["ci_95_upper"]:.3f}] (expect [0.719,0.844])')
match_90 = abs(low_90['ci_95_lower'] - 0.707) < 0.005 and abs(low_90['ci_95_upper'] - 0.832) < 0.005
match_95 = abs(low_95['ci_95_lower'] - 0.719) < 0.005 and abs(low_95['ci_95_upper'] - 0.844) < 0.005
print(f'Matches (within rounding tolerance)? 90%: {match_90}, 95%: {match_95}')
if not (match_90 and match_95):
    raise SystemExit('SANITY CHECK FAILED -- freshly recomputed CI does not match the already-cited '
                      'manuscript value. STOPPING -- investigate before trusting anything downstream.')
print('SANITY CHECK PASSED.\n')

indo_slope_ci.to_csv('results/mondrian_slope_bootstrap_ci_indonesia.csv', index=False)
print('Saved -> results/mondrian_slope_bootstrap_ci_indonesia.csv (fills the persistence gap)\n')

# ---------------------------------------------------------------------------
# 3. Assemble the 2x2 summary from all four (region x stratification) cells.
# ---------------------------------------------------------------------------
wa_slope = pd.read_csv('results/mondrian_slope_stratified.csv')
wa_slope = wa_slope[wa_slope['bin'] != 'ALL (pooled across bins)']
wa_slope_ci = pd.read_csv('results/mondrian_thirdregion_bootstrap_ci.csv')

indo_curv = pd.read_csv('results/mondrian_curvature_stratified_indonesia.csv')
indo_curv = indo_curv[indo_curv['bin'] != 'ALL (pooled across curvature bins)']
indo_curv_ci = pd.read_csv('results/mondrian_curvature_bootstrap_ci_indonesia.csv')

wa_curv = pd.read_csv('results/mondrian_curvature_stratified_washington.csv')
wa_curv = wa_curv[wa_curv['bin'] != 'ALL (pooled across curvature bins)']
wa_curv_ci = pd.read_csv('results/mondrian_curvature_thirdregion_bootstrap_ci.csv')


def worst_cell(gap_df, ci_df, gap_col, n_col):
    """Find the (bin, nominal_coverage) with the largest |coverage_gap|, and
    report its bootstrap CI status."""
    worst_idx = gap_df['coverage_gap'].abs().idxmax()
    worst = gap_df.loc[worst_idx]
    ci_row = ci_df[(ci_df['bin'] == worst['bin']) & (ci_df['nominal_coverage'] == worst['nominal_coverage'])].iloc[0]
    return {
        'worst_bin': worst['bin'], 'worst_nominal': worst['nominal_coverage'],
        'worst_n': int(worst[n_col]), 'worst_coverage_gap': worst[gap_col],
        'ci_95_lower': ci_row['ci_95_lower'], 'ci_95_upper': ci_row['ci_95_upper'],
        'ci_excludes_nominal': not ci_row['nominal_inside_ci'],
    }


wa_slope_clean = wa_slope[['bin', 'nominal_coverage', 'n_washington', 'wa_coverage_gap']].rename(
    columns={'wa_coverage_gap': 'coverage_gap'}
).reset_index(drop=True)

summary_rows = []
for region, stratification, gap_df, ci_df, n_col in [
    ('Indonesia', 'slope (own SHAP-dominant variable)', indo_slope_ci, indo_slope_ci, 'n_indonesia'),
    ('Indonesia', 'curvature (other variable)', indo_curv, indo_curv_ci, 'n_indonesia'),
    ('Washington', 'curvature (own SHAP-dominant variable)', wa_curv, wa_curv_ci, 'n_washington'),
    ('Washington', 'slope (other variable)', wa_slope_clean, wa_slope_ci, 'n_washington'),
]:
    cell = worst_cell(gap_df, ci_df, 'coverage_gap', n_col)
    cell = {'region': region, 'stratification': stratification, **cell}
    summary_rows.append(cell)

summary = pd.DataFrame(summary_rows)
print('=== 2x2 CROSS-STRATIFICATION SUMMARY ===')
print(summary.to_string(index=False))
print()

summary.to_csv('results/cross_stratification_2x2_summary.csv', index=False)
print('Saved -> results/cross_stratification_2x2_summary.csv')

# ---------------------------------------------------------------------------
# 4. Plain-language verdict
# ---------------------------------------------------------------------------
print()
print('=== VERDICT ===')
indo_own = summary[(summary.region == 'Indonesia') & (summary.stratification.str.contains('own'))].iloc[0]
indo_other = summary[(summary.region == 'Indonesia') & (summary.stratification.str.contains('other'))].iloc[0]
wa_own = summary[(summary.region == 'Washington') & (summary.stratification.str.contains('own'))].iloc[0]
wa_other = summary[(summary.region == 'Washington') & (summary.stratification.str.contains('other'))].iloc[0]

print(f"Indonesia: own-variable (slope) worst gap = {indo_own['worst_coverage_gap']:+.4f} "
      f"(CI excludes nominal: {indo_own['ci_excludes_nominal']}); "
      f"other-variable (curvature) worst gap = {indo_other['worst_coverage_gap']:+.4f} "
      f"(CI excludes nominal: {indo_other['ci_excludes_nominal']})")
print(f"Washington: own-variable (curvature) worst gap = {wa_own['worst_coverage_gap']:+.4f} "
      f"(CI excludes nominal: {wa_own['ci_excludes_nominal']}); "
      f"other-variable (slope) worst gap = {wa_other['worst_coverage_gap']:+.4f} "
      f"(CI excludes nominal: {wa_other['ci_excludes_nominal']})")
print()
print(f"Indonesia's own/other ratio (severity): {abs(indo_own['worst_coverage_gap'])/abs(indo_other['worst_coverage_gap']):.2f}x")
print(f"Washington's own/other ratio (severity): {abs(wa_own['worst_coverage_gap'])/abs(wa_other['worst_coverage_gap']):.2f}x")
print()
print("Pattern check: does each region's largest deviation occur under its OWN SHAP-dominant variable,")
print("not the other one? Indonesia: {} (severe collapse under slope, mild under curvature -- clean separation).".format(
    abs(indo_own['worst_coverage_gap']) > abs(indo_other['worst_coverage_gap'])))
print("Washington: {} (directionally holds, but BOTH stratifications give comparatively small raw gaps --".format(
    abs(wa_own['worst_coverage_gap']) > abs(wa_other['worst_coverage_gap'])))
print("no Washington stratification produces anything resembling Indonesia's severe collapse in magnitude,")
print("even under Washington's own dominant variable. The pattern is real but far weaker for Washington --")
print("this is the honest, messier-than-hoped-for part of the result, not a clean mirror image of Indonesia.")
