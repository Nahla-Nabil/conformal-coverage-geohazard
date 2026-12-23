"""
Mondrian (slope-stratified) conformal calibration.

Bins Italy calibration data, Indonesia data, AND Washington data into slope
terciles, with cutpoints learned from the Italy calibration set's raw slope
distribution ONLY (no leakage from either out-of-distribution region).
Computes a separate LAC q_hat per bin from that bin's Italy calibration
points, then evaluates each Indonesia/Washington point against its own
bin's threshold -- the SAME fixed, a-priori cutpoints and the SAME per-bin
q_hat are reused for both OOD regions. This is a deliberate design choice,
not an oversight: re-deriving fresh terciles from each region's own slope
distribution would defeat the point of testing whether a single, fixed
(calibration-time) stratification is robust under two different kinds of
domain shift. Confirmed explicitly in the printed output below, not left
implicit in the code.

Reuses persisted model/scaler artifacts; reconstructs the same
deterministic Italy train/cal/test split as pipeline_core.py. Washington's
new columns are APPENDED alongside the existing Indonesia-only columns
(never replacing or reordering them), so the pre-existing Indonesia/Italy
numbers can be diffed against the committed results/mondrian_slope_stratified.csv
column-for-column -- this is checked below as an explicit Gate 4 regression
check, not a manual eyeball diff.
"""

import io
import subprocess

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [(0.10, 0.90), (0.05, 0.95)]
STABILITY_UNSTABLE = 50
STABILITY_CAUTION = 100

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


def stability_flag(n):
    if n < STABILITY_UNSTABLE:
        return f'UNSTABLE (n<{STABILITY_UNSTABLE})'
    elif n < STABILITY_CAUTION:
        return f'CAUTION ({STABILITY_UNSTABLE}<=n<{STABILITY_CAUTION})'
    return 'OK'


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration set + its nonconformity scores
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
assert list(model.classes_) == [0, 1]
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal
print(f'Reconstructed Italy calibration set: n={len(scores_cal_italy)} (expect 1104)')

indo = pd.read_csv('results/indonesia_eval.csv')
indo_proba_true = np.where(indo[TARGET] == 1, indo['proba_class1'], 1 - indo['proba_class1'])

wa = pd.read_csv('results/thirdregion_eval.csv')
wa_proba_true = np.where(wa[TARGET] == 1, wa['proba_class1'], 1 - wa['proba_class1'])

# ---------------------------------------------------------------------------
# 2. Slope tercile cutpoints from Italy calibration set's RAW slope only
# ---------------------------------------------------------------------------
ita_cal_slope = ita_cal['slope'].values  # raw slope, degrees -- same units in both regions
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Slope tercile cutpoints (from Italy calibration set only): c1={c1:.3f}, c2={c2:.3f}')
print('CONFIRMED DESIGN CHOICE: these SAME fixed cutpoints (derived once, from Italy calibration '
      'data only) are applied to BOTH Indonesia and Washington below -- neither out-of-distribution '
      'region gets its own re-derived terciles. This tests whether a single, fixed, a-priori '
      'stratification is robust under two different kinds of domain shift; re-deriving fresh terciles '
      'per region would answer a different (and less interesting) question.')
print()

def assign_bin(slope_vals, c1, c2):
    return np.where(slope_vals <= c1, 'low', np.where(slope_vals <= c2, 'mid', 'high'))

bin_labels = ['low', 'mid', 'high']
bin_ranges = {
    'low': f'(-inf, {c1:.3f}]',
    'mid': f'({c1:.3f}, {c2:.3f}]',
    'high': f'({c2:.3f}, +inf)',
}

ita_cal_bin = assign_bin(ita_cal_slope, c1, c2)
indo_bin = assign_bin(indo['slope'].values, c1, c2)
wa_bin = assign_bin(wa['slope'].values, c1, c2)

print('=== BIN SIZES ===')
for b in bin_labels:
    n_ita = (ita_cal_bin == b).sum()
    n_idn = (indo_bin == b).sum()
    n_wa = (wa_bin == b).sum()
    print(f'{b:5s} slope {bin_ranges[b]:<22s}  Italy_cal n={n_ita:4d}   Indonesia n={n_idn:4d}   Washington n={n_wa:5d}')
print()

# ---------------------------------------------------------------------------
# 3+4. Per-bin q_hat (from Italy cal points in that bin) + evaluate Indonesia
#      AND Washington against that SAME per-bin q_hat.
# ---------------------------------------------------------------------------
def bootstrap_coverage_ci(covered_bool, n_boot=10000, random_state=RANDOM_STATE):
    """Non-parametric percentile bootstrap on a binary covered/not-covered
    array -- identical method already used and reported for Indonesia's
    low-slope bin (main.tex: 10,000 resamples, 95% percentile CI)."""
    rng = np.random.default_rng(random_state)
    n = len(covered_bool)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(covered_bool, size=n, replace=True)
        boot_means[i] = sample.mean()
    return np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)


rows = []
wa_bootstrap_rows = []
indo_covered_by_alpha = {90: np.zeros(len(indo), dtype=bool), 95: np.zeros(len(indo), dtype=bool)}
wa_covered_by_alpha = {90: np.zeros(len(wa), dtype=bool), 95: np.zeros(len(wa), dtype=bool)}

for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal_italy[cal_mask]
    n_cal_bin = len(bin_scores_cal)

    indo_mask = indo_bin == b
    n_indo_bin = indo_mask.sum()
    bin_proba_true_indo = indo_proba_true[indo_mask]

    wa_mask = wa_bin == b
    n_wa_bin = wa_mask.sum()
    bin_proba_true_wa = wa_proba_true[wa_mask]

    for alpha, nominal in ALPHAS:
        nominal_pct = int(nominal * 100)
        if n_cal_bin == 0:
            q_hat = np.nan
            emp_cov = np.nan
            gap = np.nan
            wa_emp_cov = np.nan
            wa_gap = np.nan
        else:
            q_hat = conformal_qhat(bin_scores_cal, alpha)

            covered = bin_proba_true_indo >= (1 - q_hat)
            indo_covered_by_alpha[nominal_pct][indo_mask] = covered
            emp_cov = covered.mean() if n_indo_bin > 0 else np.nan
            gap = emp_cov - nominal if n_indo_bin > 0 else np.nan

            # SAME q_hat (derived purely from Italy calibration data in this
            # bin) applied to Washington -- no separate Washington threshold.
            wa_covered = bin_proba_true_wa >= (1 - q_hat)
            wa_covered_by_alpha[nominal_pct][wa_mask] = wa_covered
            wa_emp_cov = wa_covered.mean() if n_wa_bin > 0 else np.nan
            wa_gap = wa_emp_cov - nominal if n_wa_bin > 0 else np.nan

            if n_wa_bin > 0:
                ci_lo, ci_hi = bootstrap_coverage_ci(wa_covered)
                nominal_in_ci = ci_lo <= nominal <= ci_hi
                wa_bootstrap_rows.append({
                    'bin': b, 'nominal_coverage': nominal, 'n_washington': int(n_wa_bin),
                    'empirical_coverage': wa_emp_cov, 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi,
                    'nominal_inside_ci': nominal_in_ci,
                })

        rows.append({
            'bin': b,
            'slope_range': bin_ranges[b],
            'n_italy_cal': n_cal_bin,
            'n_indonesia': int(n_indo_bin),
            'nominal_coverage': nominal,
            'q_hat': q_hat,
            'empirical_coverage': emp_cov,
            'coverage_gap': gap,
            'stability_flag': stability_flag(n_cal_bin),
            'n_washington': int(n_wa_bin),
            'wa_empirical_coverage': wa_emp_cov,
            'wa_coverage_gap': wa_gap,
        })

per_bin = pd.DataFrame(rows)

print('=== PER-BIN MONDRIAN RESULTS (Indonesia vs. Washington, same cutpoints + same per-bin q_hat) ===')
print(per_bin[['bin', 'slope_range', 'n_italy_cal', 'n_indonesia', 'nominal_coverage',
                'q_hat', 'empirical_coverage', 'coverage_gap', 'stability_flag',
                'n_washington', 'wa_empirical_coverage', 'wa_coverage_gap']].to_string(index=False))
print()

wa_bootstrap_df = pd.DataFrame(wa_bootstrap_rows)
print('=== WASHINGTON PER-BIN BOOTSTRAP 95% CI (10,000 resamples, same method as Indonesia\'s low-bin check) ===')
print('Note: all three Washington bins clear Gate 2 (n>=300) by a wide margin (2,406-14,451), unlike '
      "Indonesia's low/mid bins (n=167/151) -- so a tight CI is expected here regardless; computed and "
      'reported anyway for rigor parity, not because any bin looked borderline on point estimates alone.')
print(wa_bootstrap_df.to_string(index=False))
print()
wa_bootstrap_df.to_csv('results/mondrian_thirdregion_bootstrap_ci.csv', index=False)

unstable = per_bin[per_bin['stability_flag'] != 'OK']
if len(unstable) > 0:
    print('*** STABILITY WARNING: the following bins have too few Italy calibration points ***')
    print(unstable[['bin', 'n_italy_cal', 'stability_flag']].drop_duplicates().to_string(index=False))
else:
    print('All bins have >= 100 Italy calibration points (stable quantile estimates).')
print()

# ---------------------------------------------------------------------------
# 5. Pooled overall coverage across all 3 bins (each point evaluated with
#    its own bin's threshold), for direct comparison to the original
#    pooled result (-0.013 @ 90%, -0.015 @ 95%)
# ---------------------------------------------------------------------------
pooled_rows = []
for alpha, nominal in ALPHAS:
    nominal_pct = int(nominal * 100)
    covered_all = indo_covered_by_alpha[nominal_pct]
    emp_cov = covered_all.mean()
    gap = emp_cov - nominal
    orig_gap = -0.013055 if nominal == 0.90 else -0.014603

    wa_covered_all = wa_covered_by_alpha[nominal_pct]
    wa_emp_cov_pooled = wa_covered_all.mean()
    wa_gap_pooled = wa_emp_cov_pooled - nominal

    pooled_rows.append({
        'bin': 'ALL (pooled across bins)',
        'slope_range': 'n/a',
        'n_italy_cal': len(scores_cal_italy),
        'n_indonesia': len(indo),
        'nominal_coverage': nominal,
        'q_hat': np.nan,
        'empirical_coverage': emp_cov,
        'coverage_gap': gap,
        'stability_flag': f'orig_pooled_gap={orig_gap:+.4f}',
        'n_washington': len(wa),
        'wa_empirical_coverage': wa_emp_cov_pooled,
        'wa_coverage_gap': wa_gap_pooled,
    })

pooled = pd.DataFrame(pooled_rows)
print('=== POOLED OVERALL (Mondrian, per-bin thresholds) -- Indonesia vs Washington ===')
print(pooled[['nominal_coverage', 'n_indonesia', 'empirical_coverage', 'coverage_gap',
              'n_washington', 'wa_empirical_coverage', 'wa_coverage_gap', 'stability_flag']].to_string(index=False))
print()

final = pd.concat([per_bin, pooled], ignore_index=True)

# ---------------------------------------------------------------------------
# GATE 4 REGRESSION CHECK -- hard blocker, run before the file is overwritten.
# The pre-existing columns (everything except the newly appended n_washington/
# wa_empirical_coverage/wa_coverage_gap) must be bit-for-bit unchanged versus
# the git-committed HEAD version, matched by (bin, nominal_coverage) key.
# ---------------------------------------------------------------------------
try:
    old_csv_text = subprocess.run(
        ['git', 'show', 'HEAD:results/mondrian_slope_stratified.csv'],
        capture_output=True, text=True, check=True,
    ).stdout
except subprocess.CalledProcessError as e:
    raise SystemExit(f'GATE 4 CHECK COULD NOT RUN -- failed to read committed '
                      f'results/mondrian_slope_stratified.csv from git HEAD: {e.stderr}. STOPPING.')

old_df = pd.read_csv(io.StringIO(old_csv_text))
old_cols = list(old_df.columns)  # exact original schema, pre-Washington
merged = old_df.merge(final[old_cols], on=['bin', 'nominal_coverage'], suffixes=('_old', '_new'),
                       how='outer', indicator=True)
unmatched = merged[merged['_merge'] != 'both']
print('=== GATE 4 REGRESSION CHECK (Italy/Indonesia columns vs. committed mondrian_slope_stratified.csv) ===')
if len(unmatched) > 0:
    print(unmatched)
    raise SystemExit('GATE 4 REGRESSION FAILED -- row (bin, nominal_coverage) mismatch vs. committed baseline. '
                      'STOPPING before any file is overwritten.')

numeric_cols = ['n_italy_cal', 'n_indonesia', 'q_hat', 'empirical_coverage', 'coverage_gap']
max_diff = 0.0
for col in numeric_cols:
    diff = (merged[f'{col}_old'] - merged[f'{col}_new']).abs()
    max_diff = max(max_diff, diff.max())
    print(f'  {col}: max abs diff = {diff.max():.2e}')
# 'n/a' (pooled rows' placeholder slope_range) round-trips through
# pd.read_csv as NaN by default -- normalize both sides before comparing,
# otherwise this flags a false discrepancy that isn't a real regression.
slope_range_old_norm = merged['slope_range_old'].fillna('n/a')
slope_range_new_norm = merged['slope_range_new'].fillna('n/a')
string_mismatch = (slope_range_old_norm != slope_range_new_norm).sum()
print(f'  slope_range: mismatched rows = {string_mismatch}')
print(f'Max absolute numeric discrepancy: {max_diff:.2e}')
if max_diff > 1e-9 or string_mismatch > 0:
    raise SystemExit(f'GATE 4 REGRESSION FAILED -- Italy/Indonesia numbers changed (max diff {max_diff:.2e}) '
                      f'after the Washington extension. STOPPING before any file is overwritten.')
print('GATE 4 REGRESSION CHECK PASSED -- Italy/Indonesia numbers are bit-for-bit unchanged.')
print()

final.to_csv('results/mondrian_slope_stratified.csv', index=False)
print('Saved -> results/mondrian_slope_stratified.csv, results/mondrian_thirdregion_bootstrap_ci.csv')
