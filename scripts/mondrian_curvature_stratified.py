"""
Curvature-stratified Mondrian conformal calibration for Washington AND
Indonesia (Indonesia branch added later, for the symmetric
cross-stratification check -- Task B: does each region's collapse, if any,
show up only under its own SHAP-dominant variable, or does the "other"
stratification also reveal something? Washington's own block/output file is
untouched by this addition -- Indonesia gets its own parallel output files,
confirmed via Gate 4 to leave Washington's numbers byte-identical).

Mirrors mondrian_slope_stratified.py's structure: a separate per-bin LAC
q_hat is computed from Italy calibration points in that bin, Washington's
points in that bin are evaluated against it, same bootstrap CI treatment
(10,000 resamples, percentile CI), same Gate 2 (n>=300 per bin) check, same
reporting shape -- for direct side-by-side comparability with the
slope-stratified table in the eventual manuscript.

TWO GENUINELY DIFFERENT STRATIFICATION PRINCIPLES ARE IN PLAY HERE, NOT ONE
DESIGN APPLIED TWICE -- stated precisely, not glossed as "the same
fixed-a-priori principle":

  Slope (mondrian_slope_stratified.py): PHYSICAL-VALUE stratification. The
  cutpoints (7.079 deg, 10.803 deg) are literal slope-angle values, derived
  once from Italy's calibration set and then applied as the SAME absolute
  threshold in every region -- "slope <= 7.079 degrees" means the identical
  physical thing whether evaluated in Italy, Indonesia, or Washington,
  because degrees-of-slope is a directly comparable quantity across all
  three regions' data.

  Curvature (this script): DISTRIBUTION-RELATIVE stratification. The
  cutpoints below (c1=-0.3357, c2=+0.2335) are z-scores -- positions within
  a standard-normal-ized distribution, not curvature values. Applying "z <=
  -0.3357" to Washington does NOT mean "curvature <= -0.3357" the way the
  slope case means "slope <= 7.079 degrees" everywhere: it means "in the
  bottom third of WASHINGTON'S OWN curvature distribution," because
  standardization is done separately per region (each region's own
  already-fitted StandardScaler). Two points with the same raw curvature
  value in two different regions can land in different bins; two points at
  the same z-score in two different regions are, by construction, at the
  same RELATIVE position in their own region's distribution, not the same
  absolute curvature.

  What IS preserved from the slope design: the cutpoints are still fixed
  a priori, derived ONCE from Italy's calibration set only, never
  re-derived from Washington's own distribution -- the "independent of the
  OOD region being evaluated" property survives. What does NOT carry over
  is "the same absolute threshold value everywhere" -- that property is
  specific to slope being a physically comparable unit across regions, and
  does not hold for curvature here.

  Why this substitution was necessary (checked empirically, not assumed):
  raw-curvature cutpoints from Italy's calibration set (c1=0.000022,
  c2=0.000131) applied to Washington's raw curvature give bin sizes
  low=14,304 / mid=350 / high=9,726 -- the mid bin barely clears Gate 2's
  n>=300 floor and is not a meaningful subgroup, just "Washington points
  whose curvature happens to coincidentally fall inside Italy's absurdly
  narrow total-curvature range." This is a direct consequence of the
  ALREADY DOCUMENTED (pipeline_core.py) ~22x+ scale difference between
  Italy's slope-unit-averaged TOTAL curvature and Indonesia/Washington's
  point-sampled PROFILE curvature -- a different statistic on a different
  scale, unlike slope (degrees), which is the same physical quantity
  everywhere. Standardized-curvature cutpoints avoid this by comparing each
  region's own within-region shape instead of incomparable raw units, at
  the cost of the two stratifications no longer meaning quite the same
  thing -- a genuine methodological difference, to be stated plainly in the
  manuscript wherever both tables appear together, not left implicit.

Reuses persisted model/scaler artifacts (results/rf_model_italy.joblib,
results/scaler_italy.joblib, results/scaler_washington.joblib); reconstructs
the same deterministic Italy train/cal/test split as pipeline_core.py.
"""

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


def bootstrap_coverage_ci(covered_bool, n_boot=10000, random_state=RANDOM_STATE):
    """Non-parametric percentile bootstrap -- identical method used for
    Indonesia's low-slope bin and Washington's slope-Mondrian bins."""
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
# 1. Reconstruct Italy calibration set + its nonconformity scores
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
wa = df[df['region'] == 'USA-WA'].reset_index(drop=True)
indo = df[df['region'] == 'Indonesia'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
wa_scaler = joblib.load('results/scaler_washington.joblib')
indo_scaler = joblib.load('results/scaler_indonesia.joblib')

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
assert list(model.classes_) == [0, 1]
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal
print(f'Reconstructed Italy calibration set: n={len(scores_cal_italy)} (expect 1104)')

X_wa = wa_scaler.transform(wa[FEATURES])
proba_wa = model.predict_proba(X_wa)
y_wa = wa[TARGET].values
proba_true_wa = proba_wa[np.arange(len(y_wa)), y_wa.astype(int)]

X_indo = indo_scaler.transform(indo[FEATURES])
proba_indo = model.predict_proba(X_indo)
y_indo = indo[TARGET].values
proba_true_indo = proba_indo[np.arange(len(y_indo)), y_indo.astype(int)]

curv_idx = FEATURES.index('curvature')
ita_cal_curv_std = X_cal[:, curv_idx]
wa_curv_std = X_wa[:, curv_idx]
indo_curv_std = X_indo[:, curv_idx]

# ---------------------------------------------------------------------------
# 2. Curvature tercile cutpoints from Italy calibration set's STANDARDIZED
#    curvature only (see module docstring for why standardized, not raw).
# ---------------------------------------------------------------------------
c1, c2 = np.quantile(ita_cal_curv_std, [1 / 3, 2 / 3])
print(f'Curvature tercile cutpoints (Italy calibration, STANDARDIZED curvature, i.e. z-scores): '
      f'c1={c1:.4f}, c2={c2:.4f}')
print('CONFIRMED DESIGN CHOICE, stated precisely (see module docstring for the full distinction): these '
      'are DISTRIBUTION-RELATIVE cutpoints (a fixed position within each region\'s own standardized '
      'curvature distribution), NOT physical-value cutpoints the way the slope cutpoints are (a fixed '
      'slope-angle threshold applied identically everywhere). What IS preserved from the slope design: '
      'fixed a priori, derived once from Italy calibration data only, never re-derived from Washington. '
      'What is NOT preserved: "the same absolute threshold value in every region" -- that only holds for '
      'slope because degrees-of-slope is directly comparable across regions; raw curvature is not (Italy: '
      'slope-unit-averaged total curvature; Washington: point-sampled profile curvature -- a documented '
      '~22x+ scale difference). Verified empirically before use: raw-curvature cutpoints applied to '
      'Washington give a near-degenerate mid bin (n=350, barely clearing Gate 2, not a meaningful '
      'subgroup); standardized-curvature cutpoints give a well-populated three-way split instead.')
print()

bin_labels = ['low', 'mid', 'high']
bin_ranges = {
    'low': f'(-inf, {c1:.4f}]', 'mid': f'({c1:.4f}, {c2:.4f}]', 'high': f'({c2:.4f}, +inf)',
}
ita_cal_bin = assign_bin(ita_cal_curv_std, c1, c2)
wa_bin = assign_bin(wa_curv_std, c1, c2)
indo_bin = assign_bin(indo_curv_std, c1, c2)

print('=== BIN SIZES (standardized curvature) ===')
for b in bin_labels:
    n_ita = (ita_cal_bin == b).sum()
    n_wa = (wa_bin == b).sum()
    n_indo = (indo_bin == b).sum()
    print(f'{b:5s} curv_std {bin_ranges[b]:<20s}  Italy_cal n={n_ita:4d}   Washington n={n_wa:5d}   Indonesia n={n_indo:4d}')
print()

# ---------------------------------------------------------------------------
# 3. GATE 2 CHECK -- must clear n>=300 per bin (Washington evaluation side)
#    before trusting any per-bin result, checked BEFORE computing coverage.
# ---------------------------------------------------------------------------
wa_bin_counts = pd.Series(wa_bin).value_counts().reindex(bin_labels)
print('=== GATE 2 CHECK: Washington curvature-tercile bin sizes ===')
print(wa_bin_counts)
gate2_ok = (wa_bin_counts >= 300).all()
print(f'All bins >= 300? {gate2_ok}')
if not gate2_ok:
    raise SystemExit('GATE 2 FAILED -- at least one Washington curvature-tercile bin has n<300. '
                      'STOPPING per the approved plan.')
print('GATE 2 PASSED.\n')

# ---------------------------------------------------------------------------
# 4. Per-bin q_hat (from Italy cal points in that curvature bin) + evaluate
#    Washington -- same structure as mondrian_slope_stratified.py.
# ---------------------------------------------------------------------------
rows = []
bootstrap_rows = []
wa_covered_by_alpha = {90: np.zeros(len(wa), dtype=bool), 95: np.zeros(len(wa), dtype=bool)}

for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal_italy[cal_mask]
    n_cal_bin = len(bin_scores_cal)

    wa_mask = wa_bin == b
    n_wa_bin = wa_mask.sum()
    bin_proba_true_wa = proba_true_wa[wa_mask]

    for alpha, nominal in ALPHAS:
        nominal_pct = int(nominal * 100)
        q_hat = conformal_qhat(bin_scores_cal, alpha)
        wa_covered = bin_proba_true_wa >= (1 - q_hat)
        wa_covered_by_alpha[nominal_pct][wa_mask] = wa_covered
        emp_cov = wa_covered.mean()
        gap = emp_cov - nominal

        ci_lo, ci_hi = bootstrap_coverage_ci(wa_covered)
        nominal_in_ci = ci_lo <= nominal <= ci_hi
        bootstrap_rows.append({
            'bin': b, 'nominal_coverage': nominal, 'n_washington': int(n_wa_bin),
            'empirical_coverage': emp_cov, 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi,
            'nominal_inside_ci': nominal_in_ci,
        })

        rows.append({
            'bin': b, 'curv_std_range': bin_ranges[b], 'n_italy_cal': n_cal_bin,
            'n_washington': int(n_wa_bin), 'nominal_coverage': nominal, 'q_hat': q_hat,
            'empirical_coverage': emp_cov, 'coverage_gap': gap,
            'stability_flag': stability_flag(n_cal_bin),
        })

per_bin = pd.DataFrame(rows)
print('=== PER-BIN CURVATURE-MONDRIAN RESULTS (Washington) ===')
print(per_bin.to_string(index=False))
print()

bootstrap_df = pd.DataFrame(bootstrap_rows)
print('=== WASHINGTON PER-BIN BOOTSTRAP 95% CI (10,000 resamples) ===')
print(bootstrap_df.to_string(index=False))
print()

unstable = per_bin[per_bin['stability_flag'] != 'OK']
if len(unstable) > 0:
    print('*** STABILITY WARNING: the following bins have too few Italy calibration points ***')
    print(unstable[['bin', 'n_italy_cal', 'stability_flag']].drop_duplicates().to_string(index=False))
else:
    print('All bins have >= 100 Italy calibration points (stable quantile estimates).')
print()

# ---------------------------------------------------------------------------
# 5. Pooled overall (curvature-Mondrian) vs the already-known slope-Mondrian
#    pooled result and the plain pooled-threshold result, for context.
# ---------------------------------------------------------------------------
pooled_rows = []
for alpha, nominal in ALPHAS:
    nominal_pct = int(nominal * 100)
    covered_all = wa_covered_by_alpha[nominal_pct]
    emp_cov = covered_all.mean()
    pooled_rows.append({
        'bin': 'ALL (pooled across curvature bins)', 'curv_std_range': 'n/a',
        'n_italy_cal': len(scores_cal_italy), 'n_washington': len(wa),
        'nominal_coverage': nominal, 'q_hat': np.nan, 'empirical_coverage': emp_cov,
        'coverage_gap': emp_cov - nominal, 'stability_flag': 'n/a',
    })
pooled = pd.DataFrame(pooled_rows)
print('=== POOLED OVERALL (curvature-Mondrian, per-bin thresholds), Washington ===')
print(pooled[['nominal_coverage', 'n_washington', 'empirical_coverage', 'coverage_gap']].to_string(index=False))
print()

final = pd.concat([per_bin, pooled], ignore_index=True)
final.to_csv('results/mondrian_curvature_stratified_washington.csv', index=False)
bootstrap_df.to_csv('results/mondrian_curvature_thirdregion_bootstrap_ci.csv', index=False)
print('Saved -> results/mondrian_curvature_stratified_washington.csv, '
      'results/mondrian_curvature_thirdregion_bootstrap_ci.csv')

# ---------------------------------------------------------------------------
# 6. Sanity/interpretation summary: is there a hidden subgroup failure in
#    any curvature bin, the way there was in Indonesia's low-slope bin?
# ---------------------------------------------------------------------------
print()
print('=== INTERPRETATION: hidden subgroup failure check (Washington) ===')
worst = per_bin.loc[per_bin['coverage_gap'].abs().idxmax()]
print(f"Largest |coverage gap| across all curvature bins/levels: bin={worst['bin']}, "
      f"nominal={worst['nominal_coverage']}, gap={worst['coverage_gap']:+.4f}")
ci_failures = bootstrap_df[~bootstrap_df['nominal_inside_ci']]
print(f'Bins/levels where the bootstrap CI excludes nominal: {len(ci_failures)} of {len(bootstrap_df)}')
if len(ci_failures) > 0:
    print(ci_failures.to_string(index=False))


# =============================================================================
# INDONESIA BRANCH (Task B: symmetric cross-stratification check) -- same
# fixed cutpoints (c1, c2) derived above from Italy calibration only, applied
# to Indonesia exactly as they were applied to Washington. Own output files;
# Washington's files above are untouched by this branch.
# =============================================================================
print()
print('=' * 78)
print('CURVATURE-STRATIFIED MONDRIAN: INDONESIA (symmetric cross-stratification check)')
print('=' * 78)

indo_bin_counts = pd.Series(indo_bin).value_counts().reindex(bin_labels)
print('=== GATE 2 CHECK: Indonesia curvature-tercile bin sizes ===')
print(indo_bin_counts)
gate2_ok_indo = (indo_bin_counts >= 300).all()
print(f'All bins >= 300? {gate2_ok_indo}')
if not gate2_ok_indo:
    raise SystemExit('GATE 2 FAILED -- at least one Indonesia curvature-tercile bin has n<300. STOPPING.')
print('GATE 2 PASSED.\n')

rows_indo = []
bootstrap_rows_indo = []
indo_covered_by_alpha = {90: np.zeros(len(indo), dtype=bool), 95: np.zeros(len(indo), dtype=bool)}

for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal_italy[cal_mask]
    n_cal_bin = len(bin_scores_cal)

    indo_mask = indo_bin == b
    n_indo_bin = indo_mask.sum()
    bin_proba_true_indo = proba_true_indo[indo_mask]

    for alpha, nominal in ALPHAS:
        nominal_pct = int(nominal * 100)
        q_hat = conformal_qhat(bin_scores_cal, alpha)
        indo_covered = bin_proba_true_indo >= (1 - q_hat)
        indo_covered_by_alpha[nominal_pct][indo_mask] = indo_covered
        emp_cov = indo_covered.mean()
        gap = emp_cov - nominal

        ci_lo, ci_hi = bootstrap_coverage_ci(indo_covered)
        nominal_in_ci = ci_lo <= nominal <= ci_hi
        bootstrap_rows_indo.append({
            'bin': b, 'nominal_coverage': nominal, 'n_indonesia': int(n_indo_bin),
            'empirical_coverage': emp_cov, 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi,
            'nominal_inside_ci': nominal_in_ci,
        })
        rows_indo.append({
            'bin': b, 'curv_std_range': bin_ranges[b], 'n_italy_cal': n_cal_bin,
            'n_indonesia': int(n_indo_bin), 'nominal_coverage': nominal, 'q_hat': q_hat,
            'empirical_coverage': emp_cov, 'coverage_gap': gap,
            'stability_flag': stability_flag(n_cal_bin),
        })

per_bin_indo = pd.DataFrame(rows_indo)
print('=== PER-BIN CURVATURE-MONDRIAN RESULTS (Indonesia) ===')
print(per_bin_indo.to_string(index=False))
print()

bootstrap_df_indo = pd.DataFrame(bootstrap_rows_indo)
print('=== INDONESIA PER-BIN BOOTSTRAP 95% CI (10,000 resamples) ===')
print(bootstrap_df_indo.to_string(index=False))
print()

pooled_rows_indo = []
for alpha, nominal in ALPHAS:
    nominal_pct = int(nominal * 100)
    covered_all = indo_covered_by_alpha[nominal_pct]
    emp_cov = covered_all.mean()
    pooled_rows_indo.append({
        'bin': 'ALL (pooled across curvature bins)', 'curv_std_range': 'n/a',
        'n_italy_cal': len(scores_cal_italy), 'n_indonesia': len(indo),
        'nominal_coverage': nominal, 'q_hat': np.nan, 'empirical_coverage': emp_cov,
        'coverage_gap': emp_cov - nominal, 'stability_flag': 'n/a',
    })
pooled_indo = pd.DataFrame(pooled_rows_indo)
print('=== POOLED OVERALL (curvature-Mondrian, per-bin thresholds), Indonesia ===')
print(pooled_indo[['nominal_coverage', 'n_indonesia', 'empirical_coverage', 'coverage_gap']].to_string(index=False))
print()

final_indo = pd.concat([per_bin_indo, pooled_indo], ignore_index=True)
final_indo.to_csv('results/mondrian_curvature_stratified_indonesia.csv', index=False)
bootstrap_df_indo.to_csv('results/mondrian_curvature_bootstrap_ci_indonesia.csv', index=False)
print('Saved -> results/mondrian_curvature_stratified_indonesia.csv, '
      'results/mondrian_curvature_bootstrap_ci_indonesia.csv')

print()
print('=== INTERPRETATION: hidden subgroup failure check (Indonesia) ===')
worst_indo = per_bin_indo.loc[per_bin_indo['coverage_gap'].abs().idxmax()]
print(f"Largest |coverage gap| across all curvature bins/levels: bin={worst_indo['bin']}, "
      f"nominal={worst_indo['nominal_coverage']}, gap={worst_indo['coverage_gap']:+.4f}")
ci_failures_indo = bootstrap_df_indo[~bootstrap_df_indo['nominal_inside_ci']]
print(f'Bins/levels where the bootstrap CI excludes nominal: {len(ci_failures_indo)} of {len(bootstrap_df_indo)}')
if len(ci_failures_indo) > 0:
    print(ci_failures_indo.to_string(index=False))
