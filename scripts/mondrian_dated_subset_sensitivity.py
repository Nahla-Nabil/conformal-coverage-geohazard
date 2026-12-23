"""
Sensitivity check: does the low-slope non-replication finding hold on a
temporally-clean Washington subset (specific, genuine Date_Min only), or
does it depend on the sparse/heterogeneous dating that dominates the full
scoped presence set?

FILTER LOGIC, VERIFIED BEFORE USE, NOT ASSUMED: the earlier Gate 3 note
described Washington's dating as "many records null or bracketed as
prehistoric (>150yr)". Checked against the ancillary all-fields table's
`Age` column (the actual Bulletin 82 schema field carrying that "Pre-Historic
(>150yrs)" / "Historic (<150yrs)" categorical language) joined on USGS_ID:
for THIS specific scoped subset (WA WGS, Confidence=8, n=12,200), the `Age`
field is 100% null -- that categorical bucket is a real field in the
national compilation's schema, but Bulletin 82 / WA WGS does not populate it
for its own records. So the filter here reduces to the simpler, still
faithful-to-intent criterion: keep only records with a genuine, specific
Date_Min value (not null). This excludes 11,724 of 12,200 records (96.1%),
leaving n=476 (years 1948-2021, median 2009).

Design: the dated presence subset is freshly re-sampled from the raw
presence CSV against the derivative raster (mirrors
build_thirdregion_dataset.py's exact sampling procedure, independently
re-verified here rather than assumed aligned with thirdregion_eval.csv's
row order). Pseudo-absence points are not dateable (they are not landslide
records), so a same-size RANDOM_STATE=42 subsample of the ALREADY
GENERATED, ALREADY VERIFIED Washington pseudo-absence pool (n=12,190) is
used, preserving the 1:1 presence:absence balance principle used everywhere
else in this project rather than introducing class imbalance as a
side-effect of this sensitivity check.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
import rasterio
from rasterio.sample import sample_gen
from shapely.geometry import Point
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [(0.10, 0.90), (0.05, 0.95)]
STABILITY_UNSTABLE = 50
STABILITY_CAUTION = 100
N_BOOT = 10000

PRESENCE_CSV = 'data/washington/vectors/wa_region3_presence_raw.csv'
DERIV_RASTER = 'data/washington/rasters/wa_region3_derivatives.tif'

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
# 1. Filter to genuine-dated presence records, report exclusion count.
# ---------------------------------------------------------------------------
presence_raw = pd.read_csv(PRESENCE_CSV)
n_total = len(presence_raw)
dated = presence_raw[presence_raw['Date_Min'].notna()].reset_index(drop=True)
n_dated = len(dated)
print(f'Scoped Washington presence: n={n_total}')
print(f'Genuine specific Date_Min (not null): n={n_dated} ({100*n_dated/n_total:.1f}%)')
print(f'Excluded (null Date_Min): n={n_total - n_dated} ({100*(n_total-n_dated)/n_total:.1f}%)')
print(f'(Note: the ancillary Age field -- "Pre-Historic (>150yrs)"/"Historic (<150yrs)" -- is 100% null '
      f'for this scoped subset; Bulletin 82/WA WGS does not populate that field, so the filter here is '
      f'simply "Date_Min not null", not an exclusion of a populated prehistoric bucket.)')
print()

# ---------------------------------------------------------------------------
# 2. Re-sample the dated presence subset against the derivative raster
#    (mirrors build_thirdregion_dataset.py's exact procedure).
# ---------------------------------------------------------------------------
dated_gdf = gpd.GeoDataFrame(
    dated, geometry=[Point(lon, lat) for lon, lat in zip(dated['Lon_W'], dated['Lat_N'])], crs='EPSG:4326'
).to_crs('EPSG:32610')

with rasterio.open(DERIV_RASTER) as src:
    band_names = [src.descriptions[b] for b in range(4)]
    assert band_names == ['slope_deg', 'profile_curvature', 'northness', 'eastness']
    coords = [(geom.x, geom.y) for geom in dated_gdf.geometry]
    vals = np.array(list(sample_gen(src, coords)), dtype=np.float64)

valid = np.isfinite(vals).all(axis=1)
n_dropped = (~valid).sum()
print(f'Dated presence points dropped for DEM nodata: {n_dropped} / {n_dated}')
vals = vals[valid]
n_dated_valid = len(vals)
print(f'Final dated presence count: n={n_dated_valid}')
print()

dated_presence_df = pd.DataFrame(vals, columns=FEATURES)
dated_presence_df[TARGET] = 1

# ---------------------------------------------------------------------------
# 3. Matched pseudo-absence: random subsample of the SAME size from the
#    already-generated, already-verified n=12,190 Washington absence pool.
# ---------------------------------------------------------------------------
wa_full_eval = pd.read_csv('results/thirdregion_eval.csv')
wa_absence_pool = wa_full_eval[wa_full_eval[TARGET] == 0].reset_index(drop=True)
print(f'Washington pseudo-absence pool: n={len(wa_absence_pool)}')
rng = np.random.default_rng(RANDOM_STATE)
sample_idx = rng.choice(len(wa_absence_pool), size=n_dated_valid, replace=False)
matched_absence_df = wa_absence_pool.iloc[sample_idx][FEATURES + [TARGET]].reset_index(drop=True)
print(f'Matched pseudo-absence subsample: n={len(matched_absence_df)}')
print()

wa_dated = pd.concat([dated_presence_df, matched_absence_df], ignore_index=True)
print(f'=== Dated-subset Washington dataset: n={len(wa_dated)} (target balance: {wa_dated[TARGET].value_counts().to_dict()}) ===')
print()

# ---------------------------------------------------------------------------
# 4. Reconstruct Italy calibration + apply the model, exactly as in
#    mondrian_slope_stratified.py.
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
wa_scaler = joblib.load('results/scaler_washington.joblib')  # same scaler as the full Washington set
assert list(model.classes_) == [0, 1]

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal

X_wa_dated = wa_scaler.transform(wa_dated[FEATURES])
proba_wa_dated = model.predict_proba(X_wa_dated)
y_wa_dated = wa_dated[TARGET].values
proba_true_wa_dated = proba_wa_dated[np.arange(len(y_wa_dated)), y_wa_dated.astype(int)]

# ---------------------------------------------------------------------------
# 5. Slope tercile cutpoints -- SAME fixed, full-precision, Italy-calibration
#    cutpoints used throughout (not re-derived here).
# ---------------------------------------------------------------------------
ita_cal_slope = ita_cal['slope'].values
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Slope tercile cutpoints (Italy calibration, full precision): c1={c1!r}, c2={c2!r}')
print(f'(rounded: c1={c1:.3f}, c2={c2:.3f}, expect 7.079/10.803)')
print()

ita_cal_bin = assign_bin(ita_cal_slope, c1, c2)
wa_dated_bin = assign_bin(wa_dated['slope'].values, c1, c2)

# ---------------------------------------------------------------------------
# 6. GATE 2 CHECK -- must clear n>=300 per bin BEFORE trusting any result.
# ---------------------------------------------------------------------------
bin_labels = ['low', 'mid', 'high']
wa_dated_bin_counts = pd.Series(wa_dated_bin).value_counts().reindex(bin_labels).fillna(0).astype(int)
print('=== GATE 2 CHECK: dated-subset Washington slope-tercile bin sizes ===')
print(wa_dated_bin_counts)
gate2_ok = (wa_dated_bin_counts >= 300).all()
print(f'All bins >= 300? {gate2_ok}')
if not gate2_ok:
    print()
    print('*** GATE 2 FAILED -- reporting honestly rather than forcing the analysis. ***')
    print('The dated-only Washington subset (n={}) cannot support a reliable 3-bin Mondrian '
          'split at the n>=300 threshold used throughout this project. Stopping before computing '
          'per-bin coverage or bootstrap CIs on an undersized sample.'.format(len(wa_dated)))
    import sys
    pd.DataFrame([{'gate2_passed': False, 'n_dated_valid': n_dated_valid,
                    **{f'n_{b}': int(wa_dated_bin_counts[b]) for b in bin_labels}}]) \
        .to_csv('results/mondrian_slope_stratified_washington_dated_subset.csv', index=False)
    print('Saved (Gate-2-failure record) -> results/mondrian_slope_stratified_washington_dated_subset.csv')
    sys.exit(0)
print('GATE 2 PASSED.\n')

# ---------------------------------------------------------------------------
# 7. Per-bin Mondrian coverage (dated Washington subset) + bootstrap CI.
# ---------------------------------------------------------------------------
rows = []
bootstrap_rows = []
for b in bin_labels:
    cal_mask = ita_cal_bin == b
    bin_scores_cal = scores_cal_italy[cal_mask]
    n_cal_bin = len(bin_scores_cal)

    wa_mask = wa_dated_bin == b
    n_wa_bin = wa_mask.sum()
    bin_proba_true_wa = proba_true_wa_dated[wa_mask]

    for alpha, nominal in ALPHAS:
        q_hat = conformal_qhat(bin_scores_cal, alpha)
        wa_covered = bin_proba_true_wa >= (1 - q_hat)
        emp_cov = wa_covered.mean() if n_wa_bin > 0 else np.nan
        gap = emp_cov - nominal if n_wa_bin > 0 else np.nan

        ci_lo, ci_hi = bootstrap_coverage_ci(wa_covered) if n_wa_bin > 0 else (np.nan, np.nan)
        nominal_in_ci = (ci_lo <= nominal <= ci_hi) if n_wa_bin > 0 else None
        bootstrap_rows.append({
            'bin': b, 'nominal_coverage': nominal, 'n_washington_dated': int(n_wa_bin),
            'empirical_coverage': emp_cov, 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi,
            'nominal_inside_ci': nominal_in_ci,
        })
        rows.append({
            'bin': b, 'n_italy_cal': n_cal_bin, 'n_washington_dated': int(n_wa_bin),
            'nominal_coverage': nominal, 'q_hat': q_hat, 'empirical_coverage': emp_cov,
            'coverage_gap': gap, 'stability_flag': stability_flag(n_cal_bin),
        })

per_bin = pd.DataFrame(rows)
print('=== PER-BIN MONDRIAN RESULTS -- DATED-ONLY WASHINGTON SUBSET ===')
print(per_bin.to_string(index=False))
print()

bootstrap_df = pd.DataFrame(bootstrap_rows)
print('=== BOOTSTRAP 95% CI, DATED-ONLY WASHINGTON SUBSET ===')
print(bootstrap_df.to_string(index=False))
print()

per_bin.to_csv('results/mondrian_slope_stratified_washington_dated_subset.csv', index=False)
bootstrap_df.to_csv('results/mondrian_dated_subset_bootstrap_ci.csv', index=False)
print('Saved -> results/mondrian_slope_stratified_washington_dated_subset.csv, '
      'results/mondrian_dated_subset_bootstrap_ci.csv')
print()

# ---------------------------------------------------------------------------
# 8. Region-difference bootstrap CI (dated-only Washington vs Indonesia),
#    low bin only -- same method as lowbin_region_difference_bootstrap.py.
# ---------------------------------------------------------------------------
indo = pd.read_csv('results/indonesia_eval.csv')
indo_low_mask = indo['slope'].values <= c1
indo_low = indo[indo_low_mask].reset_index(drop=True)
print(f'Indonesia low-slope bin (unchanged): n={len(indo_low)}')

wa_dated_low_mask = wa_dated_bin == 'low'
n_wa_dated_low = wa_dated_low_mask.sum()
print(f'Washington DATED-SUBSET low-slope bin: n={n_wa_dated_low}')
print()

diff_rows = []
rng_master = np.random.default_rng(RANDOM_STATE)
for alpha, nominal in ALPHAS:
    q_hat = conformal_qhat(scores_cal_italy[ita_cal_bin == 'low'], alpha)

    indo_proba_true = np.where(indo_low[TARGET] == 1, indo_low['proba_class1'], 1 - indo_low['proba_class1'])
    indo_covered = (indo_proba_true >= (1 - q_hat))
    wa_dated_covered = (proba_true_wa_dated[wa_dated_low_mask] >= (1 - q_hat))

    indo_point_est = indo_covered.mean()
    wa_point_est = wa_dated_covered.mean()
    diff_point_est = wa_point_est - indo_point_est

    n_indo, n_wa = len(indo_covered), len(wa_dated_covered)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        indo_sample = rng_master.choice(indo_covered, size=n_indo, replace=True)
        wa_sample = rng_master.choice(wa_dated_covered, size=n_wa, replace=True)
        diffs[i] = wa_sample.mean() - indo_sample.mean()
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    excludes_zero = not (ci_lo <= 0 <= ci_hi)

    print(f'alpha={alpha:.2f} (nominal {nominal:.0%}): Indonesia={indo_point_est:.4f}, '
          f'Washington(dated)={wa_point_est:.4f}, diff={diff_point_est:+.4f}, '
          f'95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}], excludes zero: {excludes_zero}')

    diff_rows.append({
        'nominal_coverage': nominal, 'q_hat': q_hat, 'n_indonesia': n_indo, 'n_washington_dated': n_wa,
        'indonesia_coverage': indo_point_est, 'washington_dated_coverage': wa_point_est,
        'difference_wa_minus_indo': diff_point_est, 'diff_ci_95_lower': ci_lo, 'diff_ci_95_upper': ci_hi,
        'excludes_zero': excludes_zero,
    })

diff_df = pd.DataFrame(diff_rows)
diff_df.to_csv('results/lowbin_region_difference_bootstrap_ci_dated_subset.csv', index=False)
print()
print('Saved -> results/lowbin_region_difference_bootstrap_ci_dated_subset.csv')

# ---------------------------------------------------------------------------
# 9. Plain verdict
# ---------------------------------------------------------------------------
print()
print('=== VERDICT ===')
low_bin_row_90 = per_bin[(per_bin['bin'] == 'low') & (per_bin['nominal_coverage'] == 0.90)].iloc[0]
low_bin_row_95 = per_bin[(per_bin['bin'] == 'low') & (per_bin['nominal_coverage'] == 0.95)].iloc[0]
replicates = (low_bin_row_90['coverage_gap'] > -0.05) and (low_bin_row_95['coverage_gap'] > -0.05)
print(f"Dated-subset Washington low-bin coverage: 90%->{low_bin_row_90['empirical_coverage']:.4f} "
      f"(gap {low_bin_row_90['coverage_gap']:+.4f}), 95%->{low_bin_row_95['empirical_coverage']:.4f} "
      f"(gap {low_bin_row_95['coverage_gap']:+.4f})")
print(f"Non-replication (no severe collapse the way Indonesia's does) still holds? {replicates}")
