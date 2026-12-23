"""
Task D: exploratory check on the temporally-clean Washington low-slope bin.

Gate 2 failed on the full dated-only Washington subset (n=476: low=255,
mid=85, high=612) -- see mondrian_dated_subset_sensitivity.py. The low bin
specifically was the closest to the n>=300 threshold. This script runs that
one bin ONLY, explicitly labeled exploratory/sub-threshold -- NOT a
confirmatory result, and not to be cited as if it cleared Gate 2. The point
is transparency (report what a smaller, cleaner sample suggests) without
pretending it carries the same evidentiary weight as the full-sample result.

Reuses the exact same dated-presence re-sampling and matched-pseudo-absence
approach already established and verified in
mondrian_dated_subset_sensitivity.py.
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
N_BOOT = 10000
GATE2_THRESHOLD = 300

PRESENCE_CSV = 'data/washington/vectors/wa_region3_presence_raw.csv'
DERIV_RASTER = 'data/washington/rasters/wa_region3_derivatives.tif'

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


# ---------------------------------------------------------------------------
# 1. Rebuild the dated-only Washington subset (identical to
#    mondrian_dated_subset_sensitivity.py -- re-derived here, not loaded from
#    a cache, so this script is self-contained and reproducible on its own).
# ---------------------------------------------------------------------------
presence_raw = pd.read_csv(PRESENCE_CSV)
dated = presence_raw[presence_raw['Date_Min'].notna()].reset_index(drop=True)
print(f'Genuine specific Date_Min presence records: n={len(dated)}')

dated_gdf = gpd.GeoDataFrame(
    dated, geometry=[Point(lon, lat) for lon, lat in zip(dated['Lon_W'], dated['Lat_N'])], crs='EPSG:4326'
).to_crs('EPSG:32610')

with rasterio.open(DERIV_RASTER) as src:
    band_names = [src.descriptions[b] for b in range(4)]
    assert band_names == ['slope_deg', 'profile_curvature', 'northness', 'eastness']
    coords = [(geom.x, geom.y) for geom in dated_gdf.geometry]
    vals = np.array(list(sample_gen(src, coords)), dtype=np.float64)

valid = np.isfinite(vals).all(axis=1)
vals = vals[valid]
n_dated_valid = len(vals)
print(f'Dated presence after DEM-nodata drop: n={n_dated_valid} (expect 476, 0 dropped)')

dated_presence_df = pd.DataFrame(vals, columns=FEATURES)
dated_presence_df[TARGET] = 1

wa_full_eval = pd.read_csv('results/thirdregion_eval.csv')
wa_absence_pool = wa_full_eval[wa_full_eval[TARGET] == 0].reset_index(drop=True)
rng = np.random.default_rng(RANDOM_STATE)
sample_idx = rng.choice(len(wa_absence_pool), size=n_dated_valid, replace=False)
matched_absence_df = wa_absence_pool.iloc[sample_idx][FEATURES + [TARGET]].reset_index(drop=True)

wa_dated = pd.concat([dated_presence_df, matched_absence_df], ignore_index=True)
print(f'Dated-subset Washington dataset: n={len(wa_dated)} (balanced 1:1)\n')

# ---------------------------------------------------------------------------
# 2. Reconstruct Italy calibration + slope cutpoints (full precision).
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
wa_scaler = joblib.load('results/scaler_washington.joblib')

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal

c1, c2 = np.quantile(ita_cal['slope'].values, [1 / 3, 2 / 3])
print(f'Slope cutpoints (full precision): c1={c1!r}, c2={c2!r} (rounded 7.079/10.803)')

ita_cal_low_mask = ita_cal['slope'].values <= c1
wa_dated_low_mask = wa_dated['slope'].values <= c1
n_low = wa_dated_low_mask.sum()
print(f'Dated-subset Washington LOW bin: n={n_low} (Gate 2 threshold: {GATE2_THRESHOLD} -- '
      f'{"CLEARS" if n_low >= GATE2_THRESHOLD else "BELOW THRESHOLD"})')
print()

X_wa_dated = wa_scaler.transform(wa_dated[FEATURES])
proba_wa_dated = model.predict_proba(X_wa_dated)
y_wa_dated = wa_dated[TARGET].values
proba_true_wa_dated = proba_wa_dated[np.arange(len(y_wa_dated)), y_wa_dated.astype(int)]

# ---------------------------------------------------------------------------
# 3. EXPLORATORY (sub-threshold) low-bin coverage + bootstrap CI.
# ---------------------------------------------------------------------------
rows = []
for alpha, nominal in ALPHAS:
    bin_scores_cal = scores_cal_italy[ita_cal_low_mask]
    q_hat = conformal_qhat(bin_scores_cal, alpha)

    bin_proba_true = proba_true_wa_dated[wa_dated_low_mask]
    covered = bin_proba_true >= (1 - q_hat)
    emp_cov = covered.mean()
    gap = emp_cov - nominal
    ci_lo, ci_hi = bootstrap_coverage_ci(covered)
    ci_width = ci_hi - ci_lo

    rows.append({
        'label': 'EXPLORATORY (n below the n>=300 threshold; reported for transparency, not as confirmatory evidence)',
        'bin': 'low', 'n_washington_dated': int(n_low), 'gate2_threshold': GATE2_THRESHOLD,
        'gate2_cleared': bool(n_low >= GATE2_THRESHOLD),
        'nominal_coverage': nominal, 'q_hat': q_hat, 'empirical_coverage': emp_cov,
        'coverage_gap': gap, 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi, 'ci_width': ci_width,
        'nominal_inside_ci': ci_lo <= nominal <= ci_hi,
    })

exploratory_df = pd.DataFrame(rows)
print('=== EXPLORATORY (SUB-THRESHOLD) LOW-BIN RESULT -- Washington, dated-only subset ===')
print('LABEL: exploratory (n below the n>=300 threshold; reported for transparency, not as confirmatory evidence)')
print(exploratory_df.drop(columns=['label']).to_string(index=False))
print()

# Compare CI width against the full-sample (n=7,523) low-bin CI for context.
full_sample_ci = pd.read_csv('results/mondrian_thirdregion_bootstrap_ci.csv')
full_low = full_sample_ci[full_sample_ci['bin'] == 'low']
print('=== CI WIDTH COMPARISON: exploratory (n={}) vs full-sample (n=7,523) low bin ==='.format(n_low))
for _, exp_row in exploratory_df.iterrows():
    full_row = full_low[full_low['nominal_coverage'] == exp_row['nominal_coverage']].iloc[0]
    print(f"  nominal={exp_row['nominal_coverage']:.2f}: exploratory CI width={exp_row['ci_width']:.4f} "
          f"vs full-sample CI width={full_row['ci_95_upper']-full_row['ci_95_lower']:.4f} "
          f"({exp_row['ci_width']/(full_row['ci_95_upper']-full_row['ci_95_lower']):.1f}x wider)")
print()

# ---------------------------------------------------------------------------
# 4. Consistency verdict: does this exploratory result point the same
#    direction as the full-sample non-replication finding, or something else?
# ---------------------------------------------------------------------------
print('=== VERDICT ===')
for _, row in exploratory_df.iterrows():
    direction = 'OVER-coverage/near-nominal (consistent with full-sample non-replication)' if row['coverage_gap'] > -0.05 \
        else 'UNDER-coverage (would hint at something different from the full-sample finding)'
    print(f"  nominal={row['nominal_coverage']:.2f}: empirical={row['empirical_coverage']:.4f}, "
          f"gap={row['coverage_gap']:+.4f} -> {direction}")
consistent = (exploratory_df['coverage_gap'] > -0.05).all()
print(f'\nExploratory result consistent with full-sample non-replication finding? {consistent}')
print('(Reminder: this is exploratory, sub-threshold evidence -- it does not confirm or strengthen the '
      'full-sample finding on its own, it only checks for a glaring contradiction.)')

exploratory_df.to_csv('results/mondrian_slope_stratified_washington_dated_lowbin_exploratory.csv', index=False)
print('\nSaved -> results/mondrian_slope_stratified_washington_dated_lowbin_exploratory.csv')
