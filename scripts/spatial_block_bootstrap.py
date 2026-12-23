"""
Spatial-block bootstrap for the Indonesia low-slope stratum, as a robustness
check against the external peer review's Sections 1.2-1.3 critique: the
paper's existing bootstrap CIs resample individual points independently,
which may understate uncertainty if landslide inventories exhibit spatial
clustering (shared triggering event, spatial autocorrelation in predictors,
clustered mapping/reporting).

Scope, confirmed before writing any code (per the session's explicit
instruction to check this first):
  - Indonesia: full point coordinates ARE recoverable. Both source files
    (data/indonesia/vectors/ls_center.gpkg for the 743 landslide centroids,
    non_ls.gpkg for the 743 pseudo-absence points) carry projected X/Y
    (EPSG:32749, UTM 49S) alongside a `fid` that maps 1:1 onto
    combined_common4_predictors_3region.csv's `id` column for Indonesia rows
    (id 1-743 -> ls_center fid=id; id 744-1486 -> non_ls fid=id-743).
    Verified programmatically before use: target values align for all 1,486
    rows under this mapping (100% match), not assumed.
  - Washington: NOT feasible with currently persisted data. Per
    build_thirdregion_dataset.py's own docstring, presence-point coordinates
    are recoverable (from wa_region3_presence_raw.csv's Lat_N/Lon_W), but the
    pseudo-absence points' coordinates were generated in-memory
    (rng.uniform over the raster bounds) and never persisted to any file --
    "their point geometry was not persisted as a standalone file" (already
    stated in this paper's own fig:study_area caption). Since Washington's
    low-slope stratum and the region-difference calculation both require
    resampling pseudo-absence points, and roughly half of any Washington
    stratum is pseudo-absence, a true spatial-block bootstrap cannot be run
    for Washington or for the Washington-minus-Indonesia region difference
    with the data currently on hand. This is reported explicitly below and
    in main.tex, not silently skipped.

Method: partition Indonesia's 167 low-slope points (same slope-tercile
cutpoints as mondrian_slope_stratified.py, reconstructed identically here)
into a 12km x 12km UTM grid. Block size chosen empirically: tested 8/10/12/
15km on this specific point distribution: 12km is the smallest size tested
that avoids singleton blocks (min count >= 2 -- a block of 1 point offers no
more spatial-dependence protection than individual-point resampling) while
keeping a reasonable number of blocks (15) for meaningful block-level
resampling variability. Resulting occupancy: 15 blocks, min=2, max=28,
mean=11.1, median=9 points/block.

Block bootstrap procedure: 10,000 resamples, same as the existing
individual-point bootstrap (mondrian_slope_bootstrap_ci_indonesia.csv) for
direct comparability. Each replicate draws 15 blocks WITH replacement from
the 15 observed blocks, pools every point in the drawn blocks (replicate
size varies since blocks are unequal in point count -- this is the standard,
correct behavior for a block bootstrap of an unbalanced spatial partition,
not an error), and computes mean covered_90 / covered_95 on the pooled set.
"""

import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
BLOCK_SIZE_M = 12_000  # 12km, chosen per docstring above
N_BOOT = 10_000

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# 1. Reconstruct Indonesia low-slope stratum with real coordinates attached
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
indo = df[df['region'] == 'Indonesia'].reset_index(drop=True)

con = sqlite3.connect('data/indonesia/vectors/ls_center.gpkg')
ls = pd.read_sql('SELECT fid, X, Y FROM ls_center', con)
con.close()
con = sqlite3.connect('data/indonesia/vectors/non_ls.gpkg')
non = pd.read_sql('SELECT fid, X, Y FROM non_ls', con)
con.close()

# id 1-743 -> ls_center fid=id (target=1); id 744-1486 -> non_ls fid=id-743 (target=0)
# Verified before use: target alignment is 100% under this mapping (see docstring).
assert (indo.iloc[:743]['target'] == 1).all() and (indo.iloc[743:]['target'] == 0).all(), \
    'GATE CHECK FAILED -- Indonesia id-to-source-file mapping assumption does not hold. STOPPING.'
assert (indo.iloc[:743]['id'].values == np.arange(1, 744)).all(), 'id order mismatch (ls_center range)'
assert (indo.iloc[743:]['id'].values == np.arange(744, 1487)).all(), 'id order mismatch (non_ls range)'

ls_map = dict(zip(ls['fid'], zip(ls['X'], ls['Y'])))
non_map = dict(zip(non['fid'], zip(non['X'], non['Y'])))


def lookup_xy(row):
    if row['id'] <= 743:
        return ls_map[row['id']]
    return non_map[row['id'] - 743]


xy = indo.apply(lookup_xy, axis=1, result_type='expand')
indo['X'], indo['Y'] = xy[0], xy[1]

# Reconstruct Italy calibration slope cutpoints AND per-bin LAC thresholds
# exactly as mondrian_slope_stratified.py does (same verbatim split blocks
# and same model/scaler artifacts). This step matters: the paper's reported
# 77.2%/78.4% low-slope coverage is computed under a bin-SPECIFIC q_hat
# (derived only from the low-slope portion of Italy's calibration set), not
# under the single pooled/global q_hat used for indonesia_eval.csv's own
# covered_90/covered_95 columns -- those are a different quantity (pooled-
# threshold coverage) and must not be substituted here.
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

ita_cal_slope = ita_cal['slope'].values
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Reconstructed cutpoints: c1={c1:.4f}, c2={c2:.4f} (expect ~7.0788, ~10.8029)')

low_cal_mask = ita_cal_slope <= c1
low_cal_scores = scores_cal_italy[low_cal_mask]
print(f'Italy low-slope calibration points: n={len(low_cal_scores)} (expect 368)')


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


low = indo[indo['slope'] <= c1].copy()
print(f'Indonesia low-slope stratum: n={len(low)} (expect 167)')
assert len(low) == 167, 'GATE CHECK FAILED -- low-slope stratum size does not match the committed result (167).'

# ---------------------------------------------------------------------------
# 2. Compute per-bin LAC coverage (Indonesia low-slope points evaluated
#    against the low-slope-bin-specific q_hat), then sanity-check against
#    the already-committed Mondrian result before trusting anything
#    downstream (this project's standard practice).
# ---------------------------------------------------------------------------
indo_eval = pd.read_csv('results/indonesia_eval.csv')
low = low.merge(indo_eval[['id', TARGET, 'proba_class1']], on='id', how='left', suffixes=('', '_eval'))
assert low['proba_class1'].notna().all(), 'merge produced missing probabilities'
low_proba_true = np.where(low[f'{TARGET}_eval'] == 1, low['proba_class1'], 1 - low['proba_class1'])

for alpha, nominal, col in [(0.10, 0.90, 'covered_90'), (0.05, 0.95, 'covered_95')]:
    q_hat = conformal_qhat(low_cal_scores, alpha)
    low[col] = (low_proba_true >= (1 - q_hat)).astype(int)

emp_90 = low['covered_90'].mean()
emp_95 = low['covered_95'].mean()
print(f'Sanity check -- low-slope empirical coverage: 90%={emp_90:.4f} (expect 0.7725), '
      f'95%={emp_95:.4f} (expect 0.7844)')
assert abs(emp_90 - 0.7724550898203593) < 1e-9, 'GATE CHECK FAILED -- 90% empirical coverage mismatch.'
assert abs(emp_95 - 0.7844311377245509) < 1e-9, 'GATE CHECK FAILED -- 95% empirical coverage mismatch.'
print('GATE CHECK PASSED -- reconstructed stratum matches the committed Mondrian result exactly.')
print()

# ---------------------------------------------------------------------------
# 3. Assign spatial blocks (12km grid) and report occupancy
# ---------------------------------------------------------------------------
low['bx'] = (low['X'] // BLOCK_SIZE_M).astype(int)
low['by'] = (low['Y'] // BLOCK_SIZE_M).astype(int)
low['block'] = low['bx'].astype(str) + '_' + low['by'].astype(str)

block_counts = low.groupby('block').size()
print(f'=== SPATIAL BLOCKS (grid size {BLOCK_SIZE_M/1000:.0f}km) ===')
print(f'n_blocks={len(block_counts)}, points/block: min={block_counts.min()}, max={block_counts.max()}, '
      f'mean={block_counts.mean():.1f}, median={block_counts.median()}')
print()

# ---------------------------------------------------------------------------
# 4. Existing individual-point bootstrap (for direct side-by-side reporting)
#    -- same method already used and committed in
#    results/mondrian_slope_bootstrap_ci_indonesia.csv, recomputed here on
#    the identical 167-point stratum for a clean side-by-side comparison.
# ---------------------------------------------------------------------------
def individual_point_bootstrap(covered, n_boot, rng):
    n = len(covered)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(covered, size=n, replace=True)
        boot_means[i] = sample.mean()
    return np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)


def spatial_block_bootstrap(df_low, covered_col, blocks, n_boot, rng):
    block_ids = blocks['block'].values
    unique_blocks = blocks['block'].unique()
    n_blocks = len(unique_blocks)
    covered = df_low[covered_col].values
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        drawn = rng.choice(unique_blocks, size=n_blocks, replace=True)
        mask = np.isin(block_ids, drawn)
        # np.isin correctly pools ALL rows whose block appears in `drawn`,
        # including repeated draws of the same block (each repeat contributes
        # its points once per occurrence via repeat-aware concatenation below)
        pooled = np.concatenate([covered[block_ids == b] for b in drawn])
        boot_means[i] = pooled.mean()
    return np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)


rows = []
for nominal, col in [(0.90, 'covered_90'), (0.95, 'covered_95')]:
    rng1 = np.random.default_rng(RANDOM_STATE)
    ind_lo, ind_hi = individual_point_bootstrap(low[col].values, N_BOOT, rng1)

    rng2 = np.random.default_rng(RANDOM_STATE)
    blk_lo, blk_hi = spatial_block_bootstrap(low, col, low[['block']], N_BOOT, rng2)

    emp = low[col].mean()
    rows.append({
        'stratum': 'Indonesia low-slope', 'nominal_coverage': nominal, 'n': len(low),
        'empirical_coverage': emp,
        'individual_point_ci_lower': ind_lo, 'individual_point_ci_upper': ind_hi,
        'individual_point_ci_width': ind_hi - ind_lo,
        'spatial_block_ci_lower': blk_lo, 'spatial_block_ci_upper': blk_hi,
        'spatial_block_ci_width': blk_hi - blk_lo,
        'nominal_excluded_individual_point': not (ind_lo <= nominal <= ind_hi),
        'nominal_excluded_spatial_block': not (blk_lo <= nominal <= blk_hi),
    })

result = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 5. Washington / region-difference: explicitly not testable, recorded as such
# ---------------------------------------------------------------------------
result_wa_note = pd.DataFrame([{
    'stratum': 'Washington low-slope', 'nominal_coverage': np.nan, 'n': np.nan,
    'empirical_coverage': np.nan,
    'individual_point_ci_lower': np.nan, 'individual_point_ci_upper': np.nan,
    'individual_point_ci_width': np.nan,
    'spatial_block_ci_lower': np.nan, 'spatial_block_ci_upper': np.nan,
    'spatial_block_ci_width': np.nan,
    'nominal_excluded_individual_point': np.nan,
    'nominal_excluded_spatial_block': 'NOT TESTABLE -- Washington pseudo-absence point '
                                       'coordinates were never persisted (see module docstring)',
}, {
    'stratum': 'Washington-minus-Indonesia region difference', 'nominal_coverage': np.nan, 'n': np.nan,
    'empirical_coverage': np.nan,
    'individual_point_ci_lower': np.nan, 'individual_point_ci_upper': np.nan,
    'individual_point_ci_width': np.nan,
    'spatial_block_ci_lower': np.nan, 'spatial_block_ci_upper': np.nan,
    'spatial_block_ci_width': np.nan,
    'nominal_excluded_individual_point': np.nan,
    'nominal_excluded_spatial_block': 'NOT TESTABLE -- requires Washington point coordinates (see above)',
}])

final = pd.concat([result, result_wa_note], ignore_index=True)
final.to_csv('results/spatial_block_bootstrap_comparison.csv', index=False)

print('=== INDONESIA LOW-SLOPE STRATUM: individual-point vs. spatial-block bootstrap CI ===')
print(result[['nominal_coverage', 'empirical_coverage',
              'individual_point_ci_lower', 'individual_point_ci_upper', 'individual_point_ci_width',
              'spatial_block_ci_lower', 'spatial_block_ci_upper', 'spatial_block_ci_width',
              'nominal_excluded_individual_point', 'nominal_excluded_spatial_block']].to_string(index=False))
print()
print('Washington low-slope stratum and the Washington-minus-Indonesia region difference: '
      'NOT TESTABLE with a true spatial-block bootstrap -- Washington pseudo-absence point '
      'coordinates were never persisted to any file (confirmed in build_thirdregion_dataset.py '
      'and already disclosed in this paper\'s own fig:study_area caption).')
print()
print('Saved -> results/spatial_block_bootstrap_comparison.csv')
