"""
Task 2 (reviewer-defense round): spatial-support mismatch sensitivity check.

The paper documents (Table: cross-regional heterogeneity) that Italy's
predictors are POLYGON-AVERAGED over 7,360 slope units (~4,100 km^2 total,
Alvioli et al. 2024), while Indonesia's and Washington's predictors are
POINT-SAMPLED at raster locations. This is currently treated as an
undemonstrated limitation. This script attempts one concrete check: does
coarsening Indonesia's point predictors into areal averages (closer to
Italy's own spatial support) change the already-reported coverage numbers?

Cell size choice:
  Italy's average slope-unit footprint = 4,100 km^2 / 7,360 units
  = 0.55707 km^2/unit -> equivalent square side = sqrt(0.55707 km^2)
  = 0.7464 km = 746.4 m. Rounded to a clean 750m x 750m grid (0.5625 km^2
  per cell, within 1% of Italy's true average unit area). This is a
  DELIBERATE areal match, not a coordinate-system artifact: grid cells are
  built directly in Indonesia's native projected CRS (EPSG:32749, UTM 49S),
  so 750m in the grid is 750m on the ground.

Aggregation rule:
  - Predictors (slope, curvature, northness, eastness): CELL MEAN of the
    raw (pre-standardization) point values -- the same statistic Italy's
    own slope units use ("aggregated (mean) across the polygon's footprint",
    main.tex line 92), so the two supports are matched on statistic as well
    as areal scale.
  - Label: ANY-POSITIVE rule (a cell is landslide-positive if it contains at
    least one target=1 point, else negative). Chosen over majority-vote
    because Indonesia's presence/absence points are an unbuffered design
    (pseudo-absence points can sit immediately adjacent to a mapped
    landslide -- Gate 3 heterogeneity note #3): a handful of cells will
    contain both classes, and majority-vote would silently erase the rarer,
    more consequential class (landslide presence) inside any mixed cell.
    Any-positive matches standard landslide-susceptibility mapping
    convention (a cell is "landslide" if a slide intersects it) and is the
    conservative choice for a hazard application. The number of mixed-label
    cells is reported explicitly below so this choice's impact is visible,
    not hidden.

No retraining, no recalibration: this reuses the persisted seed=42 trained
Random Forest, the persisted Indonesia scaler, the persisted pooled q_hat
(0.72 / 0.79), and the persisted low-slope Mondrian cutpoints/q_hat
(c1=7.079, c2=10.803) exactly as committed. This isolates the effect of
spatial support (point vs. cell-mean) alone, holding every other part of
the pipeline fixed.
"""

import sqlite3
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
CELL_SIZE_M = 750.0
LOW_N_FLAG_THRESHOLD = 30

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration set, pooled q_hat, and low-slope Mondrian
#    q_hat -- verbatim structure from pipeline_core.py / mondrian_slope_
#    stratified.py, gate-checked against already-committed values below
#    before anything new is trusted.
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
indonesia_scaler = joblib.load('results/scaler_indonesia.joblib')

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
assert list(model.classes_) == [0, 1]
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal
print(f'Reconstructed Italy calibration set: n={len(scores_cal_italy)} (expect 1104)')

q_hat_pooled = {0.90: conformal_qhat(scores_cal_italy, 0.10), 0.95: conformal_qhat(scores_cal_italy, 0.05)}
print(f'Pooled q_hat: 90%={q_hat_pooled[0.90]:.4f} (expect 0.72), 95%={q_hat_pooled[0.95]:.4f} (expect 0.79)')
assert abs(q_hat_pooled[0.90] - 0.72) < 1e-9, 'GATE CHECK FAILED -- pooled q_hat_90 mismatch.'
assert abs(q_hat_pooled[0.95] - 0.79) < 1e-9, 'GATE CHECK FAILED -- pooled q_hat_95 mismatch.'

ita_cal_slope = ita_cal['slope'].values
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Reconstructed cutpoints: c1={c1:.4f}, c2={c2:.4f} (expect ~7.0788, ~10.8029)')
assert abs(c1 - 7.0788) < 1e-3 and abs(c2 - 10.8029) < 1e-3, 'GATE CHECK FAILED -- cutpoint mismatch.'

low_cal_mask = ita_cal_slope <= c1
low_cal_scores = scores_cal_italy[low_cal_mask]
q_hat_low = {0.90: conformal_qhat(low_cal_scores, 0.10), 0.95: conformal_qhat(low_cal_scores, 0.05)}
print(f'Low-slope-bin q_hat: 90%={q_hat_low[0.90]:.4f}, 95%={q_hat_low[0.95]:.4f}')

# Sanity check: reproduce the committed point-level low-slope coverage
# (77.2%/78.4%) before touching the aggregated data at all.
indo_eval = pd.read_csv('results/indonesia_eval.csv')
indo_low_mask_pointlevel = indonesia['slope'].values <= c1
assert indo_low_mask_pointlevel.sum() == 167, 'GATE CHECK FAILED -- low-slope stratum size != 167.'
low_proba_true_check = np.where(
    indo_eval.loc[indo_low_mask_pointlevel, TARGET] == 1,
    indo_eval.loc[indo_low_mask_pointlevel, 'proba_class1'],
    1 - indo_eval.loc[indo_low_mask_pointlevel, 'proba_class1'],
)
check_90 = (low_proba_true_check >= (1 - q_hat_low[0.90])).mean()
check_95 = (low_proba_true_check >= (1 - q_hat_low[0.95])).mean()
print(f'Sanity check -- point-level low-slope coverage: 90%={check_90:.4f} (expect 0.7725), '
      f'95%={check_95:.4f} (expect 0.7844)')
assert abs(check_90 - 0.7724550898203593) < 1e-9, 'GATE CHECK FAILED -- 90% point-level coverage mismatch.'
assert abs(check_95 - 0.7844311377245509) < 1e-9, 'GATE CHECK FAILED -- 95% point-level coverage mismatch.'
print('GATE CHECK PASSED -- all reconstructed thresholds match committed results exactly.')
print()

# ---------------------------------------------------------------------------
# 2. Attach real point coordinates to Indonesia (EPSG:32749, UTM 49S) --
#    verbatim mapping from spatial_block_bootstrap.py, re-verified here.
# ---------------------------------------------------------------------------
con = sqlite3.connect('data/indonesia/vectors/ls_center.gpkg')
ls = pd.read_sql('SELECT fid, X, Y FROM ls_center', con)
con.close()
con = sqlite3.connect('data/indonesia/vectors/non_ls.gpkg')
non = pd.read_sql('SELECT fid, X, Y FROM non_ls', con)
con.close()

assert (indonesia.iloc[:743][TARGET] == 1).all() and (indonesia.iloc[743:][TARGET] == 0).all(), \
    'GATE CHECK FAILED -- Indonesia id-to-source-file mapping assumption does not hold.'
assert (indonesia.iloc[:743]['id'].values == np.arange(1, 744)).all()
assert (indonesia.iloc[743:]['id'].values == np.arange(744, 1487)).all()

ls_map = dict(zip(ls['fid'], zip(ls['X'], ls['Y'])))
non_map = dict(zip(non['fid'], zip(non['X'], non['Y'])))


def lookup_xy(row):
    if row['id'] <= 743:
        return ls_map[row['id']]
    return non_map[row['id'] - 743]


indo = indonesia.copy()
xy = indo.apply(lookup_xy, axis=1, result_type='expand')
indo['X'], indo['Y'] = xy[0], xy[1]
print(f'Attached real UTM coordinates to {len(indo)} Indonesia points.')
print()

# ---------------------------------------------------------------------------
# 3. Aggregate into 750m x 750m grid cells
# ---------------------------------------------------------------------------
indo['cx'] = np.floor(indo['X'] / CELL_SIZE_M).astype(int)
indo['cy'] = np.floor(indo['Y'] / CELL_SIZE_M).astype(int)

grouped = indo.groupby(['cx', 'cy'])
cell_sizes = grouped.size()
n_cells = len(cell_sizes)

label_sum = grouped[TARGET].sum()
label_count = grouped[TARGET].count()
n_mixed_cells = int(((label_sum > 0) & (label_sum < label_count)).sum())

cells = grouped.agg(
    slope=('slope', 'mean'),
    curvature=('curvature', 'mean'),
    northness=('northness', 'mean'),
    eastness=('eastness', 'mean'),
    n_points=('id', 'count'),
    n_positive_points=(TARGET, 'sum'),
).reset_index()
cells[TARGET] = (cells['n_positive_points'] > 0).astype(int)  # any-positive label rule

print('=== GRID AGGREGATION SUMMARY (750m x 750m cells, matching Italy avg. slope-unit area) ===')
print(f'Italy avg. slope-unit area: 4100/7360 = {4100/7360:.5f} km^2 '
      f'(equiv. square side {np.sqrt(4100/7360)*1000:.1f} m -> rounded to 750m)')
print(f'Total Indonesia points: {len(indo)} -> aggregated into {n_cells} cells')
print(f'Points per cell: min={cell_sizes.min()}, median={cell_sizes.median():.1f}, '
      f'mean={cell_sizes.mean():.2f}, max={cell_sizes.max()}')
print(f'Mixed-label cells (both classes present, any-positive rule applied): {n_mixed_cells} / {n_cells}')
print(f'Cell positive rate (any-positive label): {cells[TARGET].mean():.4f} '
      f'(original point-level positive rate: {indo[TARGET].mean():.4f})')
print()
print('NOTE ON AGGREGATION STRENGTH: Indonesia points are naturally sparse relative to a '
      '750m grid (median 1 point/cell) because point density here (1,486 points over a '
      '~55km x 39km extent) is much lower than a true areal-average product would assume. '
      'This means most cells reduce to a SINGLE point relabeled as a "cell" rather than a '
      'genuine multi-point spatial average -- a real limitation of this check, reported here '
      'plainly rather than glossed over. The minority of cells that DO combine multiple points '
      '(see points-per-cell distribution above) are where genuine areal-averaging effects on '
      'coverage, if any, would actually appear.')
print()

# ---------------------------------------------------------------------------
# 4. Standardize cell-mean features with the PERSISTED Indonesia scaler (no
#    refitting -- reusing the exact scaler the original pipeline computed).
#    CAVEAT flagged explicitly: this scaler's mean/std were fit on
#    point-level variance, which is higher than cell-mean variance by
#    construction (averaging reduces variance) -- so aggregated cells will
#    sit systematically closer to zero in standardized space than the
#    original points did. This is a real side effect of "no retraining,
#    no rescaling" and is not corrected for here, per the task's explicit
#    instruction to reuse the original calibration untouched.
# ---------------------------------------------------------------------------
X_cells = indonesia_scaler.transform(cells[FEATURES])
proba_cells = model.predict_proba(X_cells)
y_cells = cells[TARGET].values
cells_proba_true = np.where(y_cells == 1, proba_cells[:, 1], proba_cells[:, 0])

# ---------------------------------------------------------------------------
# 5. Assign FIXED (original, unchanged) slope-tercile bin per cell using
#    cell-mean slope, then evaluate pooled + low-slope-stratum coverage
#    using the FIXED, already-calibrated q_hat values (no recalibration).
# ---------------------------------------------------------------------------
cell_bin = np.where(cells['slope'].values <= c1, 'low', np.where(cells['slope'].values <= c2, 'mid', 'high'))
low_mask_cells = cell_bin == 'low'
mid_mask_cells = cell_bin == 'mid'
high_mask_cells = cell_bin == 'high'
n_low_cells = int(low_mask_cells.sum())

print(f'Low-slope cells (cell-mean slope <= {c1:.4f}): n={n_low_cells}')
if n_low_cells < LOW_N_FLAG_THRESHOLD:
    print(f'*** FLAG: low-slope aggregated stratum (n={n_low_cells}) is below the {LOW_N_FLAG_THRESHOLD}-point '
          f'meaningfulness threshold -- this check would not be reliable for the low-slope stratum. ***')
else:
    print(f'Low-slope aggregated stratum (n={n_low_cells}) clears the {LOW_N_FLAG_THRESHOLD}-point '
          f'threshold -- check is meaningful for this stratum.')
print()

rows = []
for nominal in [0.90, 0.95]:
    # Pooled, across all cells
    covered_pooled = cells_proba_true >= (1 - q_hat_pooled[nominal])
    rows.append({
        'stratum': 'pooled (all cells)',
        'nominal_coverage': nominal,
        'q_hat_used': q_hat_pooled[nominal],
        'n_cells': int(len(cells)),
        'n_covered': int(covered_pooled.sum()),
        'empirical_coverage': covered_pooled.mean(),
        'coverage_gap': covered_pooled.mean() - nominal,
        'flag_small_n': len(cells) < LOW_N_FLAG_THRESHOLD,
        'orig_pointlevel_coverage': {0.90: 0.8869448183041723, 0.95: 0.9353970390309556}[nominal],
    })
    # Low-slope stratum
    covered_low = cells_proba_true[low_mask_cells] >= (1 - q_hat_low[nominal])
    rows.append({
        'stratum': 'low-slope cells',
        'nominal_coverage': nominal,
        'q_hat_used': q_hat_low[nominal],
        'n_cells': n_low_cells,
        'n_covered': int(covered_low.sum()),
        'empirical_coverage': covered_low.mean() if n_low_cells > 0 else np.nan,
        'coverage_gap': (covered_low.mean() - nominal) if n_low_cells > 0 else np.nan,
        'flag_small_n': n_low_cells < LOW_N_FLAG_THRESHOLD,
        'orig_pointlevel_coverage': {0.90: 0.7724550898203593, 0.95: 0.7844311377245509}[nominal],
    })

# Mid/high strata included for a fuller picture (bonus, not required by the
# task, which only asks for pooled + low-slope). Each needs its own
# bin-specific q_hat, computed the same way as mondrian_slope_stratified.py.
for b, mask_cal, mask_cells in [
    ('mid', (ita_cal_slope > c1) & (ita_cal_slope <= c2), mid_mask_cells),
    ('high', ita_cal_slope > c2, high_mask_cells),
]:
    bin_scores_cal = scores_cal_italy[mask_cal]
    n_bin_cells = int(mask_cells.sum())
    for nominal, alpha in [(0.90, 0.10), (0.95, 0.05)]:
        q_hat_bin = conformal_qhat(bin_scores_cal, alpha)
        if n_bin_cells > 0:
            covered_bin = cells_proba_true[mask_cells] >= (1 - q_hat_bin)
            emp = covered_bin.mean()
        else:
            emp = np.nan
        rows.append({
            'stratum': f'{b}-slope cells',
            'nominal_coverage': nominal,
            'q_hat_used': q_hat_bin,
            'n_cells': n_bin_cells,
            'n_covered': int(covered_bin.sum()) if n_bin_cells > 0 else 0,
            'empirical_coverage': emp,
            'coverage_gap': (emp - nominal) if n_bin_cells > 0 else np.nan,
            'flag_small_n': n_bin_cells < LOW_N_FLAG_THRESHOLD,
            'orig_pointlevel_coverage': np.nan,
        })

results_df = pd.DataFrame(rows)
results_df.insert(0, 'cell_size_m', CELL_SIZE_M)
results_df.insert(1, 'aggregation_rule', 'cell-mean predictors, any-positive label')
results_df['n_total_cells_all_strata'] = n_cells
results_df['n_mixed_label_cells'] = n_mixed_cells

print('=== AGGREGATED-SUPPORT COVERAGE RESULTS ===')
print(results_df[['stratum', 'nominal_coverage', 'q_hat_used', 'n_cells', 'n_covered',
                   'empirical_coverage', 'coverage_gap', 'orig_pointlevel_coverage',
                   'flag_small_n']].to_string(index=False))
print()

results_df.to_csv('results/spatial_aggregation_sensitivity.csv', index=False)
print('Saved -> results/spatial_aggregation_sensitivity.csv')
