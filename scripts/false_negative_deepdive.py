"""
PART 2: False negative deep-dive.

2.1 Descriptive stats for slope/curvature/northness/eastness across 4 groups:
    FN     - the 66 Indonesia coverage-failure points with true label=1
    IDN_1c - Indonesia true label=1 points correctly covered (95%)
    IDN_0  - all Indonesia true label=0 points (regardless of coverage)
    ITA_1  - Italy TRAIN set true label=1 points

2.2 Spatial clustering check: mean nearest-neighbor distance among the 66 FN
    points vs. a null distribution built from 100 random 66-point samples
    drawn from all Indonesia true label=1 points (743 points).

X/Y coordinates are not in results/indonesia_eval.csv (never carried into
the combined CSV); they're recovered from the original point files
(data/indonesia/vectors/{ls_center,non_ls}.gpkg) via the `id` column, whose
1..1486 ordering exactly matches the ls_center-then-non_ls concatenation
used when the combined dataset was built (verified: 0 target mismatches).
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
N_SPATIAL_REPEATS = 100

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Load Indonesia eval table + recover X/Y coordinates
# ---------------------------------------------------------------------------
indo = pd.read_csv('results/indonesia_eval.csv')

ls = gpd.read_file('data/indonesia/vectors/ls_center.gpkg')
non = gpd.read_file('data/indonesia/vectors/non_ls.gpkg')
pts = pd.concat([ls, non], ignore_index=True)
pts['id'] = range(1, len(pts) + 1)

indo = indo.merge(pts[['id', 'X', 'Y']], on='id', validate='one_to_one')
assert indo['X'].notna().all() and indo['Y'].notna().all()

# ---------------------------------------------------------------------------
# Reconstruct Italy TRAIN set (same deterministic split as pipeline_core.py)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)

# ---------------------------------------------------------------------------
# Define the 4 groups
# ---------------------------------------------------------------------------
fn = indo[(indo['covered_95'] == False) & (indo[TARGET] == 1)]
idn_1_covered = indo[(indo['covered_95'] == True) & (indo[TARGET] == 1)]
idn_0 = indo[indo[TARGET] == 0]
ita_1 = ita_train[ita_train[TARGET] == 1]

print(f'Group sizes: FN={len(fn)}, IDN_1_covered={len(idn_1_covered)}, '
      f'IDN_0={len(idn_0)}, ITA_1_train={len(ita_1)}')
print()

groups = {
    'FN_indonesia_landslide1_failure': fn,
    'IDN_landslide1_covered': idn_1_covered,
    'IDN_landslide0_all': idn_0,
    'ITA_train_landslide1': ita_1,
}

# ---------------------------------------------------------------------------
# 2.1 Descriptive stats per feature per group
# ---------------------------------------------------------------------------
rows = []
for gname, gdf in groups.items():
    for feat in FEATURES:
        vals = gdf[feat]
        rows.append({
            'group': gname,
            'n': len(gdf),
            'feature': feat,
            'mean': vals.mean(),
            'std': vals.std(),
            'min': vals.min(),
            'max': vals.max(),
        })
desc = pd.DataFrame(rows)

print('=== DESCRIPTIVE STATS: 4 groups x 4 features ===')
for feat in FEATURES:
    print(f'--- {feat} ---')
    print(desc[desc['feature'] == feat][['group', 'n', 'mean', 'std', 'min', 'max']].to_string(index=False))
    print()

# ---------------------------------------------------------------------------
# 2.2 Spatial clustering: mean nearest-neighbor distance
# ---------------------------------------------------------------------------
def mean_nn_distance(coords):
    d = cdist(coords, coords)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1).mean()

fn_coords = fn[['X', 'Y']].values
observed_nn = mean_nn_distance(fn_coords)

idn1_all = indo[indo[TARGET] == 1]  # all 743 Indonesia landslide=1 points (the sampling pool)
pool_coords = idn1_all[['X', 'Y']].values
pool_n = len(idn1_all)

rng = np.random.default_rng(RANDOM_STATE)
baseline = []
for _ in range(N_SPATIAL_REPEATS):
    idx = rng.choice(pool_n, size=len(fn), replace=False)
    baseline.append(mean_nn_distance(pool_coords[idx]))
baseline = np.array(baseline)

baseline_mean = baseline.mean()
baseline_std = baseline.std()
z_score = (observed_nn - baseline_mean) / baseline_std
# one-sided: is observed smaller (more clustered) than expected by chance?
p_value = (np.sum(baseline <= observed_nn) + 1) / (N_SPATIAL_REPEATS + 1)

print('=== SPATIAL CLUSTERING TEST (mean nearest-neighbor distance, meters) ===')
print(f'Observed (66 FN points)              : {observed_nn:.2f} m')
print(f'Null baseline (100x random 66 from 743 landslide=1 points):')
print(f'  mean = {baseline_mean:.2f} m, std = {baseline_std:.2f} m, '
      f'range [{baseline.min():.2f}, {baseline.max():.2f}] m')
print(f'z-score  : {z_score:+.3f}')
print(f'p-value (one-sided, smaller-than-random = more clustered): {p_value:.4f}')
verdict = ('SIGNIFICANTLY MORE CLUSTERED than random' if p_value < 0.05
           else 'NOT significantly different from a random spatial subset')
print(f'Verdict  : {verdict}')
print()

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
desc.to_csv('results/false_negative_deepdive.csv', index=False)

spatial_summary = pd.DataFrame([{
    'n_failure_points': len(fn),
    'observed_mean_nn_distance_m': observed_nn,
    'baseline_n_repeats': N_SPATIAL_REPEATS,
    'baseline_pool_n': pool_n,
    'baseline_mean_nn_distance_m': baseline_mean,
    'baseline_std_nn_distance_m': baseline_std,
    'baseline_min_nn_distance_m': baseline.min(),
    'baseline_max_nn_distance_m': baseline.max(),
    'z_score': z_score,
    'p_value_one_sided': p_value,
    'verdict': verdict,
}])
spatial_summary.to_csv('results/false_negative_spatial_clustering.csv', index=False)

print('Saved -> results/false_negative_deepdive.csv (descriptive stats)')
print('Saved -> results/false_negative_spatial_clustering.csv (clustering test summary)')
