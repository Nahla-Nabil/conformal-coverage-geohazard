"""
Development-plan item D: Washington counterpart to false_negative_deepdive.py
-- same two-part structure (descriptive stats across reference groups,
spatial clustering test), own output files, does not touch any Indonesia
input or output.

Coordinate recovery, mirrored from build_thirdregion_dataset.py verbatim
(copied, not retyped from memory, per project convention): Washington's
presence points get id=0..n_presence-1 in thirdregion_eval.csv, assigned
AFTER the exact same nodata-filtering mask used when the dataset was built
(pres_valid = np.isfinite(pres_vals).all(axis=1) applied to raster-sampled
values from wa_region3_derivatives.tif). Re-running that same sampling here
recovers, in the same row order, which of the 12,200 raw presence points
survived the filter -- their Lat_N/Lon_W give the coordinates id 0..12189
need. Verified below by checking the re-sampled slope/curvature/northness/
eastness values match thirdregion_eval.csv's own columns exactly for every
id (the equivalent of false_negative_deepdive.py's own "0 target mismatches"
check for Indonesia) before trusting the coordinate merge.

Reference groups, Washington analogue of Indonesia's 4:
    FN     - Washington coverage-failure points (95% nominal, pooled
             threshold -- same covered_95 definition Table tab:coverage
             uses, not a Mondrian per-bin threshold) with true label=1
    WA_1c  - Washington true label=1 points correctly covered (95%)
    WA_0   - all Washington true label=0 points (regardless of coverage)
    ITA_1  - Italy TRAIN set true label=1 points (same group Indonesia's
             version uses, reconstructed via the identical split block)
"""

import numpy as np
import pandas as pd
import rasterio
from rasterio.sample import sample_gen
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
N_SPATIAL_REPEATS = 100

PRESENCE_CSV = 'data/washington/vectors/wa_region3_presence_raw.csv'
DERIV_RASTER = 'data/washington/rasters/wa_region3_derivatives.tif'

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Load Washington eval table
# ---------------------------------------------------------------------------
wa = pd.read_csv('results/thirdregion_eval.csv')
n_presence_total = (wa['target'] == 1).sum()
print(f'Washington eval table: n={len(wa)}, presence (target=1)={n_presence_total}')

# ---------------------------------------------------------------------------
# Recover Lat_N/Lon_W for presence rows -- verbatim replication of
# build_thirdregion_dataset.py's Step 1 nodata-filter, not retyped logic
# ---------------------------------------------------------------------------
presence_raw = pd.read_csv(PRESENCE_CSV)
with rasterio.open(DERIV_RASTER) as src:
    band_names = [src.descriptions[b] for b in range(4)]
    assert band_names == ['slope_deg', 'profile_curvature', 'northness', 'eastness']
    pres_coords = list(zip(presence_raw['Lon_W'], presence_raw['Lat_N']))
    # NOTE: build_thirdregion_dataset.py samples in EPSG:32610 (reprojected)
    # coordinates -- but raster VALUES at a given point are CRS-independent
    # of which coordinate system we hand in, as long as we transform
    # correctly. Sampling directly in the raster's own CRS here instead
    # requires reprojecting these lon/lat points first.
    import geopandas as gpd
    from shapely.geometry import Point
    presence_gdf = gpd.GeoDataFrame(
        presence_raw, geometry=[Point(lon, lat) for lon, lat in pres_coords], crs='EPSG:4326',
    ).to_crs(src.crs)
    pres_coords_proj = [(geom.x, geom.y) for geom in presence_gdf.geometry]
    pres_vals = np.array(list(sample_gen(src, pres_coords_proj)), dtype=np.float64)

pres_valid = np.isfinite(pres_vals).all(axis=1)
n_dropped = (~pres_valid).sum()
print(f'Presence points landing on nodata (dropped): {n_dropped} / {len(presence_raw)} '
      f'(expect 10, per the documented 12,200 -> 12,190 drop)')

presence_filtered = presence_raw[pres_valid].reset_index(drop=True)
presence_filtered['id'] = range(len(presence_filtered))

# --- Verification before trusting the merge: re-sampled feature values must
#     exactly match thirdregion_eval.csv's own columns for every id ---
recheck = presence_filtered.copy()
recheck['slope'] = pres_vals[pres_valid, 0]
recheck['curvature'] = pres_vals[pres_valid, 1]
recheck['northness'] = pres_vals[pres_valid, 2]
recheck['eastness'] = pres_vals[pres_valid, 3]
wa_presence = wa[wa['target'] == 1].sort_values('id').reset_index(drop=True)
assert len(recheck) == len(wa_presence), (
    f'GATE CHECK FAILED -- recovered presence count ({len(recheck)}) != '
    f'thirdregion_eval.csv presence count ({len(wa_presence)}). STOPPING.'
)
for feat in FEATURES:
    max_diff = (recheck[feat].values - wa_presence[feat].values[:len(recheck)]).__abs__().max()
    assert max_diff < 1e-6, f'GATE CHECK FAILED -- {feat} mismatch (max diff {max_diff}) between recovered coordinates and thirdregion_eval.csv. STOPPING.'
print('GATE CHECK PASSED -- recovered coordinate order matches thirdregion_eval.csv id 0..n exactly '
      '(slope/curvature/northness/eastness verified identical for every presence id).')

wa = wa.merge(presence_filtered[['id', 'Lat_N', 'Lon_W']], on='id', how='left')
# Only presence rows (id < n_presence_filtered) get coordinates; pseudo-absence
# rows (which were never assigned coordinates of their own -- see
# render_study_area_map.py's docstring) keep NaN X/Y, same as intended.

# ---------------------------------------------------------------------------
# Reconstruct Italy TRAIN set (identical split block, copied verbatim)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)

# ---------------------------------------------------------------------------
# Define the 4 groups
# ---------------------------------------------------------------------------
fn = wa[(wa['covered_95'] == False) & (wa[TARGET] == 1)]
wa_1_covered = wa[(wa['covered_95'] == True) & (wa[TARGET] == 1)]
wa_0 = wa[wa[TARGET] == 0]
ita_1 = ita_train[ita_train[TARGET] == 1]

print(f'\nGroup sizes: FN={len(fn)}, WA_1_covered={len(wa_1_covered)}, '
      f'WA_0={len(wa_0)}, ITA_1_train={len(ita_1)}')
print()

groups = {
    'FN_washington_landslide1_failure': fn,
    'WA_landslide1_covered': wa_1_covered,
    'WA_landslide0_all': wa_0,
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
            'group': gname, 'n': len(gdf), 'feature': feat,
            'mean': vals.mean(), 'std': vals.std(), 'min': vals.min(), 'max': vals.max(),
        })
desc = pd.DataFrame(rows)

print('=== DESCRIPTIVE STATS: 4 groups x 4 features (Washington) ===')
for feat in FEATURES:
    print(f'--- {feat} ---')
    print(desc[desc['feature'] == feat][['group', 'n', 'mean', 'std', 'min', 'max']].to_string(index=False))
    print()

# ---------------------------------------------------------------------------
# 2.2 Spatial clustering: mean nearest-neighbor distance
#     (only meaningful for presence-derived groups, which have coordinates)
# ---------------------------------------------------------------------------
def mean_nn_distance(coords):
    d = cdist(coords, coords)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1).mean()


fn_has_coords = fn.dropna(subset=['Lat_N', 'Lon_W'])
print(f'FN points with recovered coordinates: {len(fn_has_coords)} / {len(fn)}')
fn_coords = fn_has_coords[['Lon_W', 'Lat_N']].values  # degrees -- see note below

wa1_all = wa[wa[TARGET] == 1].dropna(subset=['Lat_N', 'Lon_W'])
pool_coords = wa1_all[['Lon_W', 'Lat_N']].values
pool_n = len(wa1_all)

# Distances computed in degrees would be wrong (unequal lat/lon scale) --
# reproject presence coordinates to the region's own UTM zone (EPSG:32610,
# same CRS used throughout this project's Washington work) for a metric
# nearest-neighbor distance, matching false_negative_deepdive.py's use of
# projected (UTM-derived) X/Y for Indonesia.
import geopandas as gpd
from shapely.geometry import Point as ShpPoint
fn_gdf = gpd.GeoDataFrame(geometry=[ShpPoint(lon, lat) for lon, lat in fn_coords], crs='EPSG:4326').to_crs('EPSG:32610')
fn_coords_m = np.array([[g.x, g.y] for g in fn_gdf.geometry])
pool_gdf = gpd.GeoDataFrame(geometry=[ShpPoint(lon, lat) for lon, lat in pool_coords], crs='EPSG:4326').to_crs('EPSG:32610')
pool_coords_m = np.array([[g.x, g.y] for g in pool_gdf.geometry])

observed_nn = mean_nn_distance(fn_coords_m)

rng = np.random.default_rng(RANDOM_STATE)
baseline = []
for _ in range(N_SPATIAL_REPEATS):
    idx = rng.choice(pool_n, size=len(fn_coords_m), replace=False)
    baseline.append(mean_nn_distance(pool_coords_m[idx]))
baseline = np.array(baseline)

baseline_mean = baseline.mean()
baseline_std = baseline.std()
z_score = (observed_nn - baseline_mean) / baseline_std
p_value = (np.sum(baseline <= observed_nn) + 1) / (N_SPATIAL_REPEATS + 1)

print('\n=== SPATIAL CLUSTERING TEST (mean nearest-neighbor distance, meters, Washington) ===')
print(f'Observed ({len(fn_coords_m)} FN points)              : {observed_nn:.2f} m')
print(f'Null baseline ({N_SPATIAL_REPEATS}x random {len(fn_coords_m)} from {pool_n} landslide=1 points):')
print(f'  mean = {baseline_mean:.2f} m, std = {baseline_std:.2f} m, '
      f'range [{baseline.min():.2f}, {baseline.max():.2f}] m')
print(f'z-score  : {z_score:+.3f}')
print(f'p-value (one-sided, smaller-than-random = more clustered): {p_value:.4f}')
verdict = ('SIGNIFICANTLY MORE CLUSTERED than random' if p_value < 0.05
           else 'NOT significantly different from a random spatial subset')
print(f'Verdict  : {verdict}')

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
desc.to_csv('results/false_negative_deepdive_washington.csv', index=False)
spatial_summary = pd.DataFrame([{
    'n_failure_points': len(fn), 'n_failure_points_with_coords': len(fn_coords_m),
    'observed_mean_nn_distance_m': observed_nn,
    'baseline_n_repeats': N_SPATIAL_REPEATS, 'baseline_pool_n': pool_n,
    'baseline_mean_nn_distance_m': baseline_mean, 'baseline_std_nn_distance_m': baseline_std,
    'baseline_min_nn_distance_m': baseline.min(), 'baseline_max_nn_distance_m': baseline.max(),
    'z_score': z_score, 'p_value_one_sided': p_value, 'verdict': verdict,
}])
spatial_summary.to_csv('results/false_negative_spatial_clustering_washington.csv', index=False)

print('\nSaved -> results/false_negative_deepdive_washington.csv (descriptive stats)')
print('Saved -> results/false_negative_spatial_clustering_washington.csv (clustering test summary)')
