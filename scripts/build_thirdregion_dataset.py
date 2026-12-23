"""
Third-region (Washington) presence/absence dataset construction.

Pseudo-absence methodology note (checked against the primary source before
writing any of this, per the approved plan's pre-step): Samodra et al. 2024
(Data in Brief, DOI 10.1016/j.dib.2024.111155; full text verified via PMC
PMC11648094) does NOT document a buffer distance or exclusion-zone procedure
for non-landslide point placement. Its entire relevant methods text is:
"The centroid point of landslides and random point of landslides [i.e.
non-landslides] were generated using the centroid tool and random points in
QGIS." No minimum distance from landslide polygons is stated anywhere in the
paper (checked the full "Experimental Design, Materials and Methods" section
plus keyword search for "buffer"/"distance"/"exclud"/"sampl" across the
entire text -- the only "buffer" hit is an unrelated proximity-buffer step
used for the distance-to-river/distance-to-road RASTER features, not point
sampling). Decision (confirmed with the user after this finding): use NO
buffer for Washington either, matching what Indonesia's own paper actually
does rather than inventing an undocumented number and attributing it to
Samodra -- see Gate 3 note below.

Presence-point provenance note: real landslide polygon geometries for this
USGS compilation are only distributed as whole-US files (1.39 GB GeoPackage
/ 639 MB Shapefile, no per-state subset). The already Gate-6-verified CSV
subset (n=12,200: WA WGS, Confidence==8, lat 47.75-48.25N, lon
121.50-122.25W) contains USGS's own PRE-COMPUTED centroid coordinates for
these polygon records (the "poly" table name refers to polygon-derived
centroids, already flattened to points upstream by USGS) -- confirmed with
the user to use these directly rather than downloading the national file to
recompute centroids/representative points ourselves. Consequence: the
plan's original "representative_point() fallback for concave polygons" step
does not apply here, since no raw polygon boundary was ever fetched.

Consequence for pseudo-absence sampling: because Washington's presence data
is centroid POINTS (not polygon boundaries, unlike what a literal
point-in-polygon exclusion would need), "no buffer, exclude only the
landslide footprint" is implemented here as: exclude only the exact raster
cell each presence point falls in (avoids a literal duplicate-pixel
collision between the two classes), with no additional distance buffer
around it. This is the natural equivalent of "no buffer" when the only
available landslide geometry is a point, not an area -- flagged explicitly
here rather than silently reinterpreted.

GATE 3 addition (third point, on top of the two already logged): Indonesia's
and Washington's pseudo-absence points are both generated via the same
unbuffered random-point approach (matching Samodra 2024 as actually
documented, not as assumed) -- both OOD regions carry the same known risk of
a pseudo-absence point landing immediately adjacent to a mapped landslide.
This is a shared design property of the two OOD regions, not a
Washington-specific caveat, and belongs in the eventual Gate 3 manuscript
sentence alongside the polygon-vs-point and dating-heterogeneity points.

GATE 3 addition (fourth point, distinct from the third -- not a restatement):
Indonesia's presence centroids were derived from actual digitized landslide
POLYGONS (Samodra et al. 2024's own workflow), so "exclude the landslide"
there is a true polygon-footprint exclusion. Washington's presence points are
USGS's own PRE-COMPUTED centroids with no polygon footprint available to this
project (the national GeoPackage/Shapefile with real boundaries is a 1.39 GB
/ 639 MB whole-US download with no per-state subset, not pursued here -- see
the geometry-provenance note above). So "exclude the landslide" for
Washington reduces to "exclude the single raster cell a presence point
occupies" -- a strictly weaker exclusion than Indonesia's actual
polygon-based derivation. This is an additional, independent axis of
methodological heterogeneity between the two OOD regions and needs its own
sentence in Gate 3's eventual manuscript treatment.

Schema emitted matches the existing combined file exactly:
    id,slope,curvature,northness,eastness,target,region
region = 'USA-WA'. Simple per-region integer IDs are used (confirmed safe:
the existing combined file already treats (region, id) as the composite
key, not a globally-unique id alone). Written to a NEW file,
data/combined_common4_predictors_3region.csv -- the existing 2-region file
is never touched.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from shapely.geometry import Point
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'

PRESENCE_CSV = 'data/washington/vectors/wa_region3_presence_raw.csv'
DERIV_RASTER = 'data/washington/rasters/wa_region3_derivatives.tif'
OUT_CSV = 'data/combined_common4_predictors_3region.csv'

# Washington third-region bounding box (WGS84) -- used for the lightweight
# Gate 6 vector centroid/bbox check below (audit-flagged gap: presence points
# never had their own centroid check, only the DEM did).
WA_LAT_RANGE = (47.75, 48.25)
WA_LON_RANGE = (-122.25, -121.50)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# =============================================================================
# 1. Load presence points (USGS's own pre-computed centroids), reproject
# =============================================================================
presence_raw = pd.read_csv(PRESENCE_CSV)
print(f'Loaded presence CSV: n={len(presence_raw)}')
assert presence_raw['Confidence'].eq(8).all(), 'expected all rows pre-filtered to Confidence==8'

# GATE 6, lightweight vector checkpoint (audit-flagged gap, added for
# consistency even though the risk here is lower than the DEM case: these
# are known Lat_N/Lon_W columns assigned directly to EPSG:4326, not an
# ambiguous file-level CRS tag being trusted -- cheap insurance nonetheless,
# same principle applied everywhere else in this project).
centroid_lat = presence_raw['Lat_N'].mean()
centroid_lon = presence_raw['Lon_W'].mean()
in_bbox = (WA_LAT_RANGE[0] <= centroid_lat <= WA_LAT_RANGE[1]) and (WA_LON_RANGE[0] <= centroid_lon <= WA_LON_RANGE[1])
print(f'GATE 6 (vector checkpoint): presence-point centroid lat={centroid_lat:.4f}, lon={centroid_lon:.4f} '
      f'(within WA bbox: {in_bbox})')
assert in_bbox, (
    'GATE 6 CHECK FAILED -- presence-point centroid outside expected Washington bounding box. '
    'STOPPING -- do not proceed with an unverified vector dataset.'
)

presence_gdf = gpd.GeoDataFrame(
    presence_raw,
    geometry=[Point(lon, lat) for lon, lat in zip(presence_raw['Lon_W'], presence_raw['Lat_N'])],
    crs='EPSG:4326',
).to_crs('EPSG:32610')

with rasterio.open(DERIV_RASTER) as src:
    transform = src.transform
    shape = src.shape
    bounds = src.bounds
    band_names = [src.descriptions[b] for b in range(4)]
    print(f'Derivative raster bands (order): {band_names}')
    assert band_names == ['slope_deg', 'profile_curvature', 'northness', 'eastness']

    # --- sample presence points ---
    pres_coords = [(geom.x, geom.y) for geom in presence_gdf.geometry]
    pres_vals = np.array(list(sample_gen(src, pres_coords)), dtype=np.float64)

pres_valid = np.isfinite(pres_vals).all(axis=1)
n_dropped = (~pres_valid).sum()
print(f'Presence points landing on nodata (dropped): {n_dropped} / {len(presence_gdf)}')
pres_vals = pres_vals[pres_valid]
pres_coords_valid = [c for c, keep in zip(pres_coords, pres_valid) if keep]
n_presence = len(pres_vals)
print(f'Final presence count after nodata check: n={n_presence}')

# Pixel indices occupied by presence points -- used both to reject exact
# duplicate-cell pseudo-absences below and to report as a sanity count.
pres_rows, pres_cols = rowcol(transform, [c[0] for c in pres_coords_valid], [c[1] for c in pres_coords_valid])
used_pixels = set(zip(pres_rows, pres_cols))
print(f'Presence points occupy {len(used_pixels)} distinct raster cells '
      f'({n_presence - len(used_pixels)} presence points share a cell with another presence point)')

# =============================================================================
# 2. Pseudo-absence points -- unbuffered random sampling (see module docstring)
# =============================================================================
rng = np.random.default_rng(RANDOM_STATE)
target_n_absence = n_presence  # 1:1 balance, matching Indonesia's own 743:743 design
accepted_coords = []

with rasterio.open(DERIV_RASTER) as src:
    batch_size = max(2000, target_n_absence // 2)
    n_batches = 0
    while len(accepted_coords) < target_n_absence:
        n_batches += 1
        xs = rng.uniform(bounds.left, bounds.right, size=batch_size)
        ys = rng.uniform(bounds.bottom, bounds.top, size=batch_size)
        rows, cols = rowcol(transform, xs, ys)
        rows = np.clip(rows, 0, shape[0] - 1)
        cols = np.clip(cols, 0, shape[1] - 1)
        vals = np.array(list(sample_gen(src, zip(xs, ys))), dtype=np.float64)
        valid = np.isfinite(vals).all(axis=1)
        for x, y, r, c, ok in zip(xs, ys, rows, cols, valid):
            if len(accepted_coords) >= target_n_absence:
                break
            if not ok:
                continue
            if (r, c) in used_pixels:
                continue
            used_pixels.add((r, c))
            accepted_coords.append((x, y))

    abs_vals = np.array(list(sample_gen(src, accepted_coords)), dtype=np.float64)

print(f'Pseudo-absence sampling: target={target_n_absence}, accepted={len(accepted_coords)}, '
      f'batches of {batch_size} needed={n_batches}')
assert np.isfinite(abs_vals).all(), 'unexpected NaN in accepted pseudo-absence values'
assert len(accepted_coords) == target_n_absence

# =============================================================================
# 2b. Permanent sanity check: pseudo-absence spatial distribution. Printed and
#     asserted every run (not a one-off manual check) -- confirms the two
#     properties verified manually after the first run of this script:
#     (a) pseudo-absence points are not landing implausibly close to mapped
#         presence points (the known risk of the unbuffered design -- Gate 3,
#         point 3), and (b) pseudo-absence points cover the same geographic
#         extent as presence points rather than a biased sub-region.
# =============================================================================
pres_xy = np.array(pres_coords_valid)
abs_xy = np.array(accepted_coords)

tree = cKDTree(pres_xy)
dist_to_nearest_presence, _ = tree.query(abs_xy, k=1)
pct_10m = (dist_to_nearest_presence <= 14.2).mean() * 100  # ~1 diagonal pixel at 10m resolution
pct_50m = (dist_to_nearest_presence <= 50).mean() * 100
pct_100m = (dist_to_nearest_presence <= 100).mean() * 100

print()
print('=== SANITY CHECK: pseudo-absence -> nearest-presence distance distribution ===')
print(f'  min={dist_to_nearest_presence.min():.1f} m  p5={np.percentile(dist_to_nearest_presence, 5):.1f} m  '
      f'median={np.median(dist_to_nearest_presence):.1f} m  p95={np.percentile(dist_to_nearest_presence, 95):.1f} m  '
      f'max={dist_to_nearest_presence.max():.1f} m')
print(f'  within 10m (adjacent pixel): {pct_10m:.2f}%   within 50m: {pct_50m:.2f}%   within 100m: {pct_100m:.2f}%')

ADJACENT_PIXEL_THRESHOLD_PCT = 1.0  # observed 0.20% at RANDOM_STATE=42; generous headroom before flagging a re-run
assert pct_10m < ADJACENT_PIXEL_THRESHOLD_PCT, (
    f'SANITY CHECK FAILED -- {pct_10m:.2f}% of pseudo-absence points fall within one pixel of a presence point '
    f'(threshold {ADJACENT_PIXEL_THRESHOLD_PCT}%). This would indicate the unbuffered design is producing far '
    f'more near-duplicate label noise than the originally observed run -- STOPPING, do not trust this dataset.'
)
print(f'  PASSED (< {ADJACENT_PIXEL_THRESHOLD_PCT}% within one pixel of a presence point).')

# Coordinate-range overlap check: pseudo-absence points must span (not
# collapse into a sub-region of) the same extent as presence points -- guards
# against a silently spatially biased sample under a future reseed/data update.
RANGE_TOLERANCE_M = 2000.0  # ~3.5% of the ~57 km extent; generous vs. the ~150 m actually observed
for axis, pv, av in [('x', pres_xy[:, 0], abs_xy[:, 0]), ('y', pres_xy[:, 1], abs_xy[:, 1])]:
    pres_min, pres_max = pv.min(), pv.max()
    abs_min, abs_max = av.min(), av.max()
    print(f'  {axis}-range: presence=[{pres_min:.0f}, {pres_max:.0f}]  pseudo-absence=[{abs_min:.0f}, {abs_max:.0f}]')
    assert abs(abs_min - pres_min) < RANGE_TOLERANCE_M, (
        f'SANITY CHECK FAILED -- pseudo-absence {axis}-min ({abs_min:.0f}) diverges from presence {axis}-min '
        f'({pres_min:.0f}) by more than {RANGE_TOLERANCE_M:.0f} m -- possible spatially biased sample. STOPPING.'
    )
    assert abs(abs_max - pres_max) < RANGE_TOLERANCE_M, (
        f'SANITY CHECK FAILED -- pseudo-absence {axis}-max ({abs_max:.0f}) diverges from presence {axis}-max '
        f'({pres_max:.0f}) by more than {RANGE_TOLERANCE_M:.0f} m -- possible spatially biased sample. STOPPING.'
    )
print('  PASSED (pseudo-absence spatial extent matches presence extent within tolerance).')

# =============================================================================
# 3. Assemble harmonized dataframe (exact existing schema)
# =============================================================================
pres_df = pd.DataFrame(pres_vals, columns=['slope', 'curvature', 'northness', 'eastness'])
pres_df[TARGET] = 1
abs_df = pd.DataFrame(abs_vals, columns=['slope', 'curvature', 'northness', 'eastness'])
abs_df[TARGET] = 0

wa_df = pd.concat([pres_df, abs_df], ignore_index=True)
wa_df['region'] = 'USA-WA'
wa_df.insert(0, 'id', range(len(wa_df)))
wa_df = wa_df[['id', 'slope', 'curvature', 'northness', 'eastness', 'target', 'region']]

print()
print('=== Washington dataset summary ===')
print(f'n_presence={n_presence}, n_absence={len(accepted_coords)}, n_total={len(wa_df)}')
print(wa_df.groupby('target').size())
print()
print(wa_df[FEATURES].describe())

# =============================================================================
# 4. GATE 2 CHECK -- must clear n>=300 per Mondrian slope-tercile bin, using
#    the SAME Italy-calibration-derived cutpoints as mondrian_slope_stratified.py
#    (never re-derived from the evaluation region's own distribution -- that
#    would defeat the point of a fixed a priori Mondrian partition).
# =============================================================================
print()
print('=== GATE 2 CHECK: slope-tercile bin sizes (Italy-calibration cutpoints) ===')
df_2region = pd.read_csv('data/combined_common4_predictors.csv')
italy = df_2region[df_2region['region'] == 'Italy'].reset_index(drop=True)

# Verbatim two-stage split (copied exactly from pipeline_core.py / mondrian_slope_stratified.py)
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)
ita_cal_slope = ita_cal['slope'].values
c1, c2 = np.quantile(ita_cal_slope, [1 / 3, 2 / 3])
print(f'Reconstructed Italy calibration cutpoints: c1={c1:.3f}, c2={c2:.3f} '
      f'(expect c1=7.079, c2=10.803, matching mondrian_slope_stratified.py)')
assert abs(c1 - 7.079) < 0.01 and abs(c2 - 10.803) < 0.01, \
    'GATE 4 REGRESSION FAILED: reconstructed cutpoints do not match the committed Mondrian result -- STOP.'

def assign_bin(slope_vals, c1, c2):
    return np.where(slope_vals <= c1, 'low', np.where(slope_vals <= c2, 'mid', 'high'))

wa_df['slope_bin'] = assign_bin(wa_df['slope'].values, c1, c2)
bin_counts = wa_df['slope_bin'].value_counts().reindex(['low', 'mid', 'high'])
print()
print('Washington combined (presence+absence) slope-tercile bin counts:')
print(bin_counts)
gate2_ok = (bin_counts >= 300).all()
print(f'\nGATE 2: all bins >= 300? {gate2_ok}')
if not gate2_ok:
    raise SystemExit('GATE 2 FAILED -- at least one Mondrian slope-tercile bin has n<300 for Washington. '
                      'STOPPING per the approved plan -- do not proceed with an undersized bin.')
print('GATE 2 PASSED.')
wa_df = wa_df.drop(columns=['slope_bin'])

# =============================================================================
# 5. Write output (new file -- existing 2-region file untouched)
# =============================================================================
combined = pd.concat([df_2region, wa_df], ignore_index=True)
combined.to_csv(OUT_CSV, index=False)
print(f'\nSaved FULL 3-region combined dataset -> {OUT_CSV} (n={len(combined)})')
print(combined.groupby('region').size())
print('(existing 2-region file data/combined_common4_predictors.csv left untouched)')

# =============================================================================
# 6. Point-level curvature-scale re-comparison (Washington points vs.
#    Indonesia points -- NOT full raster vs. points, per the flagged re-check)
# =============================================================================
print()
print('=== Point-level curvature-scale comparison (re-check, both now point samples) ===')
indo = df_2region[df_2region['region'] == 'Indonesia']
wa_curv = wa_df['curvature']
indo_curv = indo['curvature']
print(f"Indonesia curvature (n={len(indo_curv)} points):  min={indo_curv.min():.4f} max={indo_curv.max():.4f} "
      f"mean={indo_curv.mean():.6f} std={indo_curv.std():.4f}")
print(f"Washington curvature (n={len(wa_curv)} points): min={wa_curv.min():.4f} max={wa_curv.max():.4f} "
      f"mean={wa_curv.mean():.6f} std={wa_curv.std():.4f}")
ratio = wa_curv.std() / indo_curv.std()
print(f'std ratio (Washington/Indonesia): {ratio:.2f}x')
same_order = 0.1 <= ratio <= 10
print(f'Same order of magnitude (ratio within 0.1x-10x)? {same_order}')

wa_slope = wa_df['slope']
indo_slope = indo['slope']
print(f"\nIndonesia slope (n={len(indo_slope)} points):  min={indo_slope.min():.2f} max={indo_slope.max():.2f} "
      f"mean={indo_slope.mean():.2f} std={indo_slope.std():.2f}")
print(f"Washington slope (n={len(wa_slope)} points): min={wa_slope.min():.2f} max={wa_slope.max():.2f} "
      f"mean={wa_slope.mean():.2f} std={wa_slope.std():.2f}")
