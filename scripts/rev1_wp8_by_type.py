"""
Revision-1 round 4 (pre-registration deviation 8d): does landslide type or centroid placement explain the low-slope
landslide failure?

Washington: the USGS inventory gives a type (LS_Type) for each presence record. Presence records are mapped to the
dataset's landslide points by re-sampling the derivative raster at the raw coordinates in raw order, keeping valid
cells exactly as scripts/build_thirdregion_dataset.py does (gate: sampled slope equals the dataset slope to 1e-9 for
every landslide point). Low-slope landslide coverage (slope-Mondrian, 95 % and 90 %) is reported by type group under
both harmonization schemes.
Indonesia: landslide polygons are available. For each polygon the 90th percentile and the maximum of the 10 m slope
raster inside the polygon are computed; for low-slope landslide centroids this shows whether the failure source is on
steeper ground than the centroid. Coverage of low-slope landslides is compared by whether the polygon's 90th-percentile
slope exceeds the 10.80 deg upper tercile cutpoint.
Outputs: results/rev1_wp8_by_type_washington.csv, results/rev1_wp8_polygon_slope_indonesia.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.sample import sample_gen
from shapely.geometry import Point

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian

assert_baseline()

# ---------------------------------------------------------------- Washington by type
raw = pd.read_csv('data/washington/vectors/wa_region3_presence_raw.csv', low_memory=False)
g = gpd.GeoDataFrame(raw, geometry=[Point(x, y) for x, y in zip(raw['Lon_W'], raw['Lat_N'])], crs='EPSG:4326').to_crs('EPSG:32610')
with rasterio.open('data/washington/rasters/wa_region3_derivatives.tif') as src:
    vals = np.array(list(sample_gen(src, [(p.x, p.y) for p in g.geometry])), dtype=np.float64)
valid = np.isfinite(vals).all(axis=1)
types = raw.loc[valid, 'LS_Type'].fillna('not recorded').str.strip().str.lower().values


def group(t):
    if t == 'fan':
        return 'fan (deposit)'
    if 'complex' in t or 'flow' in t:
        return 'complex or flow'
    if 'slide' in t:
        return 'slide (rotational or translational)'
    if 'fall' in t or 'topple' in t:
        return 'fall or topple'
    if t == 'not recorded':
        return 'not recorded'
    return 'other'


grp = np.array([group(t) for t in types])
rows = []
for sch in ('per_region', 'hybrid'):
    run = run_scheme(sch)
    mond, cov, bins = mondrian(run, datasets=('Washington',))
    df = run['sets']['Washington']['df'].reset_index(drop=True)
    y = np.asarray(run['sets']['Washington']['y'])
    pres = np.flatnonzero(y == 1)
    assert len(pres) == valid.sum(), (len(pres), valid.sum())
    assert np.allclose(df['slope'].values[pres], vals[valid, 0], atol=1e-9), 'presence order/value mismatch'
    low = bins['Washington'][pres] == 'low'
    for pct in (90, 95):
        c = cov[('Washington', pct)][pres]
        for gname in sorted(set(grp)) + ['all']:
            m = (grp == gname) if gname != 'all' else np.ones(len(grp), bool)
            rows.append(dict(scheme=sch, nominal=pct / 100, type_group=gname, n_landslides=int(m.sum()),
                             share_low_slope=low[m].mean(), n_low=int((m & low).sum()),
                             low_coverage=c[m & low].mean() if (m & low).any() else np.nan,
                             all_slopes_coverage=c[m].mean()))
W = pd.DataFrame(rows)
W.to_csv('results/rev1_wp8_by_type_washington.csv', index=False)
print('Washington: type mapping gate passed')

# ---------------------------------------------------------------- Indonesia polygon slope
poly = gpd.read_file('data/indonesia/vectors/landslide_pacitan.gpkg')
cent = gpd.read_file('data/indonesia/vectors/ls_center.gpkg')
with rasterio.open('data/indonesia/rasters/map_slope.tif') as src:
    poly = poly.to_crs(src.crs)
    cent = cent.to_crs(src.crs)
    p90, pmax = [], []
    for geom in poly.geometry:
        arr, _ = rio_mask(src, [geom], crop=True, all_touched=True, filled=False)
        a = arr[0].compressed().astype(float)
        a = a[np.isfinite(a) & (a >= 0)]
        p90.append(np.percentile(a, 90) if len(a) else np.nan)
        pmax.append(a.max() if len(a) else np.nan)
    c_slope = np.array([v[0] for v in sample_gen(src, [(p.x, p.y) for p in cent.geometry])], float)
poly['p90_slope'], poly['max_slope'] = p90, pmax
# centroid -> polygon by containment (nearest polygon if a centroid falls just outside)
j = gpd.sjoin_nearest(cent[['geometry']], poly[['p90_slope', 'max_slope', 'geometry']], how='left')
j = j[~j.index.duplicated()]
run = run_scheme('per_region')
mond, cov, bins = mondrian(run, datasets=('Indonesia',))
d = run['sets']['Indonesia']['df'].reset_index(drop=True)
y = np.asarray(run['sets']['Indonesia']['y'])
pres = np.flatnonzero(y == 1)
assert len(pres) == len(cent)
# order check: dataset landslide slope equals the centroid raster sample
assert np.allclose(d['slope'].values[pres], c_slope, atol=1e-6), 'Indonesia centroid order mismatch'
low = bins['Indonesia'][pres] == 'low'
P = pd.DataFrame(dict(centroid_slope=c_slope, p90_slope=j['p90_slope'].values, max_slope=j['max_slope'].values,
                      low=low, cov95=cov[('Indonesia', 95)][pres], cov90=cov[('Indonesia', 90)][pres]))
P.to_csv('results/rev1_wp8_polygon_slope_indonesia.csv', index=False)
pd.set_option('display.width', 220)
print(W[np.isclose(W.nominal, 0.95)].round(3).to_string(index=False))
L = P[P.low]
print(f'Indonesia low-slope landslides: n={len(L)}, centroid slope median {L.centroid_slope.median():.1f}, '
      f'polygon p90 median {L.p90_slope.median():.1f}, max median {L.max_slope.median():.1f}; '
      f'p90 > 10.80 deg: {(L.p90_slope > 10.80).sum()}; covered(95%) among those {L[L.p90_slope > 10.80].cov95.mean():.3f}, '
      f'among others {L[L.p90_slope <= 10.80].cov95.mean():.3f}')
