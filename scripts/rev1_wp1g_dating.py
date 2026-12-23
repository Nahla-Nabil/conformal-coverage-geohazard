"""
Revision-1 WP1g (R3.4, R1.1(4)): inventory dating. Washington presence records carry a specific event date
(Date_Min) for only 476 of 12,200 records, so a dated-only dataset cannot be built with balanced classes.
Instead we compare landslide-class coverage for dated vs undated Washington landslides (same model, same
calibration, both harmonization schemes), overall and in the low-slope stratum, plus records dated >= 2000.
Row mapping: Washington presence rows are the USGS CSV rows with finite derivative values, in CSV order
(scripts/build_thirdregion_dataset.py); asserted against the recovered coordinates.
Output: results/rev1_wp1g_dating.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
from shapely.geometry import Point

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, bootstrap_ci

assert_baseline()
raw = pd.read_csv('data/washington/vectors/wa_region3_presence_raw.csv')
g = gpd.GeoDataFrame(raw, geometry=[Point(a, b) for a, b in zip(raw.Lon_W, raw.Lat_N)], crs=4326).to_crs(32610)
with rasterio.open('data/washington/rasters/wa_region3_derivatives.tif') as s:
    v = np.array(list(sample_gen(s, [(p.x, p.y) for p in g.geometry])), float)
valid = np.isfinite(v).all(1)
pres = raw[valid].reset_index(drop=True)
coords = pd.read_csv('data/rev1/point_coordinates.csv')
cw = coords[(coords.region == 'USA-WA') & (coords.target == 1)].reset_index(drop=True)
assert len(cw) == len(pres)
assert np.allclose(cw.x.values, g[valid].geometry.x.values) and np.allclose(cw.y.values, g[valid].geometry.y.values)
year = pd.to_datetime(pres['Date_Min'], errors='coerce').dt.year
dated = year.notna().values
recent = (year >= 2000).fillna(False).values
print(f'Washington presences: {len(pres)}; dated {dated.sum()}; dated >= 2000 {recent.sum()}')

rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    mond, cov, bins = mondrian(run)
    y = run['sets']['Washington']['y']
    pos = np.flatnonzero(y == 1)
    assert len(pos) == len(pres)
    for pct in (90, 95):
        c_pos = cov[('Washington', pct)][pos]
        b_pos = bins['Washington'][pos]
        for grp, m in (('all landslides', np.ones(len(pos), bool)), ('dated', dated), ('undated', ~dated),
                       ('dated >= 2000', recent)):
            for stratum, sm in (('all slopes', np.ones(len(pos), bool)), ('low slope', b_pos == 'low')):
                mm = m & sm
                c = c_pos[mm]
                lo, hi = bootstrap_ci(c) if len(c) > 1 else (np.nan, np.nan)
                rows.append(dict(scheme=scheme, nominal=pct / 100, group=grp, stratum=stratum, n=int(mm.sum()),
                                 landslide_coverage=c.mean() if len(c) else np.nan, ci_lo=lo, ci_hi=hi))
out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp1g_dating.csv', index=False)
pd.set_option('display.width', 200)
print(out.round(3).to_string(index=False))
