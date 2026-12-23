"""
Revision-1, pre-registration deviation 11 (committed 9f0bf96 before this was run): two evaluation-only checks of the
Washington stratum failure raised by the independent reviewer simulation of 20 Oct 2026.

(a) Without depositional fans: drop landslide points whose USGS LS_Type is 'fan' (type mapping and gate exactly as
    rev1_wp8_by_type.py). a1: pseudo-absences unchanged; a2: the same number of pseudo-absences removed at random
    (seed 42) to keep the 1:1 design.
(b) Pseudo-absences near the mapped inventory: keep pseudo-absences whose nearest dataset landslide point is within
    1 km (b1) or 2 km (b2); landslide points unchanged.

Model, Italian calibration set, Mondrian cutpoints and scalers are those of the main analysis (seed 42). For each
variant, scheme and level: pooled coverage, low-slope stratum coverage with a 12 km block-bootstrap interval (10,000
resamples, as rev1_wp7_block_factor.py), low-slope landslide- and non-landslide-class coverage, counts.
Gates: assert_baseline(); type-mapping gate; the 'full' variant reproduces the main low-slope coverage
(results/rev1_terciles_two_schemes.csv or mondrian output) to 1e-9.
Output: results/rev1_wp11_fans_footprint.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
from shapely.geometry import Point
from scipy.spatial import cKDTree

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian

assert_baseline()
N_BOOT, BLOCK_M = 10000, 12000
coords = pd.read_csv('data/rev1/point_coordinates.csv')
wa_xy = coords[coords.region == 'USA-WA'].set_index('id')

# ---- type of every Washington landslide point (as rev1_wp8_by_type.py)
raw = pd.read_csv('data/washington/vectors/wa_region3_presence_raw.csv', low_memory=False)
g = gpd.GeoDataFrame(raw, geometry=[Point(x, y) for x, y in zip(raw['Lon_W'], raw['Lat_N'])],
                     crs='EPSG:4326').to_crs('EPSG:32610')
with rasterio.open('data/washington/rasters/wa_region3_derivatives.tif') as src:
    vals = np.array(list(sample_gen(src, [(p.x, p.y) for p in g.geometry])), dtype=np.float64)
valid = np.isfinite(vals).all(axis=1)
is_fan = (raw.loc[valid, 'LS_Type'].fillna('').str.strip().str.lower().values == 'fan')


def block_ci(cov, blocks):
    rng = np.random.default_rng(42)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    sums = np.array([cov[idx[b]].sum() for b in ub])
    ns = np.array([len(idx[b]) for b in ub])
    draws = rng.integers(0, len(ub), size=(N_BOOT, len(ub)))
    bt = sums[draws].sum(1) / ns[draws].sum(1)
    return np.percentile(bt, 2.5), np.percentile(bt, 97.5), len(ub)


rows = []
for sch in ('per_region', 'hybrid'):
    run = run_scheme(sch)
    mond, cov, bins = mondrian(run, datasets=('Washington',))
    df = run['sets']['Washington']['df'].reset_index(drop=True)
    y = np.asarray(run['sets']['Washington']['y']).astype(int)
    pres, absn = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    assert len(pres) == valid.sum()
    assert np.allclose(df['slope'].values[pres], vals[valid, 0], atol=1e-9), 'presence order/value mismatch'
    xy = wa_xy.loc[df['id'].values, ['x', 'y']].values
    assert (wa_xy.loc[df['id'].values, 'target'].values == y).all(), 'coordinate/label mismatch'
    blocks = np.floor(xy[:, 0] / BLOCK_M).astype(int) * 100000 + np.floor(xy[:, 1] / BLOCK_M).astype(int)
    low = bins['Washington'] == 'low'

    fan_idx = pres[is_fan]
    rng = np.random.default_rng(42)
    drop_abs = rng.choice(absn, size=len(fan_idx), replace=False)
    d_near = cKDTree(xy[pres]).query(xy[absn])[0]
    variants = {
        'full': np.ones(len(y), bool),
        'a1_no_fans': ~np.isin(np.arange(len(y)), fan_idx),
        'a2_no_fans_balanced': ~np.isin(np.arange(len(y)), np.r_[fan_idx, drop_abs]),
        'b1_absences_within_1km': np.r_[np.ones(len(pres), bool), d_near <= 1000][np.argsort(np.r_[pres, absn])],
        'b2_absences_within_2km': np.r_[np.ones(len(pres), bool), d_near <= 2000][np.argsort(np.r_[pres, absn])],
    }
    for pct in (90, 95):
        c = cov[('Washington', pct)].astype(float)
        ref = mond[(mond.dataset == 'Washington') & np.isclose(mond.nominal, pct / 100) & (mond.bin == 'low')]
        if len(ref):
            assert abs(c[low].mean() - ref.iloc[0]['coverage']) < 1e-9, 'full-variant gate failed'
        for name, keep in variants.items():
            m = keep & low
            lo, hi, nb = block_ci(c[m], blocks[m])
            rows.append(dict(scheme=sch, nominal=pct / 100, variant=name, n_points=int(keep.sum()),
                             n_landslides=int((keep & (y == 1)).sum()), n_low=int(m.sum()),
                             pooled_coverage=c[keep].mean(), low_coverage=c[m].mean(), low_block_lo=lo,
                             low_block_hi=hi, n_blocks=nb, low_landslide_cov=c[m & (y == 1)].mean(),
                             low_nonlandslide_cov=c[m & (y == 0)].mean(),
                             n_low_landslides=int((m & (y == 1)).sum())))
R = pd.DataFrame(rows)
R.to_csv('results/rev1_wp11_fans_footprint.csv', index=False)
pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
