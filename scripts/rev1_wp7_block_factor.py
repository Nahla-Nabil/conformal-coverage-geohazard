"""
Revision-1 round 3 (pre-registration deviation 7a, 7f): 12 km spatial block-bootstrap intervals for the
factor-decomposition rows whose points are those of the main analysis, and the pre-registered Italian-scaler
variants 1a / 1a' at stratum and landslide-class level.

Rows recomputed (both harmonization schemes unless noted): main pipeline; without curvature; without aspect terms;
slope only; Italian scaler on all features (1a) and without curvature (1a'), scheme 'italy'; logistic regression;
tuned gradient boosting (configuration from results/rev1_wp2_hgb_search.csv); curvature and all features
recomputed at 25 m; focal means 375/750/1,500 m (features rebuilt exactly as scripts/rev1_wp1cd_support_curvature.py).
Pseudo-absence rows keep the range over ten redraws (their points change with every redraw).
Gate: every recomputed coverage equals results/rev1_factor_decomposition.csv (or rev1_wp1ab_scaler_features.csv for
1a/1a') to 1e-9 before any interval is written.
Outputs: results/rev1_wp7_block_factor.csv; results/rev1_factor_decomposition_block.csv (all rows, interval type
stated per row; used by Fig. 9 and Supplementary Table S3).
"""
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, load_regions, run_pipeline, run_scheme, hybrid_regions, mondrian,
                         RANDOM_STATE)
from dem_derivatives import horn_slope_aspect, profile_curvature

assert_baseline()
N_BOOT, BLOCK_M = 10000, 12000
coords = pd.read_csv('data/rev1/point_coordinates.csv')


def block_ids(ds, ids):
    reg = 'Indonesia' if ds == 'Indonesia' else 'USA-WA'
    c = coords[coords.region == reg].set_index('id').loc[ids]
    return np.floor(c['x'].values / BLOCK_M).astype(int) * 100000 + np.floor(c['y'].values / BLOCK_M).astype(int)


def block_ci(cov, blocks):
    rng = np.random.default_rng(42)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    sums = np.array([cov[idx[b]].sum() for b in ub])
    ns = np.array([len(idx[b]) for b in ub])
    draws = rng.integers(0, len(ub), size=(N_BOOT, len(ub)))
    bt = sums[draws].sum(1) / ns[draws].sum(1)
    return np.percentile(bt, 2.5), np.percentile(bt, 97.5), len(ub)


# ---------- 25 m / focal features, rebuilt exactly as rev1_wp1cd_support_curvature.py
CELL = 25.0
DEMS = {'Indonesia': ('data/indonesia/rasters/map_elev.tif', 32749),
        'Washington': ('data/washington/rasters/wa_region3_dem_utm10n.tif', 32610)}


def dem_25m(path, epsg):
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == epsg, src.crs
        z = src.read(1, masked=True).astype('float64').filled(np.nan)
        z[z < -100] = np.nan
        f = src.res[0] / CELL
        h, w = int(src.height * f), int(src.width * f)
        dst_tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        out = np.full((h, w), np.nan)
        reproject(z, out, src_transform=src.transform, src_crs=src.crs, dst_transform=dst_tr,
                  dst_crs=src.crs, resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    return out, dst_tr


def nan_focal_mean(a, size):
    m = np.isfinite(a)
    num = uniform_filter(np.where(m, a, 0.0), size=size, mode='constant')
    den = uniform_filter(m.astype(float), size=size, mode='constant')
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den, den


feats = {}
for region, (path, epsg) in DEMS.items():
    z, tr = dem_25m(path, epsg)
    _, _, slope, aspect = horn_slope_aspect(z, CELL)
    layers = dict(slope=slope, curvature=profile_curvature(z, CELL),
                  northness=np.cos(np.radians(aspect)), eastness=np.sin(np.radians(aspect)))
    c = coords[coords.region == ('Indonesia' if region == 'Indonesia' else 'USA-WA')]
    rows, cols = rasterio.transform.rowcol(tr, c['x'].values, c['y'].values)
    rows, cols = np.asarray(rows), np.asarray(cols)
    feats[(region, '1c-all')] = pd.DataFrame({k: v[rows, cols] for k, v in layers.items()})
    for W in (375, 750, 1500):
        size = int(round(W / CELL)) | 1
        feats[(region, f'1d-{W}m')] = pd.DataFrame({k: nan_focal_mean(v, size)[0][rows, cols] for k, v in layers.items()})
it, ind0, wa0 = load_regions()
# the coordinate file must list points in dataset order (as rev1_wp1cd assumes)
for region, d0, key in (('Indonesia', ind0, 'Indonesia'), ('Washington', wa0, 'USA-WA')):
    assert (coords[coords.region == key]['id'].values == d0['id'].values).all(), f'{region}: coordinate order differs'


def variant_frames(variant):
    ind, wa = ind0.copy(), wa0.copy()
    keep = {}
    for region, d0 in (('Indonesia', ind), ('Washington', wa)):
        f = feats[(region, '1c-all' if variant == '1c-curv' else variant)]
        if variant == '1c-curv':
            d0['curvature'] = f['curvature'].values
        else:
            for k in ('slope', 'curvature', 'northness', 'eastness'):
                d0[k] = f[k].values
        keep[region] = np.isfinite(d0[['slope', 'curvature', 'northness', 'eastness']].values).all(axis=1)
    return ind[keep['Indonesia']].reset_index(drop=True), wa[keep['Washington']].reset_index(drop=True)


def run_frames(variant, scheme):
    ind, wa = variant_frames(variant)
    if scheme == 'hybrid':
        _, ind_s, wa_s = hybrid_regions(it, ind, wa)
        return run_pipeline(scaler_mode='italy', italy=it, indonesia=ind_s, washington=wa_s)
    return run_pipeline(scaler_mode='per_region', italy=it, indonesia=ind, washington=wa)


hg = pd.read_csv('results/rev1_wp2_hgb_search.csv').sort_values('rank_test_score').iloc[0]
HGB = dict(learning_rate=float(hg.param_learning_rate), max_iter=int(hg.param_max_iter),
           max_leaf_nodes=int(hg.param_max_leaf_nodes), min_samples_leaf=int(hg.param_min_samples_leaf),
           l2_regularization=float(hg.param_l2_regularization), max_features=float(hg.param_max_features))
F4 = ['slope', 'curvature', 'northness', 'eastness']
SPECS = [  # (variant label, factor, schemes, callable(scheme) -> run)
    ('Paper pipeline', 'reference', ('per_region', 'hybrid'), lambda sch: run_scheme(sch)),
    ('Without curvature', 'feature definition', ('per_region', 'hybrid'), lambda sch: run_scheme(sch, features=['slope', 'northness', 'eastness'])),
    ('Without aspect terms', 'feature set', ('per_region', 'hybrid'), lambda sch: run_scheme(sch, features=['slope', 'curvature'])),
    ('Slope only', 'feature set', ('per_region', 'hybrid'), lambda sch: run_scheme(sch, features=['slope'])),
    ('Italian scaler, all features (1a)', 'harmonization', ('italy',), lambda sch: run_scheme('italy')),
    ("Italian scaler, without curvature (1a')", 'harmonization', ('italy',), lambda sch: run_scheme('italy', features=['slope', 'northness', 'eastness'])),
    ('Logistic regression', 'classifier', ('per_region', 'hybrid'), lambda sch: run_scheme(sch, model=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))),
    ('Tuned gradient boosting', 'classifier', ('per_region', 'hybrid'), lambda sch: run_scheme(sch, model=HistGradientBoostingClassifier(random_state=RANDOM_STATE, **HGB))),
    ('Curvature recomputed (25 m, one algorithm)', 'feature definition', ('per_region', 'hybrid'), lambda sch: run_frames('1c-curv', sch)),
    ('All features recomputed (25 m, one algorithm)', 'feature definition', ('per_region', 'hybrid'), lambda sch: run_frames('1c-all', sch)),
    ('Focal mean 375 m', 'spatial support', ('per_region', 'hybrid'), lambda sch: run_frames('1d-375m', sch)),
    ('Focal mean 750 m (slope-unit scale)', 'spatial support', ('per_region', 'hybrid'), lambda sch: run_frames('1d-750m', sch)),
    ('Focal mean 1,500 m', 'spatial support', ('per_region', 'hybrid'), lambda sch: run_frames('1d-1500m', sch)),
]

ref = pd.read_csv('results/rev1_factor_decomposition.csv')
wp1ab = pd.read_csv('results/rev1_wp1ab_scaler_features.csv')
ab_name = {'Italian scaler, all features (1a)': '1a_italy_scaler', "Italian scaler, without curvature (1a')": "1a'_italy_scaler_no_curv"}
rows = []
for label, factor, schemes, fn in SPECS:
    for sch in schemes:
        run = fn(sch)
        mond, cov, bins = mondrian(run)
        for reg in ('Indonesia', 'Washington'):
            m = bins[reg] == 'low'
            y = np.asarray(run['sets'][reg]['y'])[m]
            blk = block_ids(reg, run['sets'][reg]['df']['id'].values)[m]
            for pct in (90, 95):
                c = cov[(reg, pct)][m].astype(float)
                # ---- gate against committed point estimates
                if label in ab_name:
                    r0 = wp1ab[(wp1ab.variant == ab_name[label]) & np.isclose(wp1ab.nominal, pct / 100)].iloc[0]
                    expect = r0['ind_low_cov' if reg == 'Indonesia' else 'was_low_cov']
                else:
                    r0 = ref[(ref.variant == label) & (ref.scheme == sch) & (ref.region == reg) & np.isclose(ref.nominal, pct / 100)]
                    assert len(r0) == 1, (label, sch, reg, pct)
                    expect = r0.coverage.iloc[0]
                assert abs(c.mean() - expect) < 1e-9, (label, sch, reg, pct, c.mean(), expect)
                lo, hi, nb = block_ci(c, blk)
                rows.append(dict(variant=label, factor=factor, scheme=sch, region=reg, nominal=pct / 100, n=int(m.sum()),
                                 n_landslides=int((y == 1).sum()), coverage=c.mean(), ci_lo=lo, ci_hi=hi, n_blocks=nb,
                                 coverage_landslide=c[y == 1].mean() if (y == 1).any() else np.nan,
                                 interval='12 km block bootstrap'))
        print(f'{label} / {sch}: gate passed')
B = pd.DataFrame(rows)
B.to_csv('results/rev1_wp7_block_factor.csv', index=False)

# merged table for Fig. 9 / Table S3: block rows + pseudo-absence ranges
pa = ref[ref.factor == 'pseudo-absences'].copy()
pa['interval'] = 'range over 10 redraws'
pa['n_landslides'] = np.nan
pa['n_blocks'] = np.nan
M = pd.concat([B, pa[B.columns]], ignore_index=True)
M.to_csv('results/rev1_factor_decomposition_block.csv', index=False)
pd.set_option('display.width', 250)
print(B[np.isclose(B.nominal, 0.95)][['variant', 'scheme', 'region', 'n', 'n_landslides', 'coverage', 'ci_lo', 'ci_hi', 'n_blocks', 'coverage_landslide']].round(3).to_string(index=False))
