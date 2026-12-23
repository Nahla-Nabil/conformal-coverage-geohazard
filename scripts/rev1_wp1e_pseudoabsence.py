"""
Revision-1 WP1e (R3.5, R1.1(2)): pseudo-absence sensitivity to exclusion distance.

Presence points are unchanged. Pseudo-absences are re-drawn (same count as presences, 1:1) with
exclusion buffers of 0 / 100 / 250 / 500 m, 10 independent draws per buffer (seeds 1000+draw):
  Indonesia : uniform random locations in valid cells of the Pacitan rasters, excluding cells within
              the buffer of the mapped landslide POLYGONS (0 m = outside the polygons themselves).
              Features sampled from the original 10 m layers (slope, profc, aspect -> cos/sin),
              exactly as the published dataset (convention verified: max diff 1e-16).
  Washington: uniform random locations in valid cells of the derivative raster, excluding cells within
              the buffer of the presence CENTROIDS (0 m = not the presence cell; Washington has no
              polygons), i.e. the original sampler's rule plus a distance buffer.
Each draw is run through the identical pipeline under the per_region and hybrid schemes; Mondrian
low-bin coverage (overall and landslide-class) is summarized across draws (mean, min, max).
Output: results/rev1_wp1e_pseudoabsence_draws.csv, results/rev1_wp1e_pseudoabsence_summary.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.sample import sample_gen
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, load_regions, run_pipeline, hybrid_regions, mondrian, pooled_coverage

assert_baseline()
BUFFERS = [0, 100, 250, 500]
N_DRAWS = 10
it, ind0, wa0 = load_regions()
coords = pd.read_csv('data/rev1/point_coordinates.csv')


def allowed_mask_from_exclusion(valid, excl, buffer_m, cell):
    """valid & farther than buffer_m from any excluded cell."""
    if buffer_m == 0:
        return valid & ~excl
    dist = distance_transform_edt(~excl) * cell
    return valid & (dist > buffer_m)


def draw_cells(allowed, n, rng, transform):
    idx = np.flatnonzero(allowed)
    pick = rng.choice(idx, size=n, replace=False)
    r, c = np.unravel_index(pick, allowed.shape)
    x, y = rasterio.transform.xy(transform, r, c, offset='center')
    cell = transform.a
    return np.asarray(x) + rng.uniform(-cell / 2, cell / 2, n), np.asarray(y) + rng.uniform(-cell / 2, cell / 2, n)


# ---------------------------------------------------------------- Indonesia setup
R = 'data/indonesia/rasters/'
with rasterio.open(R + 'map_slope.tif') as s:
    i_tr, i_shape, i_valid = s.transform, s.shape, s.read_masks(1) > 0
poly = gpd.read_file('data/indonesia/vectors/landslide_pacitan.gpkg')
i_excl = rasterize(((g, 1) for g in poly.geometry), out_shape=i_shape, transform=i_tr,
                   all_touched=True, dtype='uint8').astype(bool)
i_src = {k: rasterio.open(R + f'map_{k}.tif') for k in ('slope', 'profc', 'aspect')}


def indonesia_features(x, y):
    pts = list(zip(x, y))
    sl = np.array([v[0] for v in sample_gen(i_src['slope'], pts)])
    pc = np.array([v[0] for v in sample_gen(i_src['profc'], pts)])
    asp = np.radians(np.array([v[0] for v in sample_gen(i_src['aspect'], pts)]))
    return pd.DataFrame(dict(slope=sl, curvature=pc, northness=np.cos(asp), eastness=np.sin(asp)))


# --------------------------------------------------------------- Washington setup
DERIV = 'data/washington/rasters/wa_region3_derivatives.tif'
w_src = rasterio.open(DERIV)
w_tr, w_shape = w_src.transform, w_src.shape
w_valid = np.isfinite(w_src.read()).all(axis=0)
wp = coords[(coords.region == 'USA-WA') & (coords.target == 1)]
pr, pc_ = rasterio.transform.rowcol(w_tr, wp.x.values, wp.y.values)
w_excl = np.zeros(w_shape, bool)
w_excl[np.asarray(pr), np.asarray(pc_)] = True


def washington_features(x, y):
    v = np.array(list(sample_gen(w_src, zip(x, y))), dtype=float)
    return pd.DataFrame(v, columns=['slope', 'curvature', 'northness', 'eastness'])


def build_region(df0, feats):
    pres = df0[df0.target == 1].reset_index(drop=True)
    ab = feats.copy()
    ab['target'] = 0
    ab['region'] = df0.region.iloc[0]
    ab['id'] = np.arange(len(ab)) + 10_000_000
    out = pd.concat([pres, ab[pres.columns]], ignore_index=True)
    assert np.isfinite(out[['slope', 'curvature', 'northness', 'eastness']].values).all()
    return out


rows = []
for buf in BUFFERS:
    i_allowed = allowed_mask_from_exclusion(i_valid, i_excl, buf, i_tr.a)
    w_allowed = allowed_mask_from_exclusion(w_valid, w_excl, buf, w_tr.a)
    print(f'buffer {buf} m: allowed cells Indonesia {i_allowed.sum():,} ({i_allowed.mean():.1%} of grid), '
          f'Washington {w_allowed.sum():,}')
    for draw in range(N_DRAWS):
        rng = np.random.default_rng(1000 + draw)
        n_i = int((ind0.target == 0).sum())
        n_w = int((wa0.target == 0).sum())
        ind = build_region(ind0, indonesia_features(*draw_cells(i_allowed, n_i, rng, i_tr)))
        wa = build_region(wa0, washington_features(*draw_cells(w_allowed, n_w, rng, w_tr)))
        for scheme in ('per_region', 'hybrid'):
            if scheme == 'hybrid':
                _, ind_s, wa_s = hybrid_regions(it, ind, wa)
                run = run_pipeline(scaler_mode='italy', italy=it, indonesia=ind_s, washington=wa_s)
            else:
                run = run_pipeline(scaler_mode='per_region', italy=it, indonesia=ind, washington=wa)
            pooled = pooled_coverage(run)
            mond, cov, bins = mondrian(run)
            for pct in (90, 95):
                nom = pct / 100
                rec = dict(buffer_m=buf, draw=draw, scheme=scheme, nominal=nom)
                for ds in ('Indonesia', 'Washington'):
                    key = ds.lower()[:3]
                    m = bins[ds] == 'low'
                    y = run['sets'][ds]['y'][m]
                    c = cov[(ds, pct)][m]
                    rec.update({f'{key}_pooled': pooled[(pooled.dataset == ds) & np.isclose(pooled.nominal, nom)]['coverage'].iloc[0],
                                f'{key}_low_n': int(m.sum()), f'{key}_low_cov': c.mean(),
                                f'{key}_low_cov_landslide': c[y == 1].mean(),
                                f'{key}_low_cov_nonlandslide': c[y == 0].mean()})
                rows.append(rec)
    print(f'  buffer {buf} m: {N_DRAWS} draws done')

draws = pd.DataFrame(rows)
draws.to_csv('results/rev1_wp1e_pseudoabsence_draws.csv', index=False)
cols = ['ind_pooled', 'ind_low_n', 'ind_low_cov', 'ind_low_cov_landslide',
        'was_pooled', 'was_low_n', 'was_low_cov', 'was_low_cov_landslide']
summ = draws.groupby(['scheme', 'nominal', 'buffer_m'])[cols].agg(['mean', 'min', 'max'])
summ.columns = ['_'.join(c) for c in summ.columns]
summ.reset_index().to_csv('results/rev1_wp1e_pseudoabsence_summary.csv', index=False)
pd.set_option('display.width', 250)
print(draws.groupby(['scheme', 'nominal', 'buffer_m'])[cols].mean().round(3).to_string())
print(draws.groupby(['scheme', 'nominal', 'buffer_m'])[['ind_low_cov', 'was_low_cov']].agg(['min', 'max']).round(3).to_string())
