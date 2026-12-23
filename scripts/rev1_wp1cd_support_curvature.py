"""
Revision-1 WP1c/WP1d (R3.3, R1.1, R1.6, R3.1): harmonized curvature and spatial support.

For both OOD regions the four features are recomputed from each region's own DEM with ONE
algorithm (Horn slope/aspect, Zevenbergen-Thorne profile curvature, validated functions imported
from scripts/dem_derivatives.py) on a DEM resampled (average) to 25 m, the resolution of the EU-DEM
used for Italy's slope units (Alvioli et al. preprint, DOI 10.31223/X52S9C). Italy's features stay
as published (slope-unit means; tcurv_aver = profile curvature per that preprint, see notes N1).

Variants (each under the per_region and hybrid harmonization schemes):
  1c-curv     : original point slope/aspect; curvature = 25 m ZT profile curvature at the point
  1c-all      : all four features = 25 m point values
  1d-W        : all four features = focal means over a W x W window around the point, W in
                {375, 750, 1500} m (750 m ~ sqrt of Italy's mean slope-unit area); northness/eastness
                averaged as cos/sin of aspect cells, as for Italy's slope units
Edge handling: points with NaN derivatives (coast/raster edge) are dropped and counted; focal means use valid cells only; points whose window is < 80 % valid are flagged
and a sensitivity run excluding them is reported.
Mondrian bins use each variant's own slope with the unchanged Italy-calibration cutpoints.
Output: results/rev1_wp1cd_support_curvature.csv
"""
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import uniform_filter

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, load_regions, run_pipeline, hybrid_regions, mondrian,
                         pooled_coverage, bootstrap_ci, bootstrap_diff_ci)
from dem_derivatives import horn_slope_aspect, profile_curvature

assert_baseline()
CELL = 25.0
WINDOWS = [375, 750, 1500]
DEMS = {'Indonesia': ('data/indonesia/rasters/map_elev.tif', 32749),
        'Washington': ('data/washington/rasters/wa_region3_dem_utm10n.tif', 32610)}
coords = pd.read_csv('data/rev1/point_coordinates.csv')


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


feats_by_variant = {}  # (region, variant) -> DataFrame of features (+ valid fraction)
for region, (path, epsg) in DEMS.items():
    z, tr = dem_25m(path, epsg)
    _, _, slope, aspect = horn_slope_aspect(z, CELL)
    profc = profile_curvature(z, CELL)
    north, east = np.cos(np.radians(aspect)), np.sin(np.radians(aspect))
    layers = dict(slope=slope, curvature=profc, northness=north, eastness=east)
    reg_key = 'Indonesia' if region == 'Indonesia' else 'USA-WA'
    c = coords[coords.region == reg_key]
    rows, cols = rasterio.transform.rowcol(tr, c['x'].values, c['y'].values)
    rows, cols = np.asarray(rows), np.asarray(cols)
    assert (rows >= 0).all() and (rows < z.shape[0]).all() and (cols >= 0).all() and (cols < z.shape[1]).all()
    pt = pd.DataFrame({k: v[rows, cols] for k, v in layers.items()})
    pt['valid_frac'] = np.where(pt[['slope', 'curvature']].notna().all(axis=1), 1.0, 0.0)
    print(f'{region}: points with NaN 25 m derivative (coast/edge, dropped in 1c variants): '
          f'{int((pt.valid_frac == 0).sum())}')
    feats_by_variant[(region, '1c-all')] = pt
    for W in WINDOWS:
        size = int(round(W / CELL)) | 1  # odd window in cells
        fm = {}
        for k, v in layers.items():
            fm[k], den = nan_focal_mean(v, size)
        d = pd.DataFrame({k: v[rows, cols] for k, v in fm.items()})
        d['valid_frac'] = den[rows, cols]
        feats_by_variant[(region, f'1d-{W}m')] = d
    print(f'{region}: 25 m DEM {z.shape}; point slope mean {pt.slope.mean():.2f} deg; '
          f'profc sd {pt.curvature.std():.3g}; 750 m valid<0.8: '
          f'{(feats_by_variant[(region, "1d-750m")].valid_frac < 0.8).sum()}')

it, ind0, wa0 = load_regions()
print(f'Italy slope-unit features: slope mean {it.slope.mean():.2f}, curvature sd {it.curvature.std():.3g}')


def variant_frames(variant, exclude_edge=False):
    ind, wa = ind0.copy(), wa0.copy()
    keep = {}
    for region, d0 in (('Indonesia', ind), ('Washington', wa)):
        if variant == '1c-curv':
            f = feats_by_variant[(region, '1c-all')]
            d0['curvature'] = f['curvature'].values
        else:
            f = feats_by_variant[(region, variant)]
            for k in ('slope', 'curvature', 'northness', 'eastness'):
                d0[k] = f[k].values
        ok = np.isfinite(d0[['slope', 'curvature', 'northness', 'eastness']].values).all(axis=1)
        keep[region] = ok & ((f['valid_frac'].values >= 0.8) if exclude_edge else True)
    return ind[keep['Indonesia']].reset_index(drop=True), wa[keep['Washington']].reset_index(drop=True)


rows_out = []
VARIANTS = [('1c-curv', False), ('1c-all', False)] + [(f'1d-{W}m', False) for W in WINDOWS] + \
           [(f'1d-{W}m', True) for W in WINDOWS]
for variant, excl in VARIANTS:
    ind, wa = variant_frames(variant, excl)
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
            rec = dict(variant=variant + (' (edge-excluded)' if excl else ''), scheme=scheme, nominal=nom)
            low = {}
            for ds in ('Indonesia', 'Washington'):
                key = ds.lower()[:3]
                m = bins[ds] == 'low'
                c = cov[(ds, pct)][m]
                y = run['sets'][ds]['y'][m]
                lo, hi = bootstrap_ci(c)
                rec.update({f'{key}_pooled': pooled[(pooled.dataset == ds) & np.isclose(pooled.nominal, nom)]['coverage'].iloc[0],
                            f'{key}_low_n': int(m.sum()), f'{key}_low_cov': c.mean(),
                            f'{key}_low_ci_lo': lo, f'{key}_low_ci_hi': hi,
                            f'{key}_low_cov_landslide': c[y == 1].mean()})
                for b in ('mid', 'high'):
                    rec[f'{key}_{b}_cov'] = mond[(mond.dataset == ds) & (mond.bin == b) &
                                                 np.isclose(mond.nominal, nom)]['coverage'].iloc[0]
                low[ds] = c
            dlo, dhi = bootstrap_diff_ci(low['Washington'], low['Indonesia'])
            rec.update(diff_ci_lo=dlo, diff_ci_hi=dhi)
            rows_out.append(rec)
        print(f'done {variant}{" edge-excl" if excl else ""} / {scheme}')

out = pd.DataFrame(rows_out)
out.to_csv('results/rev1_wp1cd_support_curvature.csv', index=False)
pd.set_option('display.width', 250)
print(out[['variant', 'scheme', 'nominal', 'ind_pooled', 'ind_low_n', 'ind_low_cov', 'ind_low_ci_hi',
           'ind_low_cov_landslide', 'was_pooled', 'was_low_n', 'was_low_cov', 'was_low_ci_hi',
           'was_low_cov_landslide', 'diff_ci_lo', 'diff_ci_hi']].round(3).to_string(index=False))
