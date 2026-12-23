"""
Third-region (Washington) DEM derivatives: slope, aspect, profile curvature.

No richdem/whitebox/GDAL Python bindings are installed, and installing them
is unreliable on Windows outside conda (confirmed at plan time: no prebuilt
richdem wheel, whitebox needs a separate compiled binary, rasterio's bundled
GDAL doesn't expose DEMProcessing to Python). Instead this implements the
formulas by hand -- short, citable, testable 3x3-kernel finite differences --
using only rasterio + numpy + scipy.ndimage (already installed):

  - Horn (1981) weighted finite-difference kernels for slope/aspect.
  - Zevenbergen & Thorne (1987) / ESRI-style local-quadratic-surface fit for
    profile curvature (curvature in the direction of steepest slope).

Formulas are identical to those already used for Indonesia (main.tex Table
tab:features):
    slope   = arctan(sqrt(dzdx**2 + dzdy**2))
    aspect  = arctan2(dzdy, -dzdx), converted to compass convention
              (0=N, 90=E, 180=S, 270=W, clockwise)
    northness = cos(aspect), eastness = sin(aspect)

Curvature computed here is PROFILE curvature specifically -- matches
Indonesia's point-sampled `profc`, NOT Italy's polygon-aggregated
`tcurv_aver` (see Gate 3, third-region plan: this is one of the two required
spatial-support heterogeneity points).

Per the approved third-region plan, order of operations is mandatory:
synthetic validation against surfaces with KNOWN ANALYTIC answers runs FIRST
and must pass before the real Washington DEM is touched. Any failed
assertion stops the script (SystemExit) -- consistent with the
sanity-assertion convention used elsewhere in this repo (aps_robustness.py,
gbm_robustness.py).
"""

import os

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from scipy.ndimage import convolve

DEM_PATH = 'data/washington/rasters/wa_region3_dem_utm10n.tif'
OUT_PATH = 'data/washington/rasters/wa_region3_derivatives.tif'

# Washington third-region bounding box (WGS84), per the approved plan --
# used only for the real-data Gate-6-style plausibility check below.
WA_LAT_RANGE = (47.75, 48.25)
WA_LON_RANGE = (-122.25, -121.50)


# =============================================================================
# Horn (1981) slope/aspect
# =============================================================================
def horn_slope_aspect(z, cellsize):
    """
    z: 2D array, row index increases SOUTH, column index increases EAST
       (standard raster/array convention -- matches rasterio's .read() layout).
    cellsize: pixel size, same linear units as z's elevation values (meters
              here -- the DEM is in UTM).

    Returns (dzdx, dzdy, slope_deg, aspect_deg):
      dzdx: partial derivative of z in the +EAST direction.
      dzdy: partial derivative of z in the +SOUTH direction (row-increasing
            direction in the array -- NOT north).
      slope_deg: slope angle in degrees, arctan(gradient magnitude).
      aspect_deg: downslope-facing direction in COMPASS degrees (0=N, 90=E,
                  180=S, 270=W, clockwise from north) -- the direction water
                  would flow, not the surface-normal azimuth.
    """
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float) / (8 * cellsize)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float) / (8 * cellsize)
    dzdx = convolve(z, kx, mode='nearest')
    dzdy = convolve(z, ky, mode='nearest')
    slope_deg = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # arctan2(dzdy, -dzdx) gives the downhill-direction angle in the array's
    # own (east, south) axes; (270 - angle) % 360 converts that to standard
    # compass bearing. This exact offset was empirically validated against
    # synthetic tilted planes swept through the full 360-degree compass (see
    # run_synthetic_validation() below) -- do not change without re-running
    # that validation. An earlier draft used (90 - angle) % 360 and was
    # exactly 180 degrees off; this was caught only by the synthetic test.
    aspect_rad = np.arctan2(dzdy, -dzdx)
    aspect_deg = (270.0 - np.degrees(aspect_rad)) % 360.0
    return dzdx, dzdy, slope_deg, aspect_deg


# =============================================================================
# Zevenbergen & Thorne (1987) / ESRI-style profile curvature
# =============================================================================
def profile_curvature(z, cellsize):
    """
    Profile curvature: curvature of the surface measured in the direction of
    steepest slope (governs flow acceleration/deceleration, hence erosion vs.
    deposition potential). Uses the standard local-quadratic-surface fit to
    each 3x3 neighborhood (Zevenbergen & Thorne 1987; also the formula
    ESRI's Curvature/Slope/Aspect toolset documents):
        Z = D*x^2 + E*y^2 + F*x*y + G*x + H*y + I

    Sign convention (validated below against synthetic paraboloids, since
    GIS packages are NOT consistent on this point): POSITIVE profile
    curvature = upwardly CONVEX (e.g. a ridge/dome crest -- flow
    accelerates); NEGATIVE = upwardly CONCAVE (e.g. a valley/bowl bottom --
    flow decelerates, water pools). This matches ESRI's general "Curvature"
    sign convention (-2*(D+E)); D and E map directly to half of the local
    quadratic's own second-derivative coefficients, so there is no separate
    sign flip applied for the profile-specific formula here.

    cellsize: pixel size, same linear units as z (meters).
    Returns profc (2D array, units = 1/meters).
    """
    L = cellsize
    kD = np.zeros((3, 3)); kD[1, 0] = 0.5 / L**2; kD[1, 2] = 0.5 / L**2; kD[1, 1] = -1.0 / L**2
    kE = np.zeros((3, 3)); kE[0, 1] = 0.5 / L**2; kE[2, 1] = 0.5 / L**2; kE[1, 1] = -1.0 / L**2
    kF = np.zeros((3, 3))
    kF[0, 0] = -1.0 / (4 * L**2); kF[0, 2] = 1.0 / (4 * L**2)
    kF[2, 0] = 1.0 / (4 * L**2); kF[2, 2] = -1.0 / (4 * L**2)
    kG = np.zeros((3, 3)); kG[1, 0] = -1.0 / (2 * L); kG[1, 2] = 1.0 / (2 * L)
    kH = np.zeros((3, 3)); kH[0, 1] = 1.0 / (2 * L); kH[2, 1] = -1.0 / (2 * L)

    D = convolve(z, kD, mode='nearest')
    E = convolve(z, kE, mode='nearest')
    F = convolve(z, kF, mode='nearest')
    G = convolve(z, kG, mode='nearest')
    H = convolve(z, kH, mode='nearest')

    denom = G**2 + H**2
    with np.errstate(invalid='ignore', divide='ignore'):
        profc = -2.0 * (D * G**2 + E * H**2 + F * G * H) / denom
    profc = np.where(denom < 1e-12, 0.0, profc)  # flat cells: steepest-slope direction undefined -> 0
    return profc


# =============================================================================
# Synthetic validation -- MUST pass before touching real data
# =============================================================================
def run_synthetic_validation():
    print('=' * 78)
    print('SYNTHETIC VALIDATION (must pass before real-data derivation)')
    print('=' * 78)
    cellsize = 1.0
    n = 41
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy = n // 2, n // 2
    X = (xx - cx) * cellsize
    Y = (yy - cy) * cellsize
    i, j = cy, cx
    tol = 1e-6

    # --- Slope/aspect: full 360-deg compass sweep at a fixed 30-deg slope ---
    # General tilted-plane formula: for a plane whose downhill direction is
    # compass bearing theta and slope angle slope_deg, elevation
    # z = tan(slope) * (cos(theta)*Y - sin(theta)*X) decreases in exactly
    # that compass direction (derived and cardinal/diagonal-checked by hand).
    print('\n[1/4] Tilted-plane slope/aspect, full 360-degree compass sweep at 30 deg slope')
    max_err_slope, max_err_aspect = 0.0, 0.0
    for theta_deg in range(0, 360, 15):
        theta = np.radians(theta_deg)
        tan_s = np.tan(np.radians(30.0))
        z = tan_s * (np.cos(theta) * Y - np.sin(theta) * X)
        _, _, slope_deg, aspect_deg = horn_slope_aspect(z, cellsize)
        err_slope = abs(slope_deg[i, j] - 30.0)
        err_aspect = min(abs(aspect_deg[i, j] - theta_deg), 360 - abs(aspect_deg[i, j] - theta_deg))
        max_err_slope = max(max_err_slope, err_slope)
        max_err_aspect = max(max_err_aspect, err_aspect)
    print(f'  max slope error over sweep: {max_err_slope:.2e} deg')
    print(f'  max aspect error over sweep: {max_err_aspect:.2e} deg')
    assert max_err_slope < tol, f'SLOPE VALIDATION FAILED: max error {max_err_slope}'
    assert max_err_aspect < tol, f'ASPECT VALIDATION FAILED: max error {max_err_aspect}'
    print('  PASSED')

    # --- Slope magnitude sweep at fixed aspect (North) ---
    print('\n[2/4] Tilted-plane slope magnitude sweep (5-75 deg), fixed aspect=North')
    max_err = 0.0
    for true_slope_deg in [5, 15, 30, 45, 60, 75]:
        tan_s = np.tan(np.radians(true_slope_deg))
        z = tan_s * Y
        _, _, slope_deg, _ = horn_slope_aspect(z, cellsize)
        max_err = max(max_err, abs(slope_deg[i, j] - true_slope_deg))
    print(f'  max slope error over magnitude sweep: {max_err:.2e} deg')
    assert max_err < tol, f'SLOPE MAGNITUDE VALIDATION FAILED: max error {max_err}'
    print('  PASSED')

    # --- Profile curvature: synthetic paraboloids with known analytic curvature ---
    # z = a*(x^2+y^2) is a bowl (valley, upwardly concave); z = -a*(x^2+y^2)
    # is a dome (hill, upwardly convex). For an isotropic paraboloid the true
    # (analytic) curvature magnitude in any direction, including the
    # steepest-slope direction, is exactly 2a.
    print('\n[3/4] Synthetic paraboloid profile-curvature sign/magnitude validation')
    a = 0.02
    test_pts = [(cy + 5, cx), (cy - 5, cx), (cy, cx + 5), (cy, cx - 5), (cy + 7, cx + 7)]
    for label, z_formula, expected_sign in [
        ('bowl/valley (upwardly CONCAVE)', a * (X**2 + Y**2), -1),
        ('dome/hill (upwardly CONVEX)', -a * (X**2 + Y**2), +1),
    ]:
        profc = profile_curvature(z_formula, cellsize)
        vals = np.array([profc[pi, pj] for pi, pj in test_pts])
        analytic_magnitude = 2 * a
        print(f'  {label}: profc = {vals[0]:.6f} (analytic magnitude = {analytic_magnitude:.6f}, '
              f'expected sign = {expected_sign:+d})')
        assert np.all(np.sign(vals) == expected_sign), f'CURVATURE SIGN VALIDATION FAILED for {label}: {vals}'
        assert np.allclose(np.abs(vals), analytic_magnitude, atol=tol), \
            f'CURVATURE MAGNITUDE VALIDATION FAILED for {label}: {vals} vs {analytic_magnitude}'
    print('  PASSED')

    # --- Degenerate cases: flat plane (0 everywhere) and tilted plane (0 curvature) ---
    print('\n[4/4] Degenerate-surface curvature checks (flat plane, tilted plane -> both exactly 0)')
    z_flat = np.full((n, n), 100.0)
    profc_flat = profile_curvature(z_flat, cellsize)
    max_flat = np.abs(profc_flat).max()
    z_tilt = 0.3 * Y
    profc_tilt = profile_curvature(z_tilt, cellsize)
    max_tilt = np.abs(profc_tilt[3:-3, 3:-3]).max()  # avoid edge-mode artifacts near the array border
    print(f'  flat plane max |profc|: {max_flat:.2e}')
    print(f'  tilted plane max |profc| (interior): {max_tilt:.2e}')
    assert max_flat < tol, f'FLAT-PLANE VALIDATION FAILED: {max_flat}'
    assert max_tilt < tol, f'TILTED-PLANE VALIDATION FAILED: {max_tilt}'
    print('  PASSED')

    print('\n' + '=' * 78)
    print('ALL SYNTHETIC VALIDATIONS PASSED')
    print('=' * 78 + '\n')


# =============================================================================
# Real data: Washington DEM
# =============================================================================
def run_real_data():
    print('=' * 78)
    print('REAL-DATA DERIVATION: Washington DEM')
    print('=' * 78)
    with rasterio.open(DEM_PATH) as src:
        assert src.crs.to_epsg() == 32610, f'GATE 6 CHECK FAILED: expected EPSG:32610, got {src.crs}'
        assert src.res[0] == src.res[1], f'non-square pixels: {src.res}'
        cellsize = src.res[0]
        print(f'CRS: {src.crs}  |  resolution: {cellsize} m  |  shape: {src.shape}')

        z_masked = src.read(1, masked=True).astype(np.float64)
        z = z_masked.filled(np.nan)
        n_valid = np.isfinite(z).sum()
        n_total = z.size
        print(f'valid (non-nodata) cells: {n_valid:,} / {n_total:,} ({100 * n_valid / n_total:.2f}%)')

        # Gate-6-style plausibility check: DEM footprint centroid should fall
        # within the Washington third-region bounding box (WGS84). NaN-safe
        # arithmetic downstream (convolve + numpy ufuncs) means nodata cells
        # correctly propagate to NaN in the derivatives without special-casing
        # (verified empirically: scipy.ndimage.convolve only produces NaN
        # output where a NONZERO kernel weight touches a NaN input cell,
        # which is exactly the mathematically correct behavior).
        cx_m = (src.bounds.left + src.bounds.right) / 2
        cy_m = (src.bounds.bottom + src.bounds.top) / 2
        lon_c, lat_c = warp_transform(src.crs, 'EPSG:4326', [cx_m], [cy_m])
        lon_c, lat_c = lon_c[0], lat_c[0]
        in_bbox = (WA_LAT_RANGE[0] <= lat_c <= WA_LAT_RANGE[1]) and (WA_LON_RANGE[0] <= lon_c <= WA_LON_RANGE[1])
        print(f'DEM footprint centroid: lat={lat_c:.4f}, lon={lon_c:.4f}  (within WA bbox: {in_bbox})')
        if not in_bbox:
            raise SystemExit('GATE 6 CHECK FAILED in dem_derivatives.py -- centroid outside expected '
                              'Washington bounding box. STOPPING -- do not trust derivative output.')

        profile = src.profile.copy()

    _, _, slope_deg, aspect_deg = horn_slope_aspect(z, cellsize)
    profc = profile_curvature(z, cellsize)
    aspect_rad = np.radians(aspect_deg)
    northness = np.cos(aspect_rad)
    eastness = np.sin(aspect_rad)

    def stats(name, arr):
        valid = arr[np.isfinite(arr)]
        print(f'  {name:12s}  min={valid.min():10.4f}  max={valid.max():10.4f}  '
              f'mean={valid.mean():10.4f}  std={valid.std():10.4f}  (n={valid.size:,})')

    print('\n--- Descriptive statistics (real Washington DEM derivatives) ---')
    stats('slope_deg', slope_deg)
    stats('aspect_deg', aspect_deg)
    stats('profile_curv', profc)
    stats('northness', northness)
    stats('eastness', eastness)

    # Geomorphic plausibility sanity check (North Cascades foothills terrain):
    # comparable steep temperate mountainous terrain typically shows mean
    # slope roughly 5-40 deg with a long tail toward cliffs/rock faces. A
    # mean near 0 or an implausible ceiling would indicate a units or
    # reprojection error slipping through despite Gate 6.
    valid_slope = slope_deg[np.isfinite(slope_deg)]
    plausible = 5.0 < valid_slope.mean() < 40.0
    print(f'\nSANITY CHECK: mean slope {valid_slope.mean():.2f} deg in plausible range (5-40 deg) '
          f'for North Cascades foothills terrain? {plausible}')
    if not plausible:
        raise SystemExit('SANITY CHECK FAILED -- slope range implausible for this terrain, '
                          'likely a units/reprojection error. STOPPING.')
    print('SANITY CHECK PASSED.')

    # Persist Stage-1 derivative rasters for build_thirdregion_dataset.py to sample.
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    profile.update(count=4, dtype='float64', nodata=np.nan)
    with rasterio.open(OUT_PATH, 'w', **profile) as dst:
        dst.write(slope_deg, 1)
        dst.write(profc, 2)
        dst.write(northness, 3)
        dst.write(eastness, 4)
        dst.set_band_description(1, 'slope_deg')
        dst.set_band_description(2, 'profile_curvature')
        dst.set_band_description(3, 'northness')
        dst.set_band_description(4, 'eastness')
    print(f'\nSaved 4-band derivative raster -> {OUT_PATH}')
    print('  band 1: slope (degrees)')
    print('  band 2: profile curvature (1/m; + = upwardly convex, - = upwardly concave)')
    print('  band 3: northness = cos(aspect)')
    print('  band 4: eastness  = sin(aspect)')


if __name__ == '__main__':
    run_synthetic_validation()
    run_real_data()
