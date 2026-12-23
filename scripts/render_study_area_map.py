"""
Study-area map, three panels (Italy, Indonesia, Washington), now rendered as
genuine cartographic maps rather than lat/lon scatter-on-a-grid: each panel
sits on a real topographic basemap (Esri World Topo Map, fetched live via
contextily), with a proper scale bar and north arrow -- standard elements
for a geography-journal study-area figure.

This is a deliberate reversal of the earlier "no basemap tiles, kept
dependency-free" design choice (see git history): the earlier choice traded
visual/cartographic strength for zero network dependency at render time.
Per explicit instruction this session, that trade is now made the other way
-- this script requires internet access to fetch basemap tiles when run,
and is no longer dependency-free. The rendered PNG itself has no further
runtime dependency once saved.

Each panel is plotted and reprojected in its own local UTM zone (not a
shared Web Mercator), so that the scale bar (matplotlib-scalebar, dx=1m)
is a true, undistorted metric scale for that panel, not a Web-Mercator
approximation that would be wrong away from the equator:
  Italy      -> EPSG:32632 (UTM 32N, Umbria)
  Indonesia  -> EPSG:32749 (UTM 49S, East Java)
  Washington -> EPSG:32610 (UTM 10N, matches the DEM reprojection CRS
                already used in dem_derivatives.py for this region)
contextily's add_basemap() reprojects/warps the fetched Web-Mercator tiles
to match each axis's own CRS.

All CRS/Gate-6 verification, data loading, and factual content (n, positive
rate, centroids, Washington's presence-only caveat) are unchanged from the
prior version of this script -- only the rendering (basemap, scale bar,
north arrow, no lat/lon tick grid) changed.

Second revision this session: the long multi-line explanatory paragraph
that used to be baked into the image itself (panel descriptions, the
Washington pseudo-absence caveat, basemap methodology) has been REMOVED
from the PNG and moved to main.tex's LaTeX \\caption for this figure instead --
matching how real published study-area figures are built (e.g. Sanger et
al. 2025-style composite figures reviewed this session): the image itself
carries only what is needed to READ the map (title, legend, scale bar,
north arrow, a one-line basemap attribution required by Esri's terms of
use), not a paragraph of methods prose. Each panel also gets a small inset
locator map (country/island/state-level context with a rectangle marking
the panel's own extent) -- the "where is this" element real study-area
figures use and the previous version lacked entirely.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import contextily as ctx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrow, Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from shapely.geometry import Point
from pyproj import Transformer

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_CLASS0 = '#5f5d57'   # class role NO_LANDSLIDE, darker neutral step for contrast on relief
COLOR_CLASS1 = '#8b4513'   # class role LANDSLIDE (fig_style)
COLOR_WASHINGTON_ACCENT = '#199e70'  # region-identity palette slot 3 (aqua, dark variant) -- title accent only

WA_LAT_RANGE = (47.75, 48.25)  # Gate 6 bbox, same as build_thirdregion_dataset.py
WA_LON_RANGE = (-122.25, -121.50)

BASEMAP_SOURCE = ctx.providers.Esri.WorldShadedRelief  # redesign 2026-10-13: label-free relief (reviewer: basemap labels illegible)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED


def north_arrow(ax, x=0.94, y=0.90, size=0.05):
    """Draw a simple north arrow at axes-fraction (x, y)."""
    ax.annotate('N', xy=(x, y), xytext=(x, y - size), xycoords='axes fraction',
                fontsize=8, fontweight='bold', color=INK_PRIMARY, ha='center', va='center',
                arrowprops=dict(arrowstyle='-|>', color=INK_PRIMARY, lw=1.0,
                                 shrinkA=0, shrinkB=2))


# Guide for Authors (Geodata and AI): 'authors should not include a location map which displays a larger area than the
# bounding box of the study area'. Locator insets are therefore switched off (self-review, 19 Oct 2026).
SHOW_LOCATOR_INSETS = False
INSET_SOURCE = ctx.providers.Esri.WorldGrayCanvas  # revision-1: CARTO tiles now return 'API KEY REQUIRED'; Esri grey canvas needs no key


def add_locator_inset(ax, extent_wgs84, context_bbox_wgs84, loc=(0.02, 0.60, 0.34, 0.34)):
    """
    Small "where is this" inset: a country/island/state-level basemap with a
    rectangle marking the main panel's own extent. extent_wgs84 and
    context_bbox_wgs84 are (minx, miny, maxx, maxy) in EPSG:4326.
    """
    inset = ax.inset_axes(loc)
    minx, miny, maxx, maxy = context_bbox_wgs84
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    x0, y0 = t.transform(minx, miny)
    x1, y1 = t.transform(maxx, maxy)
    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    ctx.add_basemap(inset, crs=3857, source=INSET_SOURCE, attribution=False, zoom='auto')

    ex0, ey0, ex1, ey1 = extent_wgs84
    rx0, ry0 = t.transform(ex0, ey0)
    rx1, ry1 = t.transform(ex1, ey1)
    pad_x, pad_y = (rx1 - rx0) * 0.15, (ry1 - ry0) * 0.15  # revision-1: near-true extent (was 3x, which covered most of Washington State)
    inset.add_patch(Rectangle((rx0 - pad_x, ry0 - pad_y), (rx1 - rx0) + 2 * pad_x, (ry1 - ry0) + 2 * pad_y,
                               facecolor='none', edgecolor='#0b0b0b', linewidth=0.9, zorder=5))
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_color(INK_PRIMARY)
        spine.set_linewidth(0.6)
    return inset


# ---------------------------------------------------------------------------
# Load (unprojected) + Gate 6 CRS verification -- unchanged from prior version
# ---------------------------------------------------------------------------
italy = gpd.read_file('data/italy/gpkg/input_data_gpkg/su_benchmark_final.gpkg',
                       columns=['id', 'presence1'])
italy_wgs84 = italy.to_crs(4326)

ls = gpd.read_file('data/indonesia/vectors/ls_center.gpkg')
non = gpd.read_file('data/indonesia/vectors/non_ls.gpkg')
ls_wgs84 = ls.to_crs(4326)
non_wgs84 = non.to_crs(4326)
ls_wgs84['target'] = 1
non_wgs84['target'] = 0
indo_wgs84 = gpd.GeoDataFrame(
    pd.concat([ls_wgs84, non_wgs84], ignore_index=True), geometry='geometry', crs=4326
)

wa_raw = pd.read_csv('data/washington/vectors/wa_region3_presence_raw.csv')
wa_wgs84 = gpd.GeoDataFrame(
    wa_raw, geometry=[Point(lon, lat) for lon, lat in zip(wa_raw['Lon_W'], wa_raw['Lat_N'])], crs=4326
)
wa_wgs84['target'] = 1  # presence points only, see module docstring

italy_centroid = italy_wgs84.geometry.union_all().centroid
indo_centroid = indo_wgs84.geometry.union_all().centroid
wa_centroid = wa_wgs84.geometry.union_all().centroid

wa_in_bbox = (WA_LAT_RANGE[0] <= wa_centroid.y <= WA_LAT_RANGE[1]) and (WA_LON_RANGE[0] <= wa_centroid.x <= WA_LON_RANGE[1])
print(f'GATE 6: Washington presence centroid lat={wa_centroid.y:.4f}, lon={wa_centroid.x:.4f} (within WA bbox: {wa_in_bbox})')
assert wa_in_bbox, 'GATE 6 CHECK FAILED -- Washington centroid outside expected bounding box. STOPPING.'

# ---------------------------------------------------------------------------
# Reproject each region to its own local UTM zone for accurate-distance plotting
# ---------------------------------------------------------------------------
italy_utm = italy_wgs84.to_crs(32632)
indo_utm = indo_wgs84.to_crs(32749)
wa_utm = wa_wgs84.to_crs(32610)

# ---------------------------------------------------------------------------
# Summary CSV (geometry-free) -- unchanged
# ---------------------------------------------------------------------------
summary = pd.DataFrame([
    {
        'region': 'Italy (Umbria)', 'n': len(italy_wgs84),
        'positive_rate': italy_wgs84['presence1'].mean(),
        'centroid_lon': italy_centroid.x, 'centroid_lat': italy_centroid.y,
        'source_citation': 'Alvioli, M., Loche, M., Jacobs et al. (2024). Earth-Science Reviews, 258, 104927.',
    },
    {
        'region': 'Indonesia (Pacitan)', 'n': len(indo_wgs84),
        'positive_rate': indo_wgs84['target'].mean(),
        'centroid_lon': indo_centroid.x, 'centroid_lat': indo_centroid.y,
        'source_citation': 'Samodra, G. et al. (2024). Data in Brief, 57, 111155. Mendeley DOI 10.17632/vrtx3w6mjd.1.',
    },
    {
        'region': 'Washington (North Cascades)', 'n': len(wa_wgs84),
        'positive_rate': wa_wgs84['target'].mean(),
        'centroid_lon': wa_centroid.x, 'centroid_lat': wa_centroid.y,
        'source_citation': 'Belair, Mirus, Luna & Jones (2025). USGS data release, DOI 10.5066/P14AJF8I (Bulletin 82 WA WGS LiDAR subset).',
    },
])
summary.to_csv('results/study_area_summary.csv', index=False)
print(summary.to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
# revision-1 (R1 minor 3): drawn at print size (full 	extwidth = 4.77 in), Italy and Indonesia on the
# top row and Washington on the bottom row, so each map is large enough to read. Washington now shows both
# classes: its pseudo-absence coordinates were recovered exactly (scripts/rev1_coordinates.py, re-running
# the seeded sampler and matching all stored feature values).
wa_all = pd.read_csv('data/rev1/point_coordinates.csv')
wa_all = wa_all[wa_all.region == 'USA-WA']
fig = plt.figure(figsize=(4.77, 5.4), facecolor=SURFACE)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.12, wspace=0.05)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, :])
axes = [axA, axB, axC]
fig.set_dpi(400)
SB = dict(box_alpha=0.7, color=INK_PRIMARY, font_properties={'size': 7.5}, length_fraction=0.3)

for cls, color in [(0, COLOR_CLASS0), (1, COLOR_CLASS1)]:
    italy_utm[italy_utm['presence1'] == cls].plot(ax=axA, color=color, edgecolor='none', linewidth=0,
                                                  alpha=0.85, zorder=3)
ctx.add_basemap(axA, crs=italy_utm.crs, source=BASEMAP_SOURCE, attribution=False, zoom='auto')
axA.set_title(f'A. Italy, Umbria ({len(italy_wgs84):,} slope units)', fontsize=8, color='#2a78d6', loc='left')
axA.add_artist(ScaleBar(1, location='lower right', **SB))
if SHOW_LOCATOR_INSETS:
    add_locator_inset(axA, tuple(italy_wgs84.total_bounds), (6.5, 36.0, 18.8, 47.3), loc=(0.02, 0.66, 0.3, 0.3))

for cls, color in [(0, COLOR_CLASS0), (1, COLOR_CLASS1)]:
    sub = indo_utm[indo_utm['target'] == cls]
    axB.scatter(sub.geometry.x, sub.geometry.y, s=2.5, color=color, alpha=0.85, linewidths=0, zorder=3)
ctx.add_basemap(axB, crs=indo_utm.crs, source=BASEMAP_SOURCE, attribution=False, zoom='auto')
axB.set_title(f'B. Indonesia, Pacitan ({len(indo_wgs84):,} points)', fontsize=8, color='#eb6834', loc='left')
axB.add_artist(ScaleBar(1, location='lower right', **SB))
axB.set_aspect('equal')
if SHOW_LOCATOR_INSETS:
    add_locator_inset(axB, tuple(indo_wgs84.total_bounds), (105.0, -9.0, 115.0, -5.5), loc=(0.02, 0.66, 0.3, 0.3))

for cls, color in [(0, COLOR_CLASS0), (1, COLOR_CLASS1)]:
    sub = wa_all[wa_all.target == cls]
    axC.scatter(sub.x, sub.y, s=0.6, color=color, alpha=0.6, linewidths=0, zorder=3)
ctx.add_basemap(axC, crs=32610, source=BASEMAP_SOURCE, attribution=False, zoom='auto')
axC.set_title(f'C. Washington, North Cascades ({len(wa_all):,} points)', fontsize=8,
              color='#1a9e72', loc='left')
axC.add_artist(ScaleBar(1, location='lower right', **SB))
axC.set_aspect('equal')
if SHOW_LOCATOR_INSETS:
    add_locator_inset(axC, tuple(wa_wgs84.total_bounds), (-124.9, 45.4, -116.9, 49.1), loc=(0.02, 0.70, 0.22, 0.27))

for ax in axes:
    north_arrow(ax, x=0.93, y=0.9, size=0.07)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
    for spine in ax.spines.values():
        spine.set_color(BASELINE)
        spine.set_linewidth(0.8)
fig.legend(handles=[Patch(facecolor=COLOR_CLASS0, label='No landslide (absence / pseudo-absence)'),
                    Patch(facecolor=COLOR_CLASS1, label='Landslide')],
           loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.06)
for t in fig.findobj(lambda o: hasattr(o, 'get_fontsize') and hasattr(o, 'set_fontsize')):
    try:
        if t.get_fontsize() < 7.5:
            t.set_fontsize(7.5)
    except Exception:
        pass
fig.savefig('results/study_area_map.png', dpi=400, facecolor=SURFACE, bbox_inches='tight')
fig.savefig('figures/fig_study_area_map.png', dpi=400, facecolor=SURFACE, bbox_inches='tight')  # the file the manuscript includes

# File-size optimization: three real basemap tile mosaics make this figure's
# raw PNG far larger (was ~3.9MB) than every other figure in the paper
# (86KB-460KB range). Re-encode as an adaptively palette-quantized PNG at the
# SAME pixel dimensions and dpi -- basemap+scatter imagery has enough
# repeated/similar color runs that 256-color quantization is visually
# indistinguishable at the print size this figure is actually viewed at
# (full \textwidth in the PDF), while cutting file size dramatically.
from PIL import Image
_img = Image.open('results/study_area_map.png')
_orig_w, _orig_h = _img.size
# The source is rendered at 400dpi x 16in = 6400px wide, but \includegraphics
# scales it to \textwidth in the PDF (~4.8in single-column review layout,
# well under that even spanning a two-column final layout) -- carrying the
# full 6400px is several times more resolution than print actually needs.
# Downscale to a width that still comfortably exceeds 400dpi at a generous
# 8in double-column-spanning print width (3200px = 400dpi @ 8in) before
# quantizing, so file size drops without any visible loss at viewing size.
# (400dpi target, up from 300dpi, for the pre-submission publication-quality
# pass -- see fig.set_dpi() comment above for why this figure gets the
# stricter combination-image minimum rather than the plain 300dpi floor.)
_target_w = min(3200, _orig_w)  # revision-1: canvas is now print-sized (~1,900 px at 400 dpi); never upsample
_scale = _target_w / _orig_w
_img = _img.resize((_target_w, round(_orig_h * _scale)), Image.LANCZOS)
_img = _img.convert('RGB').quantize(colors=256, method=Image.MEDIANCUT)
_img.save('results/study_area_map.png', optimize=True, dpi=(400, 400))

print('Saved -> results/study_area_map.png, results/study_area_summary.csv')
