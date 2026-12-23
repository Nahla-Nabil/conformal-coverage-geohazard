"""
Consolidates every cross-regional heterogeneity fact established across this
project (Gate 3 notes, code comments, verified citations) into one table,
ready to convert to a LaTeX table for the manuscript's Methods/Limitations
section. Every cell states what was actually verified and where, per this
project's citation policy -- not paraphrased from memory.

Two facts checked freshly for this table (not previously recorded anywhere):
1. Italy's temporal dating characteristic: checked the actual Alvioli et al.
   2024 preprint text (Data Availability + dataset description sections) and
   the su_benchmark_final.gpkg's own columns. IFFI (the source inventory) is
   a cumulative, multi-institutional compilation (collated by ISPRA, Trigila
   et al. 2010) with no per-record date field in the benchmark attribute
   table -- landslide presence reflects historical occurrence, not a single
   dated event and not a per-record year the way Washington's Date_Min is.
2. Italy's "absence" class nature: the same preprint text states presence1's
   zero class is slope units containing NO mapped IFFI landslide points at
   all -- i.e. REAL, OBSERVED absence from an actual inventory, not a
   synthetically-sampled pseudo-absence the way Indonesia's and Washington's
   negative class is generated. This is a genuine third category for the
   "pseudo-absence method" row, not a variant of buffered/unbuffered.

Italy's dataset license: checked both the paper's own Data Availability
section (extracted from the actual PDF text, not summarized) and the
repository page it points to (geomorphology.irpi.cnr.it/tools/slope-units).
Neither states an explicit license. Recorded as unconfirmed, consistent with
CLAUDE.md's existing caution -- not assumed "CC" generically.
"""

import pandas as pd

rows = [
    {
        'attribute': 'Spatial support type',
        'Italy': 'Polygon-averaged (slope units; each value is a unit-wide average)',
        'Indonesia': 'Point-sampled (raster value at point location)',
        'Washington': 'Point-sampled (raster value at point location)',
    },
    {
        'attribute': 'Presence-geometry availability',
        'Italy': 'Real polygons -- the slope units themselves are the geometry',
        'Indonesia': 'Real polygons, digitized then centroided (landslide_pacitan.gpkg -> ls_center.gpkg)',
        'Washington': 'USGS pre-computed centroids only; no polygon footprint fetched (national GeoPackage/Shapefile is 1.39GB/639MB whole-US, no per-state subset, not pursued)',
    },
    {
        'attribute': 'Temporal dating precision',
        'Italy': 'Cumulative multi-institutional inventory (IFFI, collated by ISPRA; Trigila et al. 2010); no per-record event date in the benchmark attribute table -- reflects historical occurrence, not one dated event',
        'Indonesia': 'Single dated event: Tropical Cyclone Cempaka, 27-29 Nov 2017 (tight, uniform dating)',
        'Washington': 'Heterogeneous/sparse: 3.9% of scoped presence records (476/12,200) carry a genuine specific Date_Min (1948-2021, median 2009); 96.1% undated. National compilation\'s categorical Age field ("Pre-Historic (>150yrs)"/"Historic (<150yrs)") is NOT populated for this subset -- simply null, not bucketed',
    },
    {
        'attribute': 'Pseudo-absence method',
        'Italy': 'N/A -- absence is REAL/OBSERVED (slope units with zero mapped IFFI points), not synthetically sampled',
        'Indonesia': 'Unbuffered random points (Samodra et al. 2024\'s own documented method, verified via PMC11648094: no minimum exclusion distance from landslide polygons is stated anywhere in that paper)',
        'Washington': 'Unbuffered random points, matching Indonesia\'s documented method; exclusion is per-raster-cell only (presence is centroid-only, no polygon to buffer around)',
    },
    {
        'attribute': 'Curvature statistic type and raw scale (std)',
        'Italy': 'Total curvature, slope-unit-averaged; std = 0.000190',
        'Indonesia': 'Profile curvature, point-sampled; std = 0.004109 (~21.6x Italy\'s std)',
        'Washington': 'Profile curvature, point-sampled; std = 0.015032 (~79.1x Italy\'s std, ~3.7x Indonesia\'s std -- same order of magnitude as Indonesia)',
    },
    {
        'attribute': 'Sample size (presence / absence / total)',
        'Italy': '3,594 / 3,766 / 7,360 (natural class balance from the real inventory)',
        'Indonesia': '743 / 743 / 1,486 (1:1 balanced by design)',
        'Washington': '12,190 / 12,190 / 24,380 (1:1 balanced by design)',
    },
    {
        'attribute': 'Data source and license',
        'Italy': 'Alvioli et al. 2024, Earth-Science Reviews 258:104927 (subset of Alvioli et al. 2020 slope-unit map). License NOT STATED anywhere checked (paper\'s Data Availability section and the repository page geomorphology.irpi.cnr.it/tools/slope-units both lack an explicit license/rights statement) -- unconfirmed, do not assume CC',
        'Indonesia': 'Samodra et al. 2024, Data in Brief 57:111155, Mendeley DOI 10.17632/vrtx3w6mjd.1. License: CC BY 4.0 (confirmed in data/indonesia/mendeley_api.json)',
        'Washington': 'Belair, Mirus, Luna & Jones 2025, USGS data release, DOI 10.5066/P14AJF8I (Bulletin 82 WA WGS LiDAR subset). License: CC0 1.0 Universal, confirmed via USGS ScienceBase item metadata (rights field) -- not the README (no license text) or ancillary table (no per-source license field); absence of a per-source carve-out is absence of evidence, not confirmed absence',
    },
]

table = pd.DataFrame(rows)
table.to_csv('results/cross_regional_heterogeneity_table.csv', index=False)

pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', 250)
print(table.to_string(index=False))
print()
print('Saved -> results/cross_regional_heterogeneity_table.csv')
