"""
Task E: quantify Italy's true-absence characterization.

Italy's presence1=0 slope units are genuine observed absence (confirmed
directly from Alvioli et al. 2024's own text: slope units containing zero
mapped IFFI landslide points), unlike Indonesia/Washington's synthetically
sampled pseudo-absence. This characterizes WHAT KIND of absence it actually
is spatially: a negative unit immediately adjacent to a positive unit looks
more like "true local absence amid active terrain" (comparable in spirit,
despite the different generation mechanism, to Indonesia/Washington's
unbuffered pseudo-absence, which can also land immediately next to a
mapped landslide); a negative unit far from any mapped landslide is a
cleaner, more different notion of absence. This is a characterization, not
a result with a predetermined "right" answer.

Method: for each presence1=0 (negative) slope unit, check (a) whether it
directly TOUCHES (shares a boundary with) at least one presence1=1
(positive) slope unit -- exact polygon adjacency, no distance threshold
needed since slope units already tile the landscape contiguously -- and (b)
if not touching, the distance to the nearest positive unit, for a
continuous view beyond the binary adjacency question. Uses the gpkg's own
native CRS (an unnamed Transverse Mercator, confirmed metric via the Gate 6
centroid smoke-test already run for this dataset), so distances are in
meters without needing reprojection.
"""

import numpy as np
import pandas as pd
import geopandas as gpd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

italy = gpd.read_file('data/italy/gpkg/input_data_gpkg/su_benchmark_final.gpkg',
                       columns=['id', 'presence1'])
print(f'Italy slope units: n={len(italy)}, CRS={italy.crs}')

positive = italy[italy['presence1'] == 1].reset_index(drop=True)
negative = italy[italy['presence1'] == 0].reset_index(drop=True)
print(f'Positive (presence1=1): n={len(positive)}')
print(f'Negative (presence1=0): n={len(negative)}')
print()

# ---------------------------------------------------------------------------
# 1. Direct adjacency: does each negative unit TOUCH >=1 positive unit?
# ---------------------------------------------------------------------------
positive_union = positive.geometry.union_all()
negative['touches_positive'] = negative.geometry.apply(lambda g: g.touches(positive_union) or g.intersects(positive_union))

n_adjacent = negative['touches_positive'].sum()
n_distant = len(negative) - n_adjacent
print('=== ADJACENCY CHECK: does each negative slope unit border a positive one? ===')
print(f'Adjacent to >=1 positive unit (touches/intersects): {n_adjacent} ({100*n_adjacent/len(negative):.1f}%)')
print(f'Not adjacent to any positive unit: {n_distant} ({100*n_distant/len(negative):.1f}%)')
print()

# ---------------------------------------------------------------------------
# 2. For non-adjacent negatives, distance to the nearest positive unit
#    (continuous complement to the binary adjacency check).
# ---------------------------------------------------------------------------
non_adjacent = negative[~negative['touches_positive']].reset_index(drop=True)
if len(non_adjacent) > 0:
    nearest = gpd.sjoin_nearest(non_adjacent[['id', 'geometry']], positive[['id', 'geometry']],
                                 distance_col='dist_to_nearest_positive_m', lsuffix='neg', rsuffix='pos')
    # sjoin_nearest can return multiple equidistant matches per row; keep the first
    nearest = nearest.groupby('id_neg', as_index=False).first()
    dist_stats = nearest['dist_to_nearest_positive_m'].describe()
    print('=== DISTANCE TO NEAREST POSITIVE UNIT, for non-adjacent negatives (meters) ===')
    print(dist_stats.to_string())
    print()
    print(f'Median distance: {nearest["dist_to_nearest_positive_m"].median():.1f} m')
    print(f'% of non-adjacent negatives within 500m of a positive unit: '
          f'{100*(nearest["dist_to_nearest_positive_m"] <= 500).mean():.1f}%')
    print(f'% of non-adjacent negatives within 1000m of a positive unit: '
          f'{100*(nearest["dist_to_nearest_positive_m"] <= 1000).mean():.1f}%')
else:
    dist_stats = pd.Series(dtype=float)
    print('All negative units are adjacent to a positive unit -- no non-adjacent subset to measure distance for.')
print()

# ---------------------------------------------------------------------------
# 3. Save + plain-language characterization
# ---------------------------------------------------------------------------
summary = pd.DataFrame([{
    'n_negative_total': len(negative),
    'n_adjacent_to_positive': int(n_adjacent),
    'pct_adjacent_to_positive': 100 * n_adjacent / len(negative),
    'n_not_adjacent': int(n_distant),
    'pct_not_adjacent': 100 * n_distant / len(negative),
    'median_distance_m_if_not_adjacent': nearest['dist_to_nearest_positive_m'].median() if len(non_adjacent) > 0 else np.nan,
    'pct_not_adjacent_within_500m': 100 * (nearest['dist_to_nearest_positive_m'] <= 500).mean() if len(non_adjacent) > 0 else np.nan,
    'pct_not_adjacent_within_1000m': 100 * (nearest['dist_to_nearest_positive_m'] <= 1000).mean() if len(non_adjacent) > 0 else np.nan,
}])
summary.to_csv('results/italy_absence_spatial_characterization.csv', index=False)
print('=== SUMMARY ===')
print(summary.to_string(index=False))
print()
print('Saved -> results/italy_absence_spatial_characterization.csv')

print()
print('=== CHARACTERIZATION (reporting whichever pattern actually holds) ===')
if n_adjacent / len(negative) > 0.5:
    print(f"Majority ({100*n_adjacent/len(negative):.1f}%) of Italy's negative slope units directly border a "
          f"positive unit. This is 'true local absence amid active terrain' -- comparable in SPATIAL character "
          f"to Indonesia/Washington's unbuffered pseudo-absence (which can also land immediately next to a "
          f"mapped landslide), despite the different generation mechanism (real inventory vs. synthetic "
          f"sampling). The three regions' negative classes are spatially more similar than the "
          f"real-vs-pseudo-absence distinction alone would suggest.")
else:
    print(f"Majority ({100*n_distant/len(negative):.1f}%) of Italy's negative slope units are NOT adjacent to "
          f"any positive unit. This is a cleaner, more different notion of absence than Indonesia/Washington's "
          f"unbuffered pseudo-absence -- Italy's negatives are more spatially separated from known landslide "
          f"terrain, not just definitionally different (real inventory vs. synthetic sampling) but "
          f"spatially different too.")
