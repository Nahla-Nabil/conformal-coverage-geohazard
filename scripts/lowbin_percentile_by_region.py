"""
Task 2 (verification request, 2026-08-26): where does the 7.08-degree
low-slope cutpoint sit within EACH region's OWN full slope distribution,
independent of the Italy-derived tercile framing?

The cutpoint (c1 = 7.0788...) is derived from the Italy CALIBRATION subset
only (n=1,104) and is, by construction, close to its 33rd percentile in that
subset. This script asks a different question: for each region's FULL
dataset (Italy: all 7,360 slope-unit polygons, not just the 1,104-point
calibration subset used to derive the cutpoint; Indonesia and Washington:
their full OOD evaluation sets, n=1,486 and n=24,380 -- there is no
separate cal/test split for either), what fraction of points fall at or
below 7.079 deg?

Goal: test whether Indonesia's low-slope bin sits in a sparse tail of its
OWN distribution (a compositional/statistical-power explanation) while
Washington's low-slope bin sits in a well-populated part of ITS OWN
distribution -- distinct from, and not previously tested against, the
"shift-specific coverage failure" explanation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
C1 = 7.078829922199999  # reconstructed to full float precision, see washington_mondrian_efficiency.py

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df = pd.read_csv('data/combined_common4_predictors_3region.csv')

# Sanity-check: reconstruct c1 from the Italy calibration set to confirm the
# hardcoded constant above is exactly right, not eyeballed from a rounded value.
italy_full = df[df['region'] == 'Italy'].reset_index(drop=True)
ita_train, ita_rem = train_test_split(
    italy_full, test_size=0.30, stratify=italy_full['target'], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem['target'], random_state=RANDOM_STATE
)
c1_check, _ = np.quantile(ita_cal['slope'].values, [1 / 3, 2 / 3])
assert abs(c1_check - C1) < 1e-9, f'C1 constant mismatch: hardcoded {C1} vs reconstructed {c1_check}'
print(f'Cutpoint confirmed: c1 = {C1} (reconstructed fresh from Italy calibration set, matches hardcoded constant)')
print()

region_map = {'Italy': 'Italy', 'Indonesia': 'Indonesia', 'USA-WA': 'Washington'}

rows = []
for raw_region, label in region_map.items():
    sub = df[df['region'] == raw_region]
    n_total = len(sub)
    n_below = int((sub['slope'] <= C1).sum())
    pct_below = 100 * n_below / n_total
    rows.append({
        'region': label,
        'pct_of_region_below_c1': pct_below,
        'n_below_c1': n_below,
        'n_total': n_total,
    })

out = pd.DataFrame(rows)
print('=== % OF EACH REGION\'S OWN FULL SLOPE DISTRIBUTION BELOW c1=7.079 deg ===')
print('(Italy uses the full region dataset, n=7,360 -- NOT just the 1,104-point '
      'calibration subset the cutpoint was derived from -- for a fair "own '
      'distribution" comparison against Indonesia/Washington, which have no '
      'separate cal/test split.)')
print(out.to_string(index=False))
print()

out.to_csv('results/lowbin_percentile_by_region.csv', index=False)
print('Saved -> results/lowbin_percentile_by_region.csv')

# Also report Italy's calibration-subset-only figure for reference/context,
# since that's the subset the tercile framing is actually built from
# (expected ~33.3% by construction of the tercile split).
n_cal = len(ita_cal)
n_cal_below = int((ita_cal['slope'].values <= C1).sum())
print()
print(f'For reference (not part of the region-comparison table above): within Italy\'s '
      f'CALIBRATION SUBSET ONLY (n={n_cal}), {n_cal_below}/{n_cal} = '
      f'{100*n_cal_below/n_cal:.2f}% fall at/below c1 (expected ~33.3% by tercile construction).')
