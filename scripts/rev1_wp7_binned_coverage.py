"""
Revision-1 round 3 (pre-registration deviation 7c, 7d): binned empirical landslide-class coverage along slope
(slope-Mondrian LAC thresholds, as Figure 7) with counts and Clopper-Pearson 95 % intervals, and Clopper-Pearson
intervals for the headline low-slope landslide coverages.
Bin edges include the two Mondrian cutpoints, so no bin straddles a threshold jump.
Gate: the low-slope tercile landslide coverage equals Table 4 / Section 4.2 (Indonesia per-region 0.050/0.100,
Washington source-unit 0.461/0.620).
Outputs: results/rev1_wp7_binned_coverage.csv, results/rev1_wp7_headline_cp.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, tercile_cutpoints

assert_baseline()


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


rows, head = [], []
for sch, reg in (('per_region', 'Indonesia'), ('hybrid', 'Washington'), ('per_region', 'Washington'), ('hybrid', 'Indonesia')):
    run = run_scheme(sch)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    mond, cov, bins = mondrian(run, datasets=(reg,))
    slope = np.asarray(run['sets'][reg]['slope'])
    y = np.asarray(run['sets'][reg]['y'])
    edges = [0, 3.5, c1, c2, 15, 20, 30, max(slope.max(), 30) + 1e-9]
    for pct in (90, 95):
        c = cov[(reg, pct)].astype(float)
        for a, b in zip(edges[:-1], edges[1:]):
            m = (slope > a if a > 0 else slope >= a) & (slope <= b) & (y == 1)
            k, n = int(c[m].sum()), int(m.sum())
            lo, hi = cp(k, n) if n else (np.nan, np.nan)
            rows.append(dict(scheme=sch, region=reg, nominal=pct / 100, cls='landslide', bin_lo=a, bin_hi=b,
                             slope_mean=slope[m].mean() if n else np.nan, n=n, covered=k,
                             coverage=k / n if n else np.nan, cp_lo=lo, cp_hi=hi))
        m = (bins[reg] == 'low') & (y == 1)
        k, n = int(c[m].sum()), int(m.sum())
        lo, hi = cp(k, n)
        head.append(dict(scheme=sch, region=reg, nominal=pct / 100, group='low-slope landslides', covered=k, n=n,
                         coverage=k / n, cp_lo=lo, cp_hi=hi))
H = pd.DataFrame(head)
g = {(r.scheme, r.region, r.nominal): round(r.coverage, 3) for r in H.itertuples()}
assert g[('per_region', 'Indonesia', 0.9)] == 0.05 and g[('per_region', 'Indonesia', 0.95)] == 0.1, g
assert g[('hybrid', 'Washington', 0.9)] == 0.461 and g[('hybrid', 'Washington', 0.95)] == 0.62, g
pd.DataFrame(rows).to_csv('results/rev1_wp7_binned_coverage.csv', index=False)
H.to_csv('results/rev1_wp7_headline_cp.csv', index=False)
pd.set_option('display.width', 220)
print(H.round(3).to_string(index=False))
B = pd.DataFrame(rows)
print(B[np.isclose(B.nominal, 0.95)].round(3).to_string(index=False))
