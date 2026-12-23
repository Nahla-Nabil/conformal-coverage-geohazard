"""
Revision-1: class-conditional coverage in fixed-threshold slope strata (5/10/15/20 deg), both harmonization
schemes, both target regions. Source of the 15-20 deg numbers in Section 4.3.
Output: results/rev1_fixed_strata_classcond.csv
"""
import sys
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian

assert_baseline()
LABELS = {'b0': '<5', 'b1': '5-10', 'b2': '10-15', 'b3': '15-20', 'b4': '>20'}
rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    mond, cov, bins = mondrian(run, cutpoints=[5, 10, 15, 20])
    for ds in ('Indonesia', 'Washington'):
        y = run['sets'][ds]['y']
        for pct in (90, 95):
            for b, lab in LABELS.items():
                m = bins[ds] == b
                c = cov[(ds, pct)]
                rows.append(dict(scheme=scheme, region=ds, nominal=pct / 100, stratum_deg=lab, n=int(m.sum()),
                                 coverage=c[m].mean(), coverage_landslide=c[m & (y == 1)].mean(),
                                 coverage_nonlandslide=c[m & (y == 0)].mean()))
out = pd.DataFrame(rows)
out.to_csv('results/rev1_fixed_strata_classcond.csv', index=False)
print(out[out.stratum_deg == '15-20'].round(3).to_string(index=False))
