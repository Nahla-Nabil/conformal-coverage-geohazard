"""
Revision-1: multi-seed check under BOTH harmonization schemes + pre-registered crossed bootstrap.

Seeds 0-19 and 42 (as scripts/split_seed_sensitivity.py: the seed drives both Italy splits and the
RandomForest random_state; tercile cutpoints recomputed from each seed's Italy calibration set).
Gate: per-region seed-42 and the per-seed per-region low-slope Indonesia coverage must reproduce
results/split_seed_sensitivity.csv.
Crossed bootstrap (pre-registered, revision/preregistration.md "Added uncertainty analysis"): each replicate
resamples seeds with replacement AND target points with replacement (one point resample per replicate,
applied to every sampled seed), then averages low-slope coverage; 2,000 replicates.
Outputs: results/rev1_multiseed_both_schemes.csv, results/rev1_crossed_bootstrap.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, default_model

assert_baseline()
SEEDS = list(range(20)) + [42]
per_seed, store = [], {}
for scheme in ('per_region', 'hybrid'):
    for seed in SEEDS:
        run = run_scheme(scheme, model=default_model(random_state=seed), split_seed=seed)
        mond, cov, bins = mondrian(run, in_memory=True)  # Table 10 convention (see revision/notes.md N6)
        for ds in ('Indonesia', 'Washington'):
            low = bins[ds] == 'low'
            y = run['sets'][ds]['y']
            for pct in (90, 95):
                c = cov[(ds, pct)]
                store[(scheme, ds, pct, seed)] = (c, low, y)
                per_seed.append(dict(scheme=scheme, seed=seed, region=ds, nominal=pct / 100,
                                     low_n=int(low.sum()), low_cov=c[low].mean(),
                                     low_cov_landslide=c[low & (y == 1)].mean()))
    print(f'{scheme}: 21 seeds done')
P = pd.DataFrame(per_seed)

# gate against the committed per-region multi-seed results
ref = pd.read_csv('results/split_seed_sensitivity.csv')
mine = P[(P.scheme == 'per_region') & (P.region == 'Indonesia')][['seed', 'nominal', 'low_cov']]
mine_w = P[(P.scheme == 'per_region') & (P.region == 'Washington')][['seed', 'nominal', 'low_cov']]
m = ref.merge(mine, on=['seed', 'nominal']).merge(mine_w, on=['seed', 'nominal'], suffixes=('', '_wa'))
assert len(m) == 42, len(m)
d = max((m.low_slope_coverage - m.low_cov).abs().max(), (m.washington_low_slope_coverage - m.low_cov_wa).abs().max())
print(f'per-region low-slope (Indonesia and Washington) vs committed multi-seed: max diff {d:.2e}')
assert d < 1e-9, 'multi-seed regression failed'
P.to_csv('results/rev1_multiseed_both_schemes.csv', index=False)

rows = []
rng = np.random.default_rng(42)
for scheme in ('per_region', 'hybrid'):
    for ds in ('Indonesia', 'Washington'):
        for pct in (90, 95):
            n_pts = len(store[(scheme, ds, pct, 42)][0])
            reps, reps_ls = [], []
            for _ in range(2000):
                ss = rng.choice(SEEDS, size=len(SEEDS), replace=True)
                pts = rng.integers(0, n_pts, n_pts)
                num = den = num_l = den_l = 0
                for sd in ss:
                    c, low, y = store[(scheme, ds, pct, sd)]
                    m = low[pts]
                    num += c[pts][m].sum(); den += m.sum()
                    ml = m & (y[pts] == 1)
                    num_l += c[pts][ml].sum(); den_l += ml.sum()
                reps.append(num / den); reps_ls.append(num_l / den_l)
            sub = P[(P.scheme == scheme) & (P.region == ds) & np.isclose(P.nominal, pct / 100)]
            rows.append(dict(scheme=scheme, region=ds, nominal=pct / 100,
                             seed_mean=sub.low_cov.mean(), seed_sd=sub.low_cov.std(),
                             seed_min=sub.low_cov.min(), seed_max=sub.low_cov.max(),
                             seeds_ci_below_nominal=None,
                             crossed_ci_lo=np.percentile(reps, 2.5), crossed_ci_hi=np.percentile(reps, 97.5),
                             landslide_seed_mean=sub.low_cov_landslide.mean(),
                             landslide_crossed_ci_lo=np.percentile(reps_ls, 2.5),
                             landslide_crossed_ci_hi=np.percentile(reps_ls, 97.5)))
C = pd.DataFrame(rows).drop(columns='seeds_ci_below_nominal')
C.to_csv('results/rev1_crossed_bootstrap.csv', index=False)
pd.set_option('display.width', 220)
print(C.round(3).to_string(index=False))
