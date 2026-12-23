"""
Revision-1 WP3a spatial part (R3.6): spatial block bootstrap for slope-tercile and pooled coverage,
Indonesia AND Washington (Washington coordinates recovered by scripts/rev1_coordinates.py), under
the per-region and hybrid harmonization schemes. Blocks: 12 km x 12 km UTM grid (the paper's
Indonesia choice, applied unchanged to Washington); 10,000 resamples of blocks with replacement.
Also: block-bootstrap CI for the Washington-minus-Indonesia low-slope difference.
Output: results/rev1_wp3a_block_bootstrap.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, conformal_qhat, proba_true, ALPHAS

assert_baseline()
BLOCK_M = 12000
N_BOOT = 10000
coords = pd.read_csv('data/rev1/point_coordinates.csv')


def block_ids(ds_name, ids):
    reg = 'Indonesia' if ds_name == 'Indonesia' else 'USA-WA'
    c = coords[coords.region == reg].set_index('id').loc[ids]
    return (np.floor(c['x'].values / BLOCK_M).astype(int) * 100000 +
            np.floor(c['y'].values / BLOCK_M).astype(int))


def block_boot(cov, blocks, rng):
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    sums = np.array([cov[idx[b]].sum() for b in ub])
    ns = np.array([len(idx[b]) for b in ub])
    draws = rng.integers(0, len(ub), size=(N_BOOT, len(ub)))
    return sums[draws].sum(1) / ns[draws].sum(1), len(ub)


rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    mond, cov, bins = mondrian(run)
    blk = {ds: block_ids(ds, run['sets'][ds]['df']['id'].values) for ds in ('Indonesia', 'Washington')}
    for alpha in ALPHAS:
        nom = 1 - alpha
        pct = int(round(nom * 100))
        q = conformal_qhat(run['scores_cal'], alpha)
        boots = {}
        for ds in ('Indonesia', 'Washington'):
            s = run['sets'][ds]
            groups = {'pooled': (proba_true(s['proba'], s['y']) >= 1 - q, np.ones(len(s['y']), bool))}
            for b in ('low', 'mid', 'high'):
                groups[f'tercile {b}'] = (cov[(ds, pct)], bins[ds] == b)
            for g, (c, m) in groups.items():
                rng = np.random.default_rng(42)
                bt, nb = block_boot(c[m].astype(float), blk[ds][m], rng)
                if g == 'tercile low':
                    boots[ds] = bt
                rows.append(dict(scheme=scheme, nominal=nom, dataset=ds, group=g, n=int(m.sum()),
                                 n_blocks=nb, coverage=c[m].mean(),
                                 block_ci_lo=np.percentile(bt, 2.5), block_ci_hi=np.percentile(bt, 97.5),
                                 block_onesided_upper95=np.percentile(bt, 95),
                                 nominal_excluded=np.percentile(bt, 97.5) < nom))
        d = boots['Washington'] - boots['Indonesia']
        rows.append(dict(scheme=scheme, nominal=nom, dataset='Washington - Indonesia', group='tercile low',
                         coverage=None, block_ci_lo=np.percentile(d, 2.5), block_ci_hi=np.percentile(d, 97.5)))

out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp3a_block_bootstrap.csv', index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
