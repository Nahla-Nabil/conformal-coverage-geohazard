"""
Revision-1 round 3 (pre-registration deviation 7b): low-slope recalibration with SPATIALLY BLOCKED partitions.

Same arms, k values and number of draws as scripts/rev1_wp4_recalibration_3arm.py (low-slope design), but each test
partition is built from whole 12 km blocks: blocks of the target low-slope stratum are taken in random order until the
test set holds at least 40 % of the stratum's points (Indonesia) or 3,000 points (Washington); calibration donors are
drawn only from the remaining blocks, so no calibration point shares a block with a test point.
Recorded per evaluation: coverage, landslide-class coverage, mean set size, singleton rate, test size and number of
test landslides, donor-pool size (when k equals the pool size all draws are identical, which is reported).
Both failing cases (Indonesia per-region, Washington source-unit) and the two other scheme/region cells.
Output: results/rev1_wp7_recal_blocked.csv, results/rev1_wp7_recal_blocked_summary.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, conformal_qhat, tercile_cutpoints, assign_bin, ALPHAS, csv_roundtrip

assert_baseline()
BLOCK_M = 12000
coords = pd.read_csv('data/rev1/point_coordinates.csv')


def block_ids(ds, ids):
    reg = 'Indonesia' if ds == 'Indonesia' else 'USA-WA'
    c = coords[coords.region == reg].set_index('id').loc[ids]
    return np.floor(c['x'].values / BLOCK_M).astype(int) * 100000 + np.floor(c['y'].values / BLOCK_M).astype(int)


def qhat_safe(scores, alpha):
    n = len(scores)
    if np.ceil((n + 1) * (1 - alpha)) > n:
        return 1.0
    return conformal_qhat(scores, alpha)


def metrics(p1, y, q):
    in1 = (1 - p1) <= q            # score form as in WP4 (ties must match)
    in0 = (1 - (1 - p1)) <= q
    size = in1.astype(int) + in0.astype(int)
    cov = np.where(y == 1, in1, in0)
    return dict(coverage=cov.mean(), coverage_landslide=cov[y == 1].mean() if (y == 1).any() else np.nan,
                mean_set_size=size.mean(), singleton_rate=(size == 1).mean())


rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    src_low = run['scores_cal'][assign_bin(run['cal_slope'], c1, c2) == 'low']
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        p1 = csv_roundtrip(s['proba'][:, 1])
        y = np.asarray(s['y']).astype(int)
        sc = 1 - np.where(y == 1, p1, 1 - p1)
        low_idx = np.flatnonzero(assign_bin(s['slope'], c1, c2) == 'low')
        blk = block_ids(ds, s['df']['id'].values)[low_idx]
        ublk = np.unique(blk)
        target_n = int(round(0.4 * len(low_idx))) if ds == 'Indonesia' else 3000
        for t in range(30):
            rng = np.random.default_rng(30_000 + t)
            order = rng.permutation(ublk)
            sizes = np.array([(blk == b).sum() for b in order])
            n_test_blocks = int(np.searchsorted(np.cumsum(sizes), target_n) + 1)
            test_blocks = set(order[:n_test_blocks])
            is_test = np.array([b in test_blocks for b in blk])
            test, pool = low_idx[is_test], low_idx[~is_test]
            for alpha in ALPHAS:
                nom = 1 - alpha

                def rec(arm, k, q, rep):
                    r = dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep, arm=arm, k_target=k,
                             q_hat=q, n_test=len(test), n_test_landslides=int((y[test] == 1).sum()),
                             n_pool=len(pool), n_test_blocks=n_test_blocks)
                    r.update(metrics(p1[test], y[test], q))
                    rows.append(r)
                rec('source-only', 0, conformal_qhat(src_low, alpha), 0)
                for k in (10, 20, 40, 60, 80, 100):
                    if k > len(pool):
                        continue
                    for rep in range(20):
                        cal = rng.choice(pool, size=k, replace=False)
                        rec('target-only', k, qhat_safe(sc[cal], alpha), rep)
                        rec('mixed', k, conformal_qhat(np.r_[src_low, sc[cal]], alpha), rep)
        print(f'{scheme} / {ds}: {len(ublk)} low-slope blocks')

R = pd.DataFrame(rows)
R.to_csv('results/rev1_wp7_recal_blocked.csv', index=False)
S = (R.groupby(['scheme', 'region', 'nominal', 'arm', 'k_target'])
     .agg(coverage=('coverage', 'mean'), coverage_sd=('coverage', 'std'), coverage_landslide=('coverage_landslide', 'mean'),
          mean_set_size=('mean_set_size', 'mean'), singleton_rate=('singleton_rate', 'mean'),
          n_test=('n_test', 'mean'), n_test_landslides=('n_test_landslides', 'mean'), n_pool=('n_pool', 'mean'),
          n_evals=('coverage', 'size')).reset_index())
S.to_csv('results/rev1_wp7_recal_blocked_summary.csv', index=False)
focus = ((S.scheme == 'per_region') & (S.region == 'Indonesia')) | ((S.scheme == 'hybrid') & (S.region == 'Washington'))
pd.set_option('display.width', 250)
print(S[focus].round(3).to_string(index=False))
