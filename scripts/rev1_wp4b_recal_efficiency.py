"""
Revision-1 round 2 (pre-registration deviation 6a): efficiency of the WP4 recalibration arms.

Replays scripts/rev1_wp4_recalibration_3arm.py with the SAME partitions and calibration draws (same RNG seeds and
call order) and, for every evaluation, records besides coverage: mean prediction-set size, singleton rate,
singleton accuracy (share of singletons that contain the true label) and landslide-class coverage.
Gate: coverage and q_hat must equal results/rev1_wp4_recal_{pooled,lowslope}.csv row for row.
Binary LAC set: label y is in the set iff p_hat(y|x) >= 1 - q_hat.
Outputs: results/rev1_wp4b_recal_efficiency_{pooled,lowslope}.csv, results/rev1_wp4b_recal_efficiency_summary.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, conformal_qhat, tercile_cutpoints, assign_bin, ALPHAS, csv_roundtrip

assert_baseline()


def qhat_safe(scores, alpha):
    n = len(scores)
    if np.ceil((n + 1) * (1 - alpha)) > n:
        return 1.0
    return conformal_qhat(scores, alpha)


def metrics(p1, y, q):
    """Coverage, set size, singleton rate, singleton accuracy, landslide coverage for one test set."""
    # score form s(x,y) = 1 - p_hat(y|x), computed exactly as WP4 does (ties at q_hat must match bit for bit)
    in1 = (1 - p1) <= q
    in0 = (1 - (1 - p1)) <= q
    size = in1.astype(int) + in0.astype(int)
    cov = np.where(y == 1, in1, in0)
    single = size == 1
    return dict(coverage=cov.mean(), mean_set_size=size.mean(), singleton_rate=single.mean(),
                empty_rate=(size == 0).mean(),
                singleton_accuracy=cov[single].mean() if single.any() else np.nan,
                coverage_landslide=cov[y == 1].mean() if (y == 1).any() else np.nan)


pooled_rows, low_rows = [], []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    src_scores = run['scores_cal']
    src_low = src_scores[assign_bin(run['cal_slope'], c1, c2) == 'low']
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        p1_all = csv_roundtrip(s['proba'][:, 1])
        y_all = np.asarray(s['y']).astype(int)
        sc = 1 - np.where(y_all == 1, p1_all, 1 - p1_all)
        is_low = assign_bin(s['slope'], c1, c2) == 'low'
        n = len(sc)
        ks = [25, 50, 100, 200, 400, 800] + ([1600] if ds == 'Washington' else [])
        # ---------------- pooled design (same RNG flow as WP4)
        for t in range(20):
            rng = np.random.default_rng(10_000 + t)
            perm = rng.permutation(n)
            test, pool = perm[:300], perm[300:]
            for alpha in ALPHAS:
                nom = 1 - alpha

                def rec(arm, k, q, rep):
                    r = dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep, arm=arm, k_target=k, q_hat=q)
                    r.update(metrics(p1_all[test], y_all[test], q))
                    lt = test[is_low[test]]
                    lm = metrics(p1_all[lt], y_all[lt], q) if len(lt) else {}
                    r.update({f'low_{kk}': v for kk, v in lm.items()})
                    pooled_rows.append(r)
                rec('source-only', 0, conformal_qhat(src_scores, alpha), 0)
                for k in ks:
                    if k > len(pool):
                        continue
                    for rep in range(20):
                        cal = rng.choice(pool, size=k, replace=False)
                        rec('target-only', k, qhat_safe(sc[cal], alpha), rep)
                        rec('mixed', k, conformal_qhat(np.r_[src_scores, sc[cal]], alpha), rep)
        # ---------------- low-slope design (same RNG flow as WP4)
        low_idx = np.flatnonzero(is_low)
        for t in range(30):
            rng = np.random.default_rng(20_000 + t)
            perm = rng.permutation(low_idx)
            n_test = int(round(0.4 * len(perm))) if ds == 'Indonesia' else 3000
            test, pool = perm[:n_test], perm[n_test:]
            for alpha in ALPHAS:
                nom = 1 - alpha

                def rec2(arm, k, q, rep):
                    r = dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep, arm=arm, k_target=k, q_hat=q,
                             n_test=len(test))
                    r.update(metrics(p1_all[test], y_all[test], q))
                    low_rows.append(r)
                rec2('source-only', 0, conformal_qhat(src_low, alpha), 0)
                for k in (10, 20, 40, 60, 80, 100):
                    if k > len(pool):
                        continue
                    for rep in range(20):
                        cal = rng.choice(pool, size=k, replace=False)
                        rec2('target-only', k, qhat_safe(sc[cal], alpha), rep)
                        rec2('mixed', k, conformal_qhat(np.r_[src_low, sc[cal]], alpha), rep)
        print(f'{scheme} / {ds} done')

P = pd.DataFrame(pooled_rows)
L = pd.DataFrame(low_rows)

# ---- gate: identical coverage and thresholds to the committed WP4 outputs
for new, ref_path, cols in ((P, 'results/rev1_wp4_recal_pooled.csv', ['q_hat', 'coverage', 'coverage_landslide']),
                            (L, 'results/rev1_wp4_recal_lowslope.csv', ['q_hat', 'coverage', 'coverage_landslide'])):
    ref = pd.read_csv(ref_path)
    assert len(ref) == len(new), (ref_path, len(ref), len(new))
    keys = ['scheme', 'region', 'arm', 'k_target', 'test_partition', 'rep']
    assert (ref[keys].values == new[keys].values).all(), f'row order differs: {ref_path}'
    assert np.allclose(ref['nominal'].values, new['nominal'].values)
    for c in cols:
        d = np.nanmax(np.abs(ref[c].values - new[c].values))
        assert d < 1e-9, (ref_path, c, d)
    print(f'gate passed vs {ref_path} ({len(ref)} rows)')

P.to_csv('results/rev1_wp4b_recal_efficiency_pooled.csv', index=False)
L.to_csv('results/rev1_wp4b_recal_efficiency_lowslope.csv', index=False)

focus = ((L.scheme == 'per_region') & (L.region == 'Indonesia')) | ((L.scheme == 'hybrid') & (L.region == 'Washington'))
S = (L[focus].groupby(['region', 'scheme', 'nominal', 'arm', 'k_target'])
     [['q_hat', 'coverage', 'coverage_landslide', 'mean_set_size', 'singleton_rate', 'singleton_accuracy']]
     .mean().reset_index())
S.to_csv('results/rev1_wp4b_recal_efficiency_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(3).to_string(index=False))
focusP = ((P.scheme == 'per_region') & (P.region == 'Indonesia')) | ((P.scheme == 'hybrid') & (P.region == 'Washington'))
print(P[focusP].groupby(['region', 'nominal', 'arm', 'k_target'])
      [['coverage', 'mean_set_size', 'singleton_rate', 'low_coverage', 'low_mean_set_size', 'low_singleton_rate']]
      .mean().round(3).to_string())
