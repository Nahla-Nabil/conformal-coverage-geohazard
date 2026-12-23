"""
Revision-1 WP4 (R3.11, R3.12): source-only vs target-only vs mixed calibration under IDENTICAL test
partitions, for the trained Italy model (no retraining; only the conformal calibration set changes).

Pooled design (R3.11): per region, 20 test partitions of 300 target points; for each, 20 random
  calibration draws of k target points from the remaining pool, k in {25, 50, 100, 200, 400, 800}
  (Washington also 1600). Arms: source-only = Italy calibration (n=1104); target-only = k target
  points; mixed = Italy calibration + k target points. Reported: mean/SD of pooled test coverage and
  of low-slope test coverage (pooled threshold), plus mean set size.
Low-slope design (R3.12): target low-slope stratum only; 30 test partitions (40 % held out), donors
  from the remaining 60 %, k in {10, 20, 40, 60, 80, 100}; arms: source-only = Italy low-slope
  calibration (n=368), target-only = k low-slope donors, mixed = both. 20 calibration draws each.
Both under the per_region (paper) and hybrid schemes. Note: target-only with k points cannot reach
nominal level when ceil((k+1)(1-alpha)) > k; q_hat = 1 then (full sets), reported as such.
Outputs: results/rev1_wp4_recal_pooled.csv, results/rev1_wp4_recal_lowslope.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, conformal_qhat, tercile_cutpoints, assign_bin, ALPHAS, csv_roundtrip

assert_baseline()


def true_scores(s):
    p1 = csv_roundtrip(s['proba'][:, 1])
    return 1 - np.where(s['y'] == 1, p1, 1 - p1)


def qhat_safe(scores, alpha):
    n = len(scores)
    if np.ceil((n + 1) * (1 - alpha)) > n:
        return 1.0
    return conformal_qhat(scores, alpha)


pooled_rows, low_rows = [], []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    src_scores = run['scores_cal']
    src_low = src_scores[assign_bin(run['cal_slope'], c1, c2) == 'low']
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        sc = true_scores(s)
        is_low = assign_bin(s['slope'], c1, c2) == 'low'
        is_pos = s['y'] == 1
        n = len(sc)
        ks = [25, 50, 100, 200, 400, 800] + ([1600] if ds == 'Washington' else [])
        # ---------------- pooled design
        for t in range(20):
            rng = np.random.default_rng(10_000 + t)
            perm = rng.permutation(n)
            test, pool = perm[:300], perm[300:]
            for alpha in ALPHAS:
                nom = 1 - alpha
                q_src = conformal_qhat(src_scores, alpha)
                def rec(arm, k, q, rep):
                    cov = sc[test] <= q
                    pooled_rows.append(dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep,
                                            arm=arm, k_target=k, q_hat=q, coverage=cov.mean(),
                                            coverage_low=cov[is_low[test]].mean() if is_low[test].any() else np.nan,
                                            coverage_landslide=cov[is_pos[test]].mean()))
                rec('source-only', 0, q_src, 0)
                for k in ks:
                    if k > len(pool):
                        continue
                    for rep in range(20):
                        cal = rng.choice(pool, size=k, replace=False)
                        rec('target-only', k, qhat_safe(sc[cal], alpha), rep)
                        rec('mixed', k, conformal_qhat(np.r_[src_scores, sc[cal]], alpha), rep)
        # ---------------- low-slope design
        low_idx = np.flatnonzero(is_low)
        for t in range(30):
            rng = np.random.default_rng(20_000 + t)
            perm = rng.permutation(low_idx)
            n_test = int(round(0.4 * len(perm))) if ds == 'Indonesia' else 3000
            test, pool = perm[:n_test], perm[n_test:]
            for alpha in ALPHAS:
                nom = 1 - alpha
                def rec2(arm, k, q, rep):
                    cov = sc[test] <= q
                    low_rows.append(dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep,
                                         arm=arm, k_target=k, q_hat=q, n_test=len(test), coverage=cov.mean(),
                                         coverage_landslide=cov[is_pos[test]].mean() if is_pos[test].any() else np.nan))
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
P.to_csv('results/rev1_wp4_recal_pooled.csv', index=False)
L.to_csv('results/rev1_wp4_recal_lowslope.csv', index=False)
pd.set_option('display.width', 250)
print(P.groupby(['scheme', 'region', 'nominal', 'arm', 'k_target'])[['coverage', 'coverage_low', 'coverage_landslide']]
      .agg(['mean', 'std']).round(3).to_string())
print(L.groupby(['scheme', 'region', 'nominal', 'arm', 'k_target'])[['coverage', 'coverage_landslide']]
      .agg(['mean', 'std']).round(3).to_string())
