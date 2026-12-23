"""
Revision-1 self-review round 4, WP9D (pre-registration deviation 10c).

Small-cluster intervals for the failing low-slope cells (Indonesia per-region, Washington source-unit) and the fixed
15-20 deg band (both regions, both schemes), at 6/12/24 km blocks and both nominal levels, next to the committed
percentile block bootstrap:
  - CR1-t: ratio estimator, cluster-robust variance G/(G-1) * sum_g e_g^2 / n^2, Student t with G-1 df;
  - wild cluster restricted (WCR) bootstrap test of H0 coverage >= nominal with the CR1 t statistic and Rademacher
    weights (all 2^G sign vectors when G <= 13, else 9,999 draws); an interval "excludes nominal" at one-sided 95 %
    when p < 0.05 and at two-sided 95 % when p < 0.025.
Pooled coverage for the same two cells is added as a descriptive extra (it carries block-size claims in Section 4.1).
Reading rule (fixed before computing): a cell is described as below nominal under spatial dependence only for the
block sizes at which all three methods exclude nominal.

Gates: assert_baseline(); percentile bounds reproduce results/rev1_wp6_blocksize.csv (low tercile, pooled) and
results/rev1_wp6_band15_20_block.csv (12 km band) exactly.
Output: results/rev1_wp10_small_cluster.csv
"""
import sys
import itertools
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, run_scheme, mondrian, conformal_qhat, proba_true, ALPHAS

assert_baseline()
N_BOOT = 10000
coords = pd.read_csv('data/rev1/point_coordinates.csv')


def block_ids(ds_name, ids, size_m):
    reg = 'Indonesia' if ds_name == 'Indonesia' else 'USA-WA'
    c = coords[coords.region == reg].set_index('id').loc[ids]
    return (np.floor(c['x'].values / size_m).astype(int) * 100000 +
            np.floor(c['y'].values / size_m).astype(int))


def block_boot(cov, blocks, seed=42):
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    sums = np.array([cov[idx[b]].sum() for b in ub])
    ns = np.array([len(idx[b]) for b in ub])
    draws = rng.integers(0, len(ub), size=(N_BOOT, len(ub)))
    return sums[draws].sum(1) / ns[draws].sum(1), len(ub)


def cluster_totals(cov, blocks):
    ub, inv = np.unique(blocks, return_inverse=True)
    return np.bincount(inv, weights=cov), np.bincount(inv).astype(float)


def cr1_se(T, ng, p):
    G, n = len(T), ng.sum()
    e = T - p * ng
    return np.sqrt(G / (G - 1) * (e ** 2).sum()) / n


def wcr_pvalue(T, ng, nominal, seed=42):
    """One-sided p-value for H0: coverage >= nominal (alternative: below), restricted wild cluster bootstrap-t."""
    G, n = len(T), ng.sum()
    p_hat = T.sum() / n
    t_obs = (p_hat - nominal) / cr1_se(T, ng, p_hat)
    u = T - nominal * ng                                   # null-imposed cluster residual totals
    if G <= 13:
        W = np.array(list(itertools.product((-1.0, 1.0), repeat=G)))
    else:
        W = np.random.default_rng(seed).choice((-1.0, 1.0), size=(9999, G))
    Ts = nominal * ng + W * u                              # bootstrap cluster totals
    ps = Ts.sum(1) / n
    e = Ts - ps[:, None] * ng
    se = np.sqrt(G / (G - 1) * (e ** 2).sum(1)) / n
    ts = np.where(se > 0, (ps - nominal) / np.where(se > 0, se, 1), 0.0)
    return float((ts <= t_obs).mean()), t_obs, len(W)


def describe(cov, blocks, nominal):
    bt, G = block_boot(cov, blocks)
    T, ng = cluster_totals(cov, blocks)
    p = T.sum() / ng.sum()
    se = cr1_se(T, ng, p)
    pw, t_obs, n_w = wcr_pvalue(T, ng, nominal)
    r = dict(n=len(cov), n_blocks=G, coverage=p,
             pct_lower2=np.percentile(bt, 2.5), pct_upper1=np.percentile(bt, 95), pct_upper2=np.percentile(bt, 97.5),
             cr1_se=se, cr1_upper1=p + student_t.ppf(0.95, G - 1) * se,
             cr1_upper2=p + student_t.ppf(0.975, G - 1) * se,
             wcr_t=t_obs, wcr_p=pw, wcr_draws=n_w)
    for k in ('1', '2'):
        lev = 0.05 if k == '1' else 0.025
        r[f'excl_pct_{k}'] = r[f'pct_upper{k}'] < nominal
        r[f'excl_cr1_{k}'] = r[f'cr1_upper{k}'] < nominal
        r[f'excl_wcr_{k}'] = pw < lev
        r[f'all_three_{k}'] = r[f'excl_pct_{k}'] and r[f'excl_cr1_{k}'] and r[f'excl_wcr_{k}']
    return r


runs = {sch: run_scheme(sch) for sch in ('per_region', 'hybrid')}
rows = []
for sch, ds in (('per_region', 'Indonesia'), ('hybrid', 'Washington')):
    run = runs[sch]
    mond, cov, bins = mondrian(run)
    s = run['sets'][ds]
    for size in (6000, 12000, 24000):
        blk = block_ids(ds, s['df']['id'].values, size)
        for alpha in ALPHAS:
            pct = int(round((1 - alpha) * 100))
            q = conformal_qhat(run['scores_cal'], alpha)
            groups = {'tercile low': (cov[(ds, pct)], bins[ds] == 'low'),
                      'pooled': (proba_true(s['proba'], s['y']) >= 1 - q, np.ones(len(s['y']), bool))}
            for g, (c, m) in groups.items():
                rows.append(dict(scheme=sch, region=ds, nominal=pct / 100, group=g, block_km=size // 1000,
                                 **describe(c[m].astype(float), blk[m], pct / 100)))
for sch, run in runs.items():
    mond, cov, bins = mondrian(run, cutpoints=[5, 10, 15, 20])
    for ds in ('Indonesia', 'Washington'):
        for size in (6000, 12000, 24000):
            blk = block_ids(ds, run['sets'][ds]['df']['id'].values, size)
            for pct in (90, 95):
                m = bins[ds] == 'b3'
                rows.append(dict(scheme=sch, region=ds, nominal=pct / 100, group='band 15-20', block_km=size // 1000,
                                 **describe(cov[(ds, pct)].astype(float)[m], blk[m], pct / 100)))
R = pd.DataFrame(rows)

# ---------------------------------------------------------------- gates
old = pd.read_csv('results/rev1_wp6_blocksize.csv')
g1 = R[R.group != 'band 15-20'].merge(old, on=['scheme', 'region', 'nominal', 'group', 'block_km'], suffixes=('', '_old'))
assert len(g1) == 24, len(g1)
assert np.allclose(g1.coverage, g1.coverage_old, atol=1e-12) and (g1.n_blocks == g1.n_blocks_old).all()
assert np.allclose(g1.pct_upper1, g1.onesided_upper95, atol=1e-12) and np.allclose(g1.pct_upper2, g1.block_ci_hi, atol=1e-12)
assert np.allclose(g1.pct_lower2, g1.block_ci_lo, atol=1e-12)
band = pd.read_csv('results/rev1_wp6_band15_20_block.csv')
band = band[band.cls == 'all']
g2 = R[(R.group == 'band 15-20') & (R.block_km == 12)].merge(band, on=['scheme', 'region', 'nominal'], suffixes=('', '_old'))
assert len(g2) == 8, len(g2)
assert np.allclose(g2.coverage, g2.coverage_old, atol=1e-12) and np.allclose(g2.pct_upper2, g2.block_ci_hi, atol=1e-12)
print('gates passed: percentile bounds reproduce rev1_wp6_blocksize.csv and rev1_wp6_band15_20_block.csv')

R.to_csv('results/rev1_wp10_small_cluster.csv', index=False)
pd.set_option('display.width', 250)
cols = ['scheme', 'region', 'group', 'nominal', 'block_km', 'n_blocks', 'coverage', 'pct_upper1', 'cr1_upper1',
        'wcr_p', 'all_three_1', 'pct_upper2', 'cr1_upper2', 'all_three_2']
print(R[cols].round(3).to_string(index=False))
