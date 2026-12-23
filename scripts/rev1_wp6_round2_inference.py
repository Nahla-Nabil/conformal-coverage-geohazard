"""
Revision-1 round 2 (pre-registration deviation 6b-6e): inference checks requested by the blind panel simulation.

  b. 15-20 deg fixed stratum: 12 km spatial block-bootstrap intervals, by class, both schemes, both regions.
  c. Block-size sensitivity (6, 12, 24 km) for the failing low-slope strata and Indonesia pooled coverage, with the
     number of occupied blocks.
  d. One BH family over every pooled one-sided test of Table 3 (Italy test once, both target regions, both
     schemes, both levels) plus the four two-proportion z-tests.
  e. Crossed split x point bootstrap of POOLED coverage over the 21 Italian seeds (as rev1_multiseed_crossed.py).
  +  In-distribution efficiency reference: Italy test, low-slope Mondrian stratum, set size and singleton rate
     (gate: landslide coverage 0.860 / 0.917 as revision/notes.md N4).
Gates: assert_baseline(); seed-42 pooled coverage equals Table 3 (rev1_wp3a_onesided.csv); Italy-test reference.
Outputs: results/rev1_wp6_band15_20_block.csv, rev1_wp6_blocksize.csv, rev1_wp6_bh_family.csv,
         rev1_wp6_pooled_crossed.csv, rev1_wp6_indist_efficiency.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, mondrian, conformal_qhat, proba_true, set_sizes,
                         tercile_cutpoints, assign_bin, default_model, ALPHAS)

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


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.empty(n)
    adj[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(adj, 1)


runs = {sch: run_scheme(sch) for sch in ('per_region', 'hybrid')}

# ---------------- b. 15-20 deg stratum, block bootstrap by class
band = []
for sch, run in runs.items():
    mond, cov, bins = mondrian(run, cutpoints=[5, 10, 15, 20])
    for ds in ('Indonesia', 'Washington'):
        y = run['sets'][ds]['y']
        blk = block_ids(ds, run['sets'][ds]['df']['id'].values, 12000)
        for pct in (90, 95):
            c = cov[(ds, pct)].astype(float)
            for cls, m in (('all', bins[ds] == 'b3'), ('landslide', (bins[ds] == 'b3') & (y == 1)),
                           ('non-landslide', (bins[ds] == 'b3') & (y == 0))):
                bt, nb = block_boot(c[m], blk[m])
                band.append(dict(scheme=sch, region=ds, nominal=pct / 100, stratum_deg='15-20', cls=cls, n=int(m.sum()),
                                 n_blocks=nb, coverage=c[m].mean(), block_ci_lo=np.percentile(bt, 2.5),
                                 block_ci_hi=np.percentile(bt, 97.5), below_nominal=np.percentile(bt, 97.5) < pct / 100))
B = pd.DataFrame(band)
ref = pd.read_csv('results/rev1_fixed_strata_classcond.csv')
chk = B[B.cls == 'all'].merge(ref[ref.stratum_deg == '15-20'], on=['scheme', 'region', 'nominal'], suffixes=('', '_ref'))
assert len(chk) == 8 and np.allclose(chk.coverage, chk.coverage_ref, atol=1e-12), 'band 15-20 does not match committed values'
B.to_csv('results/rev1_wp6_band15_20_block.csv', index=False)

# ---------------- c. block-size sensitivity
bs = []
for sch, ds in (('per_region', 'Indonesia'), ('hybrid', 'Washington'), ('per_region', 'Washington'), ('hybrid', 'Indonesia')):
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
                bt, nb = block_boot(c[m].astype(float), blk[m])
                bs.append(dict(scheme=sch, region=ds, nominal=pct / 100, group=g, block_km=size // 1000, n=int(m.sum()),
                               n_blocks=nb, coverage=c[m].mean(), block_ci_lo=np.percentile(bt, 2.5),
                               block_ci_hi=np.percentile(bt, 97.5), onesided_upper95=np.percentile(bt, 95)))
BS = pd.DataFrame(bs)
# gate: 12 km rows reproduce the committed block bootstrap
old = pd.read_csv('results/rev1_wp3a_block_bootstrap.csv')
old = old[old.group.isin(['tercile low', 'pooled']) & old.dataset.isin(['Indonesia', 'Washington'])].drop_duplicates()
m12 = BS[BS.block_km == 12].merge(old, left_on=['scheme', 'region', 'nominal', 'group'],
                                  right_on=['scheme', 'dataset', 'nominal', 'group'], suffixes=('', '_old'))
assert len(m12) == 16, len(m12)
assert np.allclose(m12.block_ci_lo, m12.block_ci_lo_old) and np.allclose(m12.block_ci_hi, m12.block_ci_hi_old), '12 km gate failed'
BS.to_csv('results/rev1_wp6_blocksize.csv', index=False)

# ---------------- d. one BH family over all pooled tests of Table 3 + z-tests
o = pd.read_csv('results/rev1_wp3a_onesided.csv')
fam = o[(o.group == 'pooled') | o.group.str.startswith('pooled two-proportion')].copy()
fam = fam[~((fam.dataset == 'Italy test') & (fam.scheme == 'hybrid'))]  # Italy test does not depend on the scheme
fam['test'] = np.where(fam.group == 'pooled', 'binomial', 'z (vs Italy test)')
fam['p_bh_all'] = bh(fam.p_onesided.values)
fam['reject_bh_all'] = fam.p_bh_all < 0.05
fam = fam[['scheme', 'nominal', 'dataset', 'test', 'coverage', 'p_onesided', 'p_bh_all', 'reject_bh_all']]
fam.to_csv('results/rev1_wp6_bh_family.csv', index=False)

# ---------------- e. crossed seed x point bootstrap for pooled coverage
SEEDS = list(range(20)) + [42]
store = {}
for sch in ('per_region', 'hybrid'):
    for seed in SEEDS:
        run = run_scheme(sch, model=default_model(random_state=seed), split_seed=seed)
        for alpha in ALPHAS:
            q = conformal_qhat(run['scores_cal'], alpha)
            for ds in ('Indonesia', 'Washington'):
                s = run['sets'][ds]
                store[(sch, ds, alpha, seed)] = proba_true(s['proba'], s['y']) >= 1 - q
    print(f'{sch}: 21 seeds done')
for sch in ('per_region', 'hybrid'):
    for alpha in ALPHAS:
        for ds in ('Indonesia', 'Washington'):
            r = o[(o.scheme == sch) & np.isclose(o.nominal, 1 - alpha) & (o.dataset == ds) & (o.group == 'pooled')]
            assert abs(store[(sch, ds, alpha, 42)].mean() - r.coverage.iloc[0]) < 1e-12, 'seed-42 pooled gate failed'
rows = []
rng = np.random.default_rng(42)
for sch in ('per_region', 'hybrid'):
    for ds in ('Indonesia', 'Washington'):
        for alpha in ALPHAS:
            n_pts = len(store[(sch, ds, alpha, 42)])
            per_seed = np.array([store[(sch, ds, alpha, sd)].mean() for sd in SEEDS])
            reps = []
            for _ in range(2000):
                ss = rng.choice(SEEDS, size=len(SEEDS), replace=True)
                pts = rng.integers(0, n_pts, n_pts)
                reps.append(np.mean([store[(sch, ds, alpha, sd)][pts].mean() for sd in ss]))
            rows.append(dict(scheme=sch, region=ds, nominal=1 - alpha, seed_mean=per_seed.mean(), seed_sd=per_seed.std(ddof=1),
                             seed_min=per_seed.min(), seed_max=per_seed.max(),
                             crossed_ci_lo=np.percentile(reps, 2.5), crossed_ci_hi=np.percentile(reps, 97.5),
                             crossed_onesided_upper95=np.percentile(reps, 95)))
C = pd.DataFrame(rows)
C.to_csv('results/rev1_wp6_pooled_crossed.csv', index=False)

# ---------------- in-distribution efficiency reference (Italy test, low-slope Mondrian stratum)
run = runs['per_region']
c1, c2 = tercile_cutpoints(run['cal_slope'])
low_cal = assign_bin(run['cal_slope'], c1, c2) == 'low'
s = run['sets']['Italy test']
low_t = assign_bin(s['slope'], c1, c2) == 'low'
ref_rows = []
for alpha in ALPHAS:
    for grp, qset, mask in (('low-slope (Mondrian)', run['scores_cal'][low_cal], low_t),
                            ('pooled', run['scores_cal'], np.ones(len(low_t), bool))):
        q = conformal_qhat(qset, alpha)
        sz = set_sizes(s['proba'][mask], q)
        cov = proba_true(s['proba'][mask], s['y'][mask]) >= 1 - q
        yl = s['y'][mask] == 1
        ref_rows.append(dict(dataset='Italy test', group=grp, nominal=1 - alpha, n=int(mask.sum()), coverage=cov.mean(),
                             coverage_landslide=cov[yl].mean(), mean_set_size=sz.mean(),
                             singleton_rate=(sz == 1).mean(), two_class_rate=(sz == 2).mean()))
R = pd.DataFrame(ref_rows)
lr = R[R.group.str.startswith('low')].coverage_landslide.round(3).tolist()
assert lr == [0.86, 0.917], f'in-distribution reference gate failed: {lr}'
R.to_csv('results/rev1_wp6_indist_efficiency.csv', index=False)

pd.set_option('display.width', 250)
for name, df in (('15-20 band', B), ('block size', BS), ('BH family', fam), ('pooled crossed', C), ('in-distribution', R)):
    print(f'\n==== {name}')
    print(df.round(4).to_string(index=False))
