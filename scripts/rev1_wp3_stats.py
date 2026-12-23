"""
Revision-1 WP3 (a, d, e, f): statistical rigor checks, run under two harmonization schemes:
  per_region : paper default (each OOD region standardized with its own scaler)
  hybrid     : slope/aspect on the Italy scale, curvature mapped per region (EXPLORATORY, dev. #3)

3a  One-sided exact binomial tests (H1: coverage < nominal) + one-sided Clopper-Pearson upper
    bounds, pooled and per slope tercile; one-sided two-proportion z-test Italy vs Indonesia;
    BH over the original four-test family.                                         (R3.6)
3d  Class-conditional coverage per slope tercile, both OOD regions; plus label-conditional
    (class-Mondrian) LAC as an alternative calibration.                             (R3.9)
3e  Partition sensitivity: quartiles, quintiles (Italy calibration), fixed thresholds
    5/10/15/20 deg, and cumulative two-group split at t = 3..20 deg.                 (R3.10)
3f  Randomized APS (Romano et al. 2020), 20 random-draw repeats, pooled and terciles. (R3.14)

Outputs: results/rev1_wp3a_onesided.csv, rev1_wp3d_classcond.csv, rev1_wp3e_partitions.csv,
         rev1_wp3e_cumulative.csv, rev1_wp3f_aps_randomized.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, mondrian, conformal_qhat, proba_true,
                         bootstrap_ci, ALPHAS, RANDOM_STATE)

assert_baseline()
SCHEMES = ['per_region', 'hybrid']
RUNS = {s: run_scheme(s) for s in SCHEMES}


def onesided(k, n, p0):
    t = binomtest(k, n, p0, alternative='less')
    return t.pvalue, t.proportion_ci(confidence_level=0.95, method='exact').high


def bh(pvals, q=0.05):
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    crit = q * (np.arange(1, m + 1)) / m
    passed = p[order] <= crit
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return rej, out


# ---------------------------------------------------------------------------
# 3a one-sided tests
# ---------------------------------------------------------------------------
rows = []
for scheme, run in RUNS.items():
    mond, cov, bins = mondrian(run)
    fam = []
    for alpha in ALPHAS:
        nom = 1 - alpha
        pct = int(round(nom * 100))
        q = conformal_qhat(run['scores_cal'], alpha)
        cov_it = proba_true(run['sets']['Italy test']['proba'], run['sets']['Italy test']['y']) >= 1 - q
        for ds in ('Italy test', 'Indonesia', 'Washington'):
            s = run['sets'][ds]
            c = proba_true(s['proba'], s['y']) >= 1 - q
            p, ub = onesided(int(c.sum()), len(c), nom)
            rows.append(dict(scheme=scheme, nominal=nom, dataset=ds, group='pooled', n=len(c),
                             coverage=c.mean(), p_onesided=p, cp_upper95=ub))
            if ds == 'Indonesia':
                fam.append(('binomial', nom, p))
                # one-sided two-proportion z: H1 Indonesia < Italy test
                n1, n2 = len(cov_it), len(c)
                p1, p2 = cov_it.mean(), c.mean()
                pp = (cov_it.sum() + c.sum()) / (n1 + n2)
                z = (p2 - p1) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
                pz = norm.cdf(z)
                rows.append(dict(scheme=scheme, nominal=nom, dataset='Indonesia vs Italy test',
                                 group='pooled two-proportion z (one-sided)', n=n2, coverage=p2,
                                 p_onesided=pz, z=z))
                fam.append(('ztest', nom, pz))
        for ds in ('Indonesia', 'Washington'):
            for b in ('low', 'mid', 'high'):
                m = bins[ds] == b
                c = cov[(ds, pct)][m]
                p, ub = onesided(int(c.sum()), len(c), nom)
                rows.append(dict(scheme=scheme, nominal=nom, dataset=ds, group=f'tercile {b}',
                                 n=int(m.sum()), coverage=c.mean(), p_onesided=p, cp_upper95=ub))
    rej, adj = bh([f[2] for f in fam])
    for (kind, nom, p), r, a in zip(fam, rej, adj):
        rows.append(dict(scheme=scheme, nominal=nom, dataset='Indonesia', group=f'BH family: {kind}',
                         p_onesided=p, p_bh_adjusted=a, bh_reject=r))
pd.DataFrame(rows).to_csv('results/rev1_wp3a_onesided.csv', index=False)
print('3a saved')

# ---------------------------------------------------------------------------
# 3d class-conditional coverage per tercile + class-Mondrian LAC
# ---------------------------------------------------------------------------
rows = []
for scheme, run in RUNS.items():
    mond, cov, bins = mondrian(run)
    for ds in ('Indonesia', 'Washington'):
        y = run['sets'][ds]['y']
        for pct in (90, 95):
            for b in ('low', 'mid', 'high', 'all'):
                m = np.ones(len(y), bool) if b == 'all' else bins[ds] == b
                for cls in (1, 0):
                    mm = m & (y == cls)
                    c = cov[(ds, pct)][mm]
                    lo, hi = bootstrap_ci(c) if len(c) > 1 else (np.nan, np.nan)
                    rows.append(dict(scheme=scheme, calibration='slope-Mondrian LAC', dataset=ds,
                                     nominal=pct / 100, bin=b, true_class=cls, n=int(mm.sum()),
                                     coverage=c.mean(), ci_lo=lo, ci_hi=hi))
    # label-conditional (class-Mondrian) LAC: q_hat per true class from Italy calibration
    for alpha in ALPHAS:
        nom = 1 - alpha
        qk = {k: conformal_qhat(run['scores_cal'][run['cal_y'] == k], alpha) for k in (0, 1)}
        for ds in ('Indonesia', 'Washington'):
            s = run['sets'][ds]
            pt = proba_true(s['proba'], s['y'])
            qy = np.where(s['y'] == 1, qk[1], qk[0])
            c_all = pt >= 1 - qy
            _, _, bins_ds = mondrian(run, datasets=(ds,))
            for b in ('low', 'mid', 'high', 'all'):
                m = np.ones(len(c_all), bool) if b == 'all' else bins_ds[ds] == b
                for cls in (1, 0):
                    mm = m & (s['y'] == cls)
                    rows.append(dict(scheme=scheme, calibration='class-Mondrian LAC', dataset=ds,
                                     nominal=nom, bin=b, true_class=cls, n=int(mm.sum()),
                                     coverage=c_all[mm].mean()))
pd.DataFrame(rows).to_csv('results/rev1_wp3d_classcond.csv', index=False)
print('3d saved')

# ---------------------------------------------------------------------------
# 3e partition sensitivity
# ---------------------------------------------------------------------------
rows = []
for scheme, run in RUNS.items():
    cal = run['cal_slope']
    parts = {
        'terciles (paper)': list(np.quantile(cal, [1 / 3, 2 / 3])),
        'quartiles': list(np.quantile(cal, [0.25, 0.5, 0.75])),
        'quintiles': list(np.quantile(cal, [0.2, 0.4, 0.6, 0.8])),
        'fixed 5/10/15/20 deg': [5, 10, 15, 20],
    }
    for pname, cuts in parts.items():
        mond, cov, bins = mondrian(run, cutpoints=cuts if len(cuts) != 2 else cuts)
        for _, r in mond.iterrows():
            rows.append(dict(scheme=scheme, partition=pname, cutpoints=';'.join(f'{c:.3f}' for c in cuts),
                             **r.to_dict()))
pd.DataFrame(rows).to_csv('results/rev1_wp3e_partitions.csv', index=False)

rows = []
for scheme, run in RUNS.items():
    for t in range(3, 21):
        # two-group Mondrian split at t ('mid' is empty by construction)
        mond, cov, bins = mondrian(run, cutpoints=[t, np.inf],
                                   bin_fn=lambda v, t=t: np.where(v <= t, 'low', 'high'))
        for ds in ('Indonesia', 'Washington'):
            for pct in (90, 95):
                m = bins[ds] == 'low'
                c = cov[(ds, pct)][m]
                lo, hi = bootstrap_ci(c, n_boot=2000) if m.sum() > 1 else (np.nan, np.nan)
                y = run['sets'][ds]['y'][m]
                rows.append(dict(scheme=scheme, threshold_deg=t, dataset=ds, nominal=pct / 100,
                                 n_below=int(m.sum()), coverage_below=c.mean() if m.sum() else np.nan,
                                 ci_lo=lo, ci_hi=hi,
                                 coverage_below_landslide=c[y == 1].mean() if (y == 1).any() else np.nan))
pd.DataFrame(rows).to_csv('results/rev1_wp3e_cumulative.csv', index=False)
print('3e saved')

# ---------------------------------------------------------------------------
# 3f randomized APS (binary): s(x,y) = sum_{p_j > p_y} p_j + U * p_y
# ---------------------------------------------------------------------------
def aps_scores(proba, labels, u):
    py = proba[np.arange(len(labels)), labels]
    p_other = proba[np.arange(len(labels)), 1 - labels]
    return np.where(p_other > py, p_other, 0.0) + u * py


rows = []
for scheme, run in RUNS.items():
    model = run['model']
    _, _, bins = mondrian(run)
    proba_cal = run['proba_cal']
    y_cal = run['cal_y'].astype(int)
    c1, c2 = np.quantile(run['cal_slope'], [1 / 3, 2 / 3])
    cal_bin = np.where(run['cal_slope'] <= c1, 'low', np.where(run['cal_slope'] <= c2, 'mid', 'high'))
    for rep in range(20):
        rng = np.random.default_rng(RANDOM_STATE + rep)
        s_cal = aps_scores(proba_cal, y_cal, rng.uniform(size=len(y_cal)))
        for alpha in ALPHAS:
            nom = 1 - alpha
            for ds in ('Italy test', 'Indonesia', 'Washington'):
                s = run['sets'][ds]
                y = s['y'].astype(int)
                u = rng.uniform(size=len(y))
                incl = np.column_stack([aps_scores(s['proba'], np.full(len(y), k), u) for k in (0, 1)])
                q = conformal_qhat(s_cal, alpha)
                inset = incl <= q
                c = inset[np.arange(len(y)), y]
                sz = inset.sum(1)
                rows.append(dict(scheme=scheme, rep=rep, nominal=nom, dataset=ds, group='pooled',
                                 coverage=c.mean(), mean_set_size=sz.mean(),
                                 singleton_rate=(sz == 1).mean()))
                if ds == 'Italy test':
                    continue
                for b in ('low', 'mid', 'high'):
                    qb = conformal_qhat(s_cal[cal_bin == b], alpha)
                    m = bins[ds] == b
                    inb = incl[m] <= qb
                    cb = inb[np.arange(m.sum()), y[m]]
                    rows.append(dict(scheme=scheme, rep=rep, nominal=nom, dataset=ds, group=f'tercile {b}',
                                     coverage=cb.mean(), mean_set_size=inb.sum(1).mean(),
                                     singleton_rate=(inb.sum(1) == 1).mean(),
                                     coverage_landslide=cb[y[m] == 1].mean()))
aps = pd.DataFrame(rows)
aps.to_csv('results/rev1_wp3f_aps_randomized.csv', index=False)
print('3f saved')

pd.set_option('display.width', 220)
print('\n=== 3a (selected) ===')
a = pd.read_csv('results/rev1_wp3a_onesided.csv')
print(a[a.group.isin(['pooled', 'tercile low']) | a.group.str.startswith('BH')].round(4).to_string(index=False))
print('\n=== 3f randomized APS (mean over 20 reps) ===')
print(aps.groupby(['scheme', 'nominal', 'dataset', 'group'])[['coverage', 'mean_set_size', 'singleton_rate',
      'coverage_landslide']].mean().round(3).to_string())
