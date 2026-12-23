"""
Revision-1 round 4 (pre-registration deviation 8), after a third blind panel simulation.

(a) Class-conditional (label-Mondrian) target-only calibration inside the low-slope stratum: same partitions and draws
    as the WP4 low-slope design (scripts/rev1_wp4_recalibration_3arm.py, same RNG flow); for each draw a separate
    threshold per class from the k target calibration points of that class (a class with too few points for the level
    gets q = 1). Gate: the marginal target-only arm reproduces results/rev1_wp4_recal_lowslope.csv exactly.
(b) AUC of the main random forest on each target region under both harmonization schemes, overall and inside the
    low-slope stratum. Gate: per-region overall AUC equals results/rev1_wp1ab_scaler_features.csv.
(c) Split-sample confirmation re-read with an interval criterion: the confirmation halves of
    scripts/rev1_wp3bc_splitsample_curves.py are rebuilt from their seeds (no SHAP needed; the selected feature is read
    from results/rev1_wp3b_splitsample.csv), and the one-sided 95% Clopper-Pearson upper bound of low-stratum coverage
    is computed. Gate: rebuilt low-stratum coverage equals the stored conf_low for every split that selected slope.
Outputs: results/rev1_wp8_classcond_recal.csv (+ _summary), results/rev1_wp8_auc.csv, results/rev1_wp8_splitsample_cp.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, conformal_qhat, tercile_cutpoints, assign_bin, ALPHAS,
                         csv_roundtrip, proba_true, load_regions, split_italy, FEATURES)

assert_baseline()


def qhat_safe(scores, alpha):
    n = len(scores)
    if n == 0 or np.ceil((n + 1) * (1 - alpha)) > n:
        return 1.0
    return conformal_qhat(scores, alpha)


# ---------------------------------------------------------------- (a) class-conditional target-only calibration
ref = pd.read_csv('results/rev1_wp4_recal_lowslope.csv')
rows = []
runs = {}
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    runs[scheme] = run
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    src_low = run['scores_cal'][assign_bin(run['cal_slope'], c1, c2) == 'low']
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        p1 = csv_roundtrip(s['proba'][:, 1])
        y = np.asarray(s['y']).astype(int)
        sc = 1 - np.where(y == 1, p1, 1 - p1)
        s1, s0 = 1 - p1, 1 - (1 - p1)          # scores of label 1 and label 0 (WP4 form)
        low_idx = np.flatnonzero(assign_bin(s['slope'], c1, c2) == 'low')
        for t in range(30):
            rng = np.random.default_rng(20_000 + t)
            perm = rng.permutation(low_idx)
            n_test = int(round(0.4 * len(perm))) if ds == 'Indonesia' else 3000
            test, pool = perm[:n_test], perm[n_test:]
            for alpha in ALPHAS:
                nom = 1 - alpha
                conformal_qhat(src_low, alpha)  # (source-only arm: no RNG use)
                for k in (10, 20, 40, 60, 80, 100):
                    if k > len(pool):
                        continue
                    for rep in range(20):
                        cal = rng.choice(pool, size=k, replace=False)
                        q_marg = qhat_safe(sc[cal], alpha)
                        cov_m = sc[test] <= q_marg
                        # mixed arm consumes no RNG; nothing else to replay
                        q1 = qhat_safe(sc[cal][y[cal] == 1], alpha)
                        q0 = qhat_safe(sc[cal][y[cal] == 0], alpha)
                        in1, in0 = s1[test] <= q1, s0[test] <= q0
                        cov_c = np.where(y[test] == 1, in1, in0)
                        size = in1.astype(int) + in0.astype(int)
                        rows.append(dict(scheme=scheme, region=ds, nominal=nom, test_partition=t, rep=rep, k_target=k,
                                         n_cal_landslides=int((y[cal] == 1).sum()),
                                         marginal_coverage=cov_m.mean(),
                                         classcond_coverage=cov_c.mean(),
                                         classcond_coverage_landslide=cov_c[y[test] == 1].mean(),
                                         classcond_coverage_nonlandslide=cov_c[y[test] == 0].mean(),
                                         classcond_mean_set_size=size.mean(),
                                         classcond_singleton_rate=(size == 1).mean(),
                                         classcond_q1_trivial=float(q1 >= 1.0)))
    print(f'(a) {scheme} done')
A = pd.DataFrame(rows)
r = ref[ref.arm == 'target-only'].sort_values(['scheme', 'region', 'test_partition', 'nominal', 'k_target', 'rep'])
a = A.sort_values(['scheme', 'region', 'test_partition', 'nominal', 'k_target', 'rep'])
assert len(r) == len(a), (len(r), len(a))
d = np.abs(r.coverage.values - a.marginal_coverage.values).max()
assert d < 1e-12, f'(a) gate failed: {d}'
print(f'(a) gate passed ({len(a)} target-only evaluations reproduced)')
A.to_csv('results/rev1_wp8_classcond_recal.csv', index=False)
AS = A.groupby(['scheme', 'region', 'nominal', 'k_target']).mean(numeric_only=True).reset_index()
AS = AS.drop(columns=['test_partition', 'rep'])
AS.to_csv('results/rev1_wp8_classcond_recal_summary.csv', index=False)

# ---------------------------------------------------------------- (b) AUC by scheme, overall and low stratum
ab = pd.read_csv('results/rev1_wp1ab_scaler_features.csv')
auc_rows = []
for scheme, run in runs.items():
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    for ds in ('Indonesia', 'Washington'):
        s = run['sets'][ds]
        y = np.asarray(s['y'])
        low = assign_bin(s['slope'], c1, c2) == 'low'
        auc_all = roc_auc_score(y, s['proba'][:, 1])
        if scheme == 'per_region':
            exp = ab[(ab.variant == 'baseline')].iloc[0]['auc_indonesia' if ds == 'Indonesia' else 'auc_washington']
            assert abs(auc_all - exp) < 1e-12, f'(b) gate failed {ds}'
        auc_rows.append(dict(scheme=scheme, region=ds, auc_overall=auc_all, auc_low_slope=roc_auc_score(y[low], s['proba'][low, 1]),
                             n_low=int(low.sum()), n_low_landslides=int((y[low] == 1).sum())))
it, _, _ = load_regions()
_, ita_cal, ita_test = split_italy(it)
st = runs['per_region']['sets']['Italy test']
c1, c2 = tercile_cutpoints(runs['per_region']['cal_slope'])
lowt = assign_bin(st['slope'], c1, c2) == 'low'
auc_rows.append(dict(scheme='-', region='Italy test', auc_overall=roc_auc_score(st['y'], st['proba'][:, 1]),
                     auc_low_slope=roc_auc_score(st['y'][lowt], st['proba'][lowt, 1]), n_low=int(lowt.sum()),
                     n_low_landslides=int((st['y'][lowt] == 1).sum())))
B = pd.DataFrame(auc_rows)
B.to_csv('results/rev1_wp8_auc.csv', index=False)
print('(b) done')

# ---------------------------------------------------------------- (c) split-sample, interval criterion
coords = pd.read_csv('data/rev1/point_coordinates.csv')
ss = pd.read_csv('results/rev1_wp3b_splitsample.csv')
cal_raw = ita_cal[FEATURES].values
cp_rows = []
for scheme, region in (('per_region', 'Indonesia'), ('hybrid', 'Washington')):
    run = runs[scheme]
    s = run['sets'][region]
    df = s['df'].reset_index(drop=True)
    if region == 'Indonesia':
        sub = np.arange(len(df))
    else:
        rng = np.random.default_rng(42)
        sub = np.sort(np.r_[rng.choice(np.flatnonzero(s['y'] == 1), 1500, replace=False),
                            rng.choice(np.flatnonzero(s['y'] == 0), 1500, replace=False)])
    df_s = df.iloc[sub].reset_index(drop=True)
    reg_key = 'Indonesia' if region == 'Indonesia' else 'USA-WA'
    xy = coords[coords.region == reg_key].set_index('id').loc[df_s['id'], ['x', 'y']].values
    blocks = np.floor(xy[:, 0] / 12000).astype(int) * 100000 + np.floor(xy[:, 1] / 12000).astype(int)
    ub = np.unique(blocks)
    pt_all = 1 - proba_true(s['proba'], s['y'])
    j = FEATURES.index('slope')
    q1c, q2c = np.quantile(cal_raw[:, j], [1 / 3, 2 / 3])
    cb = assign_bin(cal_raw[:, j], q1c, q2c)
    q_low = conformal_qhat(run['scores_cal'][cb == 'low'], 0.05)
    stored = ss[(ss.scheme == scheme) & (ss.region == region)]
    for kind in ('random', 'spatial-block'):
        for k in range(200):
            rng = np.random.default_rng(5000 + k)
            if kind == 'random':
                half = rng.permutation(len(sub)) < len(sub) // 2
            else:
                chosen = set(rng.choice(ub, size=len(ub) // 2, replace=False))
                half = np.array([b in chosen for b in blocks])
            row = stored[(stored.split == kind) & (stored.rep == k)]
            if row.empty or row.selected.iloc[0] != 'slope':
                continue
            conf = np.flatnonzero(~half)
            m = assign_bin(df_s['slope'].values[conf], q1c, q2c) == 'low'
            cov = pt_all[sub][conf][m] <= q_low
            n, x = int(m.sum()), int(cov.sum())
            assert abs(x / n - row.conf_low.iloc[0]) < 1e-12, f'(c) gate failed {region} {kind} {k}'
            ub95 = beta.ppf(0.95, x + 1, n - x) if x < n else 1.0
            cp_rows.append(dict(scheme=scheme, region=region, split=kind, rep=k, n_low=n, covered=x, coverage=x / n,
                                cp_upper95_onesided=ub95, below_point=x / n < 0.95, below_interval=ub95 < 0.95))
C = pd.DataFrame(cp_rows)
C.to_csv('results/rev1_wp8_splitsample_cp.csv', index=False)
print('(c) gate passed')

pd.set_option('display.width', 250)
foc = ((AS.scheme == 'per_region') & (AS.region == 'Indonesia')) | ((AS.scheme == 'hybrid') & (AS.region == 'Washington'))
print(AS[foc].round(3).to_string(index=False))
print(B.round(3).to_string(index=False))
n_tot = ss.groupby(['scheme', 'region', 'split']).size().rename('n_splits')
summ = C.groupby(['scheme', 'region', 'split']).agg(n_slope=('rep', 'size'), pct_point_below=('below_point', 'mean'),
                                                    pct_interval_below=('below_interval', 'mean'), median_n_low=('n_low', 'median'))
print(summ.join(n_tot).round(3).to_string())
