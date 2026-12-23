"""
Revision-1 self-review round 4, WP9B (pre-registration deviation 10b).

Label-shift weighted split conformal inside the low-slope stratum (seed 42, main model). Each Italian low-slope
calibration score gets weight w(y_i) = pi_t(y_i) / pi_s(y_i); for a test point and candidate label y the threshold is
the (1 - alpha) quantile of sum_i w(y_i) delta_{s_i} + w(y) delta_{+inf}, normalized. Target class proportions:
  (i)  oracle: observed landslide share of the target low-slope stratum (needs labels; an upper bound);
  (ii) BBSE: black-box shift estimation, solving C w = mu_hat with C the joint (prediction, label) distribution of the
       Italian low-slope calibration points (0.5 threshold) and mu_hat the target prediction distribution; label-free.
Cells: Indonesia per-region and Washington source-unit (failing), Indonesia source-unit and Washington per-region
(passing); 90 % and 95 %; 12 km block-bootstrap intervals (two-sided 95 %).
Reading rule (fixed before computing): if the oracle weights neither bring the failing stratum's block interval to
nominal nor raise its landslide-class coverage to the Italian in-distribution reference (0.86 / 0.917), the failure is
reported as not explained by a change in class proportions alone.

Gates: assert_baseline(); with w = 1 the weighted threshold reproduces the Mondrian low-tercile q_hat and coverage
(results/mondrian_slope_stratified.csv via mondrian()) exactly.
Output: results/rev1_wp10_label_shift.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, mondrian, tercile_cutpoints, assign_bin, csv_roundtrip,
                         ALPHAS)

assert_baseline()
N_BOOT = 10000
REF_LANDSLIDE = {0.9: 0.86, 0.95: 0.917}          # Italy test, low-slope landslides (Section 4.2)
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


def weighted_qhat(scores, y_cal, w, y_cand, alpha, convention='pipeline'):
    """(1-alpha) quantile of the weighted calibration distribution with a test point of label y_cand at +inf.
    'textbook': the first sorted score whose normalized cumulative weight reaches 1 - alpha (with w = 1 this is the
    ceil((n+1)(1-alpha))-th smallest score). 'pipeline': one rank higher, which is what conformal_qhat()
    (np.quantile at level ceil((n+1)(1-alpha))/n, method='higher') returns with w = 1; used so that the unweighted
    variant reproduces the committed results."""
    o = np.argsort(scores, kind='stable')
    s, wi = scores[o], w[y_cal[o]]
    cum = np.cumsum(wi) / (wi.sum() + w[y_cand])
    k = int(np.searchsorted(cum, 1 - alpha - 1e-12))     # first index with cum >= 1 - alpha
    if k >= len(s):
        return np.inf
    return s[min(k + 1, len(s) - 1)] if convention == 'pipeline' else s[k]


def bbse_weights(proba_cal, y_cal, proba_target):
    yhat_s = (proba_cal[:, 1] >= 0.5).astype(int)
    C = np.array([[np.mean((yhat_s == i) & (y_cal == j)) for j in (0, 1)] for i in (0, 1)])
    mu = np.array([np.mean((proba_target[:, 1] >= 0.5) == i) for i in (0, 1)])
    w = np.linalg.solve(C, mu)
    return np.clip(w, 0, None), C, mu


runs = {sch: run_scheme(sch) for sch in ('per_region', 'hybrid')}
rows = []
CELLS = (('per_region', 'Indonesia', 'failing'), ('hybrid', 'Washington', 'failing'),
         ('hybrid', 'Indonesia', 'passing'), ('per_region', 'Washington', 'passing'))
for sch, ds, status in CELLS:
    run = runs[sch]
    mond, covd, bins = mondrian(run)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    cm = assign_bin(run['cal_slope'], c1, c2) == 'low'
    sc, yc, pc = run['scores_cal'][cm], run['cal_y'][cm].astype(int), run['proba_cal'][cm]
    s = run['sets'][ds]
    m = bins[ds] == 'low'
    y = s['y'][m].astype(int)
    p1 = csv_roundtrip(s['proba'][:, 1])[m]
    blk = block_ids(ds, s['df']['id'].values[m], 12000)
    pi_s = np.array([1 - yc.mean(), yc.mean()])
    pi_t = np.array([1 - y.mean(), y.mean()])
    w_bbse, C, mu = bbse_weights(pc, yc, s['proba'][m])
    variants = {'unweighted': np.ones(2), 'oracle': pi_t / pi_s, 'bbse': w_bbse}
    for alpha in ALPHAS:
        nom = round(1 - alpha, 2)
        for name, w in variants.items():
            q = {k: weighted_qhat(sc, yc, w, k, alpha) for k in (0, 1)}
            inc0, inc1 = (1 - p1) >= 1 - q[0], p1 >= 1 - q[1]
            cov = np.where(y == 1, inc1, inc0)
            qt = {k: weighted_qhat(sc, yc, w, k, alpha, 'textbook') for k in (0, 1)}
            cov_tb = np.where(y == 1, p1 >= 1 - qt[1], (1 - p1) >= 1 - qt[0])
            if name == 'unweighted':                     # gate: equals the committed Mondrian low tercile
                ref = mond[(mond.dataset == ds) & (mond.bin == 'low') & np.isclose(mond.nominal, nom)].iloc[0]
                assert q[0] == q[1] == ref.q_hat, f'q_hat gate {sch} {ds} {nom}'
                assert (cov == covd[(ds, int(round(nom * 100)))][m]).all(), f'coverage gate {sch} {ds} {nom}'
            bt, nb = block_boot(cov.astype(float), blk)
            rows.append(dict(scheme=sch, region=ds, status=status, nominal=nom, weights=name,
                             w0=w[0], w1=w[1], pi_s_landslide=pi_s[1], pi_t_landslide=pi_t[1],
                             pi_t_landslide_est=pi_s[1] * w[1] if name == 'bbse' else np.nan,
                             q0=q[0], q1=q[1], n=len(y), n_landslide=int(y.sum()), n_blocks=nb,
                             coverage=cov.mean(), block_ci_lo=np.percentile(bt, 2.5), block_ci_hi=np.percentile(bt, 97.5),
                             landslide_cov=cov[y == 1].mean(), nonlandslide_cov=cov[y == 0].mean(),
                             coverage_textbook=cov_tb.mean(), landslide_cov_textbook=cov_tb[y == 1].mean(),
                             singleton=((inc0.astype(int) + inc1.astype(int)) == 1).mean(),
                             empty=((inc0.astype(int) + inc1.astype(int)) == 0).mean()))
print('gates passed: unweighted variant reproduces the committed Mondrian low-tercile thresholds and coverage')
R = pd.DataFrame(rows)
R.to_csv('results/rev1_wp10_label_shift.csv', index=False)
pd.set_option('display.width', 250)
print(R[['scheme', 'region', 'status', 'nominal', 'weights', 'w0', 'w1', 'pi_t_landslide', 'pi_t_landslide_est',
         'coverage', 'block_ci_lo', 'block_ci_hi', 'landslide_cov', 'nonlandslide_cov', 'coverage_textbook',
         'landslide_cov_textbook', 'singleton', 'empty']]
      .round(3).to_string(index=False))

print('\nReading rule (oracle, failing cells):')
for (sch, ds), g in R[(R.status == 'failing') & (R.weights == 'oracle')].groupby(['scheme', 'region']):
    for _, r in g.iterrows():
        to_nom = r.block_ci_hi >= r.nominal
        ls_ok = r.landslide_cov >= REF_LANDSLIDE[r.nominal]
        verdict = 'not explained by class proportions alone' if not (to_nom or ls_ok) else 'label shift sufficient on >= 1 criterion'
        print(f'  {sch} {ds} {r.nominal:.2f}: interval reaches nominal={to_nom}, landslides >= ref={ls_ok} -> {verdict}')
