"""
Revision-1 self-review round 4, WP9A (pre-registration deviation 10a).

In binary LAC with no empty sets a two-class set always covers, so coverage = 1 - s*e
(s: singleton share, e: share of singletons that miss the true label). For every condition of
results/rev1_wp9_warning_conditions.csv (tercile x region x scheme x level x 21 Italian splits) the drop relative to
the same Italian tercile splits exactly into
    confidence part  = (s_t - s_it) * e_it      (more singletons, at the source error rate)
    error-rate part  = s_t * (e_t - e_it)       (target singletons wrong more often)
Reading rule (fixed before computing): the signal carries information beyond the algebraic link only if the
error-rate part is positive in >= 75 % of the failing conditions (shortfall > 3 points).

Gates: assert_baseline(); recomputed coverage and singleton share equal rev1_wp9_warning_conditions.csv within 1e-9;
no empty sets; 1 - s*e reproduces coverage within 1e-9, with sets rebuilt in the coverage convention (RF tie points; the
size of the convention difference is printed).
Outputs: results/rev1_wp10_warning_decomposition.csv, results/rev1_wp10_warning_decomposition_summary.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, default_model, tercile_cutpoints, assign_bin,
                         conformal_qhat, csv_roundtrip, set_sizes, ALPHAS)

assert_baseline()
DS = ('Italy test', 'Indonesia', 'Washington')
SEEDS = list(range(20)) + [42]
STORED = pd.read_csv('results/rev1_wp9_warning_conditions.csv')


def tercile_stats(run):
    """Per dataset x tercile x level: coverage, singleton share, singleton miss share, empty-set share."""
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    cal_bin = assign_bin(run['cal_slope'], c1, c2)
    out = []
    for name in DS:
        s = run['sets'][name]
        b = assign_bin(s['slope'], c1, c2)
        p1 = csv_roundtrip(s['proba'][:, 1])                # same convention as rev1_common.mondrian
        pt = np.where(s['y'] == 1, p1, 1 - p1)
        for alpha in ALPHAS:
            for lab in ('low', 'mid', 'high'):
                q = conformal_qhat(run['scores_cal'][cal_bin == lab], alpha)
                m = b == lab
                cov = pt[m] >= (1 - q)
                sz = set_sizes(s['proba'][m], q)                 # stored convention (predict_proba columns)
                # sets rebuilt with the coverage convention (p1 after CSV round trip, p0 = 1 - p1), so that
                # membership of the true label and coverage agree exactly at RF tie points
                sz_c = (p1[m] >= (1 - q)).astype(int) + ((1 - p1[m]) >= (1 - q)).astype(int)
                single = sz_c == 1
                out.append(dict(dataset=name, tercile=lab, nominal=1 - alpha, n=int(m.sum()),
                                coverage=cov.mean(), singleton=(sz == 1).mean(), singleton_c=single.mean(),
                                empty_share=(sz_c == 0).mean(), two_class_miss=(~cov & (sz == 2)).sum(),
                                singleton_miss=(single & ~cov).sum() / max(single.sum(), 1)))
    return pd.DataFrame(out)


rows = []
for scheme in ('per_region', 'hybrid'):
    for seed in SEEDS:
        run = run_scheme(scheme, model=default_model(random_state=seed), split_seed=seed)
        T = tercile_stats(run)
        it = T[T.dataset == 'Italy test'].set_index(['tercile', 'nominal'])
        for _, r in T[T.dataset != 'Italy test'].iterrows():
            ref = it.loc[(r.tercile, r.nominal)]
            rows.append(dict(scheme=scheme, seed=seed, region=r.dataset, tercile=r.tercile, nominal=r.nominal, n=r.n,
                             coverage=r.coverage, singleton=r.singleton, singleton_c=r.singleton_c,
                             singleton_italy_c=ref.singleton_c, empty_share=r.empty_share,
                             two_class_miss=r.two_class_miss, e_t=r.singleton_miss,
                             italy_coverage=ref.coverage, singleton_italy=ref.singleton, e_it=ref.singleton_miss,
                             italy_empty_share=ref.empty_share, italy_two_class_miss=ref.two_class_miss))
    print(f'{scheme}: 21 seeds done')
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- gates
key = ['scheme', 'seed', 'region', 'tercile', 'nominal']
M = D.merge(STORED[key + ['coverage', 'singleton', 'singleton_italy', 'italy_coverage']], on=key,
            suffixes=('', '_stored'), validate='one_to_one')
assert len(M) == len(STORED) == 504, len(M)
for c in ('coverage', 'singleton', 'singleton_italy', 'italy_coverage'):
    assert np.allclose(M[c], M[c + '_stored'], atol=1e-9, rtol=0), f'gate {c}'
assert (D.empty_share == 0).all() and (D.italy_empty_share == 0).all(), 'empty sets present'
n_tie = int(D.two_class_miss.sum() + D.italy_two_class_miss.sum())
print(f'tie points: two-class under predict_proba but missed under the coverage convention: {n_tie}')
dmax = max((D.singleton - D.singleton_c).abs().max(), (D.singleton_italy - D.singleton_italy_c).abs().max())
print(f'max |singleton share, stored - coverage convention| = {dmax:.4f}')
assert np.allclose(D.coverage, 1 - D.singleton_c * D.e_t, atol=1e-9), 'identity target'
assert np.allclose(D.italy_coverage, 1 - D.singleton_italy_c * D.e_it, atol=1e-9), 'identity Italy'
print('gates passed: 504 conditions reproduced, no empty sets, coverage = 1 - s*e')

# ---------------------------------------------------------------- decomposition
D['shortfall'] = D.nominal - D.coverage
D['failure'] = D.shortfall > 0.03
D['singleton_excess'] = D.singleton - D.singleton_italy            # as reported (stored convention)
D['singleton_excess_c'] = D.singleton_c - D.singleton_italy_c      # coverage convention, used for the split
D['cov_drop'] = D.italy_coverage - D.coverage
D['confidence_part'] = D.singleton_excess_c * D.e_it
D['error_rate_part'] = D.singleton_c * (D.e_t - D.e_it)
from scipy.stats import spearmanr
print('Spearman excess vs shortfall, stored / coverage convention: '
      f'{spearmanr(D.singleton_excess, D.shortfall).correlation:.3f} / '
      f'{spearmanr(D.singleton_excess_c, D.shortfall).correlation:.3f}')
assert np.allclose(D.cov_drop, D.confidence_part + D.error_rate_part, atol=1e-12)
D.to_csv('results/rev1_wp10_warning_decomposition.csv', index=False)

F = D[D.failure]
share_pos = (F.error_rate_part > 0).mean()
summ = [dict(group='all failing', n=len(F), error_rate_part_positive=share_pos,
             mean_drop=F.cov_drop.mean(), mean_confidence_part=F.confidence_part.mean(),
             mean_error_rate_part=F.error_rate_part.mean(),
             confidence_share_of_drop=F.confidence_part.sum() / F.cov_drop.sum())]
for (sc, rg, tc), g in F.groupby(['scheme', 'region', 'tercile']):
    summ.append(dict(group=f'{sc} {rg} {tc}', n=len(g), error_rate_part_positive=(g.error_rate_part > 0).mean(),
                     mean_drop=g.cov_drop.mean(), mean_confidence_part=g.confidence_part.mean(),
                     mean_error_rate_part=g.error_rate_part.mean(),
                     confidence_share_of_drop=g.confidence_part.sum() / g.cov_drop.sum(),
                     mean_e_t=g.e_t.mean(), mean_e_it=g.e_it.mean()))
S = pd.DataFrame(summ)
S.to_csv('results/rev1_wp10_warning_decomposition_summary.csv', index=False)
pd.set_option('display.width', 200)
print(S.round(3).to_string(index=False))
verdict = 'beyond the algebraic link' if share_pos >= 0.75 else 'largely mechanical confidence indicator'
print(f'\nReading rule: error-rate part positive in {share_pos:.1%} of {len(F)} failing conditions -> {verdict}')
