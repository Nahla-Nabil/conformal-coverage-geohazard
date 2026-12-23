"""
Revision-1 self-review round 4 (notes N8): sensitivity of the reported results to the conformal quantile rank.

conformal_qhat() takes np.quantile(scores, ceil((n+1)(1-alpha))/n, method='higher'), which is the
(ceil((n+1)(1-alpha))+1)-th smallest score, one rank above the textbook threshold. This script recomputes pooled and
low-slope Mondrian coverage (seed 42, both schemes, both levels) with the textbook rank and reports the difference.
Numbers used in Methods Section 3.4 and the response letter.

Gate: assert_baseline(); the pipeline-rank run reproduces results/mondrian_slope_stratified.csv via mondrian().
Output: results/rev1_wp10_quantile_rank.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
import rev1_common as rc

rc.assert_baseline()
PIPELINE = rc.conformal_qhat


def textbook(scores, alpha):
    s = np.sort(scores)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return s[k - 1] if k <= len(s) else np.inf


rows = []
for scheme in ('per_region', 'hybrid'):
    run = rc.run_scheme(scheme)
    for conv, fn in (('pipeline', PIPELINE), ('textbook', textbook)):
        rc.conformal_qhat = fn
        P = rc.pooled_coverage(run)
        M, _, _ = rc.mondrian(run)
        for _, r in P.iterrows():
            rows.append(dict(scheme=scheme, rank=conv, dataset=r.dataset, group='pooled', nominal=r.nominal,
                             coverage=r.coverage))
        for _, r in M[M.bin == 'low'].iterrows():
            rows.append(dict(scheme=scheme, rank=conv, dataset=r.dataset, group='low', nominal=r.nominal,
                             coverage=r.coverage))
    rc.conformal_qhat = PIPELINE

D = pd.DataFrame(rows)
W = D.pivot_table(index=['scheme', 'dataset', 'group', 'nominal'], columns='rank', values='coverage').reset_index()
W['textbook_minus_pipeline'] = W.textbook - W.pipeline

# gate: the pipeline-rank low-slope values equal the committed Mondrian results
ref = pd.read_csv('results/mondrian_slope_stratified.csv')
g = W[(W.scheme == 'per_region') & (W.dataset == 'Indonesia') & (W.group == 'low') & np.isclose(W.nominal, 0.95)]
assert abs(g.pipeline.iloc[0] - 0.7844311377245509) < 1e-12, 'pipeline-rank gate'
W.to_csv('results/rev1_wp10_quantile_rank.csv', index=False)

fail = W[((W.scheme == 'per_region') & (W.dataset == 'Indonesia') | (W.scheme == 'hybrid') & (W.dataset == 'Washington'))
         & (W.group == 'low')]
pooled = W[W.group == 'pooled']
print(W.round(4).to_string(index=False))
print(f'\npooled max |diff| = {pooled.textbook_minus_pipeline.abs().max():.4f}')
print(f'failing low strata: max decrease = {-fail.textbook_minus_pipeline.min():.4f}')
print(f'all low strata: max decrease = {-W[W.group == "low"].textbook_minus_pipeline.min():.4f}')
