"""
Revision-1 content round (pre-registration deviation 9).

(a) Shift-type diagnostics, per harmonization scheme and target region (seed 42, main model):
    - covariate shift: 5-fold cross-validated domain-classifier AUC (logistic regression and histogram gradient
      boosting) separating Italian calibration+test features from target features, as the model sees them (scaled),
      pooled and within the low-slope stratum;
    - change in P(y|x) within the low-slope stratum: landslide share, mean predicted landslide probability, their gap,
      Brier score and AUC, for the Italian test set and each target region.
(b) Label-free warning signal over 21 Italian splits (seeds 0-19, 42; seed drives split and forest, as
    scripts/rev1_multiseed_crossed.py): for every slope tercile x target region x scheme x nominal level, singleton
    excess = target singleton rate - Italian test singleton rate in the same tercile (same seed and thresholds), against
    coverage shortfall = nominal - coverage. Reading rule fixed in revision/preregistration.md (deviation 9).
Gates: seed-42 Mondrian coverage equals results/mondrian_slope_stratified.csv (via assert_baseline and a direct check of
the low tercile); seed-42 singleton rates equal Table S10 (per-region Indonesia low 0.904 at 95 %).
Outputs: results/rev1_wp9_shift_types.csv, results/rev1_wp9_warning_conditions.csv, results/rev1_wp9_warning_summary.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, mondrian, default_model, tercile_cutpoints, assign_bin,
                         load_regions, split_italy, hybrid_regions, FEATURES, RANDOM_STATE)

assert_baseline()
DS = ('Italy test', 'Indonesia', 'Washington')


# ------------------------------------------------------------------ (a) shift types
def scaled_features(scheme):
    """Italian (cal+test) and target feature matrices exactly as run_pipeline presents them to the model."""
    it, ind, wa = load_regions()
    if scheme == 'hybrid':
        it, ind, wa = hybrid_regions(it, ind, wa)
    tr, cal, te = split_italy(it)
    sc = StandardScaler().fit(tr[FEATURES])
    src = np.vstack([sc.transform(cal[FEATURES]), sc.transform(te[FEATURES])])
    src_slope = np.r_[cal['slope'].values, te['slope'].values]
    out = {}
    for name, d in (('Indonesia', ind), ('Washington', wa)):
        if scheme == 'per_region':
            X = StandardScaler().fit(d[FEATURES]).transform(d[FEATURES])
        else:
            X = sc.transform(d[FEATURES])
        out[name] = (X, d['slope'].values)
    return src, src_slope, out


def domain_auc(A, B, model):
    X = np.vstack([A, B])
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    w = np.where(y == 1, len(A) / len(B), 1.0)  # balance the classes
    p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                          method='predict_proba', params={'sample_weight': w})[:, 1]
    return roc_auc_score(y, p)


shift_rows = []
for scheme in ('per_region', 'hybrid'):
    run = run_scheme(scheme)
    c1, c2 = tercile_cutpoints(run['cal_slope'])
    src, src_slope, tgt = scaled_features(scheme)
    s_low = assign_bin(src_slope, c1, c2) == 'low'
    st = run['sets']['Italy test']
    lt = assign_bin(st['slope'], c1, c2) == 'low'
    ref = dict(share=st['y'][lt].mean(), pred=st['proba'][lt, 1].mean())
    for name in ('Indonesia', 'Washington'):
        X, slope = tgt[name]
        t_low = assign_bin(slope, c1, c2) == 'low'
        s = run['sets'][name]
        y, p = np.asarray(s['y']), s['proba'][:, 1]
        lo = assign_bin(s['slope'], c1, c2) == 'low'
        assert (lo == t_low).all()
        shift_rows.append(dict(
            scheme=scheme, region=name,
            domain_auc_logistic=domain_auc(src, X, LogisticRegression(max_iter=1000)),
            domain_auc_boosting=domain_auc(src, X, HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            domain_auc_boosting_low=domain_auc(src[s_low], X[t_low], HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            low_share_italy=ref['share'], low_pred_italy=ref['pred'],
            low_share_target=y[lo].mean(), low_pred_target=p[lo].mean(),
            low_brier_italy=brier_score_loss(st['y'][lt], st['proba'][lt, 1]), low_brier_target=brier_score_loss(y[lo], p[lo]),
            low_auc_italy=roc_auc_score(st['y'][lt], st['proba'][lt, 1]), low_auc_target=roc_auc_score(y[lo], p[lo])))
    print(f'(a) {scheme} done')
A = pd.DataFrame(shift_rows)
A['low_gap_target'] = A.low_share_target - A.low_pred_target
A['low_gap_italy'] = A.low_share_italy - A.low_pred_italy
A.to_csv('results/rev1_wp9_shift_types.csv', index=False)

# ------------------------------------------------------------------ (b) warning signal over 21 splits
SEEDS = list(range(20)) + [42]
rows = []
for scheme in ('per_region', 'hybrid'):
    for seed in SEEDS:
        run = run_scheme(scheme, model=default_model(random_state=seed), split_seed=seed)
        mond, cov, bins = mondrian(run, datasets=DS)
        if seed == 42:
            g = mond[(mond.dataset == 'Indonesia') & (mond.bin == 'low')].set_index('nominal')
            if scheme == 'per_region':
                assert abs(g.loc[0.95, 'coverage'] - 0.7844311377245509) < 1e-12, 'coverage gate'
                assert round(g.loc[0.95, 'singleton_rate'], 3) == 0.904, 'singleton gate'
        it = mond[mond.dataset == 'Italy test'].set_index(['bin', 'nominal'])
        for _, r in mond[mond.dataset != 'Italy test'].iterrows():
            ref = it.loc[(r.bin, r.nominal)]
            rows.append(dict(scheme=scheme, seed=seed, region=r.dataset, tercile=r.bin, nominal=r.nominal, n=r.n,
                             coverage=r.coverage, shortfall=r.nominal - r.coverage,
                             singleton=r.singleton_rate, singleton_italy=ref.singleton_rate,
                             singleton_excess=r.singleton_rate - ref.singleton_rate,
                             italy_coverage=ref.coverage))
    print(f'(b) {scheme}: 21 seeds done')
B = pd.DataFrame(rows)
B['failure'] = B.shortfall > 0.03
B.to_csv('results/rev1_wp9_warning_conditions.csv', index=False)


def evaluate(d, label):
    rho = spearmanr(d.singleton_excess, d.shortfall).correlation
    auc = roc_auc_score(d.failure, d.singleton_excess) if d.failure.nunique() == 2 else np.nan
    return dict(subset=label, n_conditions=len(d), n_failures=int(d.failure.sum()), spearman_rho=rho, auc_failure=auc)


summ = [evaluate(B, 'all')]
for reg in ('Indonesia', 'Washington'):
    summ.append(evaluate(B[B.region != reg], f'leave out {reg}'))
    summ.append(evaluate(B[B.region == reg], f'only {reg}'))
for sch in ('per_region', 'hybrid'):
    summ.append(evaluate(B[B.scheme != sch], f'leave out {sch}'))
for nom in (0.90, 0.95):
    summ.append(evaluate(B[np.isclose(B.nominal, nom)], f'nominal {nom}'))
S = pd.DataFrame(summ)
S['useful_by_rule'] = (S.spearman_rho >= 0.5) & (S.auc_failure >= 0.80)
S.to_csv('results/rev1_wp9_warning_summary.csv', index=False)

pd.set_option('display.width', 250)
print(A.round(3).to_string(index=False))
print(S.round(3).to_string(index=False))
print(B.groupby(['scheme', 'region', 'tercile', 'nominal'])[['coverage', 'singleton', 'singleton_italy', 'singleton_excess']]
      .mean().round(3).to_string())
