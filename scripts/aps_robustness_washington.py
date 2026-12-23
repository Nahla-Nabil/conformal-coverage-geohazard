"""
Development-plan item D: Washington extension of aps_robustness.py.

q_hat under APS is computed ENTIRELY from the Italy calibration set's own
scores (see aps_robustness.py) -- it does not depend on which
out-of-distribution region gets evaluated. Since that calibration set and
its ~36-40% point-prediction error rate are unchanged, the same degeneracy
already documented for Indonesia (q_hat=1.0 exactly at both nominal levels,
trivial 100% coverage, average set size 2.0) is EXPECTED to reproduce
identically for Washington -- this script confirms that empirically rather
than asserting it, and reports it as a completeness check, not a new
methodological finding.

Reuses results/aps_robustness.py's persisted q_hat values (recomputed here
via the identical Italy calibration reconstruction, not retyped) and
thirdregion_eval.csv's existing proba_class1 column (already computed by
the same trained model in pipeline_core.py) -- avoids reloading the model/
scaler a second time since this project already has that probability
column on disk.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [0.10, 0.05]

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Reconstruct Italy calibration set (verbatim, identical to aps_robustness.py)
# and its APS q_hat -- unchanged by which OOD region is evaluated.
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

import joblib
model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
assert list(model.classes_) == [0, 1]
X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)


def aps_score(proba, y_true):
    order = np.argsort(-proba, axis=1)
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    rank_of_true = np.where(order == y_true[:, None])[1]
    return cumsum[np.arange(len(y_true)), rank_of_true]


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


scores_cal = aps_score(proba_cal, y_cal)
qhats = {alpha: conformal_qhat(scores_cal, alpha) for alpha in ALPHAS}
print('=== APS q_hat values (Italy calibration only -- same for every OOD region) ===')
for alpha, q in qhats.items():
    print(f'alpha={alpha:.2f} (nominal {1-alpha:.0%}): q_hat = {q}')
print()

# ---------------------------------------------------------------------------
# Washington evaluation -- reuse the already-computed proba_class1 column
# ---------------------------------------------------------------------------
wa = pd.read_csv('results/thirdregion_eval.csv')
proba_wa = np.column_stack([1 - wa['proba_class1'].values, wa['proba_class1'].values])
y_wa = wa[TARGET].values


def aps_prediction_sets(proba, q_hat):
    order = np.argsort(-proba, axis=1)
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    incl_sorted = cumsum <= q_hat
    incl = np.zeros_like(incl_sorted)
    np.put_along_axis(incl, order, incl_sorted, axis=1)
    return incl


def evaluate(proba, y_true, q_hat):
    incl = aps_prediction_sets(proba, q_hat)
    set_sizes = incl.sum(axis=1)
    covered = incl[np.arange(len(y_true)), y_true.astype(int)]
    return {
        'n_total': len(y_true), 'n_covered': int(covered.sum()),
        'empirical_coverage': covered.mean(), 'avg_set_size': set_sizes.mean(),
        'set_size_dist': {s: int((set_sizes == s).sum()) for s in [0, 1, 2]},
    }


results = []
for alpha in ALPHAS:
    nominal = 1 - alpha
    res_wa = evaluate(proba_wa, y_wa, qhats[alpha])
    results.append({'nominal_coverage': nominal, 'q_hat': qhats[alpha], 'dataset': 'Washington (out-of-distribution)', **res_wa})

results_df = pd.DataFrame(results)
results_df['coverage_gap'] = results_df['empirical_coverage'] - results_df['nominal_coverage']

print('=== APS COVERAGE RESULTS, WASHINGTON ===')
print(results_df[['nominal_coverage', 'dataset', 'n_total', 'n_covered', 'empirical_coverage',
                   'coverage_gap', 'avg_set_size', 'set_size_dist']].to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Confirm the expected degeneracy reproduces (not assumed)
# ---------------------------------------------------------------------------
degenerate = all(abs(q - 1.0) < 1e-9 for q in qhats.values())
if degenerate:
    trivial_wa = all(abs(r['empirical_coverage'] - 1.0) < 1e-9 and abs(r['avg_set_size'] - 2.0) < 1e-9
                      for r in results)
    print(f'q_hat degenerate at both levels (as already established for Indonesia): {degenerate}')
    print(f'Washington reproduces the same trivial 100% coverage / set-size-2.0 result: {trivial_wa}')
    if not trivial_wa:
        raise SystemExit('UNEXPECTED -- q_hat is degenerate but Washington did NOT get trivial coverage. '
                          'STOPPING, this contradicts the documented mechanism. Investigate before trusting.')
    print('Confirms the degeneracy is a property of the Italy calibration set/model (point-prediction '
          'error rate exceeding 1-alpha), not specific to Indonesia -- extends with zero new information '
          'to a third OOD region, exactly as the underlying mechanism predicts.')
else:
    print('q_hat NOT degenerate -- this differs from the already-documented Indonesia/Italy-only result. '
          'Investigate before reporting anything from this run.')

results_df.to_csv('results/aps_robustness_coverage_washington.csv', index=False)
print('\nSaved -> results/aps_robustness_coverage_washington.csv')
