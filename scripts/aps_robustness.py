"""
Task 4: robustness check with a second nonconformity score -- Adaptive
Prediction Sets (APS, Romano et al. 2020), non-randomized variant (per
task spec: no U-randomization term).

APS score(x,y) = cumulative sum of sorted-descending class probabilities,
up to and including true class y's rank in x's own sorted order.

For BINARY classification this has a degenerate closed form worth stating
explicitly before trusting the numbers: with only 2 classes, the cumulative
sum through rank 1 (the argmax class) is just its own probability p_max(x);
the cumulative sum through rank 2 (the argmin class) is ALWAYS p_max+p_min=1
exactly, regardless of x. So every calibration point where the true label
is the model's *less* likely class contributes a score of exactly 1.0.

Reuses the persisted RF model + scalers (same trained model, same Italy
calibration set, as instructed) rather than retraining.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [0.10, 0.05]

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Reconstruct Italy train/cal/test split (verbatim), load persisted model/scalers
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
indonesia_scaler = joblib.load('results/scaler_indonesia.joblib')
assert list(model.classes_) == [0, 1]

X_cal = italy_scaler.transform(ita_cal[FEATURES])
X_test = italy_scaler.transform(ita_test[FEATURES])
X_indo = indonesia_scaler.transform(indonesia[FEATURES])

y_cal = ita_cal[TARGET].values
y_test = ita_test[TARGET].values
y_indo = indonesia[TARGET].values

proba_cal = model.predict_proba(X_cal)
proba_test = model.predict_proba(X_test)
proba_indo = model.predict_proba(X_indo)

# ---------------------------------------------------------------------------
# APS nonconformity score (non-randomized), general K-class formula, applied
# here to K=2. score(x,y) = sum of the sorted-descending probabilities up to
# and including true class y's rank.
# ---------------------------------------------------------------------------
def aps_score(proba, y_true):
    """proba: (n,2) array, y_true: (n,) int array of 0/1. Returns (n,) scores."""
    order = np.argsort(-proba, axis=1)  # descending sort, per row
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    rank_of_true = np.where(order == y_true[:, None])[1]  # position of true class in the sorted order
    scores = cumsum[np.arange(len(y_true)), rank_of_true]
    return scores

scores_cal = aps_score(proba_cal, y_cal)
print(f'APS calibration score distribution: min={scores_cal.min():.4f}, max={scores_cal.max():.4f}, '
      f'fraction exactly 1.0 = {(scores_cal >= 1 - 1e-9).mean():.4f}')
print('(Points scoring exactly 1.0 are those where the true class was NOT the model\'s argmax class, '
      'i.e. the point-prediction error rate on the calibration set.)')
print()

def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')

def aps_prediction_sets(proba, q_hat):
    """Include class y if aps_score(x,y) <= q_hat, for both candidate y in {0,1}."""
    order = np.argsort(-proba, axis=1)
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    # cumsum[:,0] = score if candidate y is the rank-1 (argmax) class
    # cumsum[:,1] = score if candidate y is the rank-2 (argmin) class (always 1.0)
    incl_sorted = cumsum <= q_hat
    # map back from sorted-order inclusion to actual class-0/class-1 inclusion
    incl = np.zeros_like(incl_sorted)
    np.put_along_axis(incl, order, incl_sorted, axis=1)
    return incl

def evaluate(proba, y_true, q_hat):
    incl = aps_prediction_sets(proba, q_hat)
    set_sizes = incl.sum(axis=1)
    covered = incl[np.arange(len(y_true)), y_true.astype(int)]
    return {
        'n_total': len(y_true),
        'n_covered': int(covered.sum()),
        'empirical_coverage': covered.mean(),
        'avg_set_size': set_sizes.mean(),
        'set_size_dist': {s: int((set_sizes == s).sum()) for s in [0, 1, 2]},
    }

results = []
qhats = {}
for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    qhats[alpha] = q_hat
    res_test = evaluate(proba_test, y_test, q_hat)
    res_indo = evaluate(proba_indo, y_indo, q_hat)
    results.append({'nominal_coverage': nominal, 'q_hat': q_hat, 'dataset': 'Italy test (in-distribution)', **res_test})
    results.append({'nominal_coverage': nominal, 'q_hat': q_hat, 'dataset': 'Indonesia (out-of-distribution)', **res_indo})

results_df = pd.DataFrame(results)
results_df['coverage_gap'] = results_df['empirical_coverage'] - results_df['nominal_coverage']

print('=== APS q_hat values ===')
for alpha, q in qhats.items():
    print(f'alpha={alpha:.2f} (nominal {1-alpha:.0%}): q_hat = {q}')
print()

print('=== APS COVERAGE RESULTS ===')
print(results_df[['nominal_coverage', 'dataset', 'n_total', 'n_covered', 'empirical_coverage',
                   'coverage_gap', 'avg_set_size', 'set_size_dist']].to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
italy_rows = results_df[results_df['dataset'] == 'Italy test (in-distribution)']
sanity_ok = (italy_rows['empirical_coverage'] >= italy_rows['nominal_coverage'] - 1e-9).all()
print(f'SANITY CHECK: Italy in-distribution coverage >= nominal at both levels? {sanity_ok}')
if not sanity_ok:
    raise SystemExit('SANITY CHECK FAILED -- STOPPING, do not trust Indonesia numbers.')
print('SANITY CHECK PASSED.')
print()

# Flag the degenerate-APS-in-binary-classification finding explicitly if it occurred
if all(abs(q - 1.0) < 1e-9 for q in qhats.values()):
    print('*** IMPORTANT CAVEAT ***')
    print('Both q_hat values equal exactly 1.0. Under non-randomized APS in binary')
    print('classification, this means EVERY point (both regions, both nominal levels)')
    print('gets BOTH classes in its prediction set -- coverage is trivially 100% and')
    print('average set size is exactly 2.0. This happens because the point-prediction')
    print('error rate on the Italy calibration set (~36%) exceeds (1 - alpha) for both')
    print('alpha=0.10 and alpha=0.05, so the (1-alpha) quantile of APS scores falls')
    print('inside the block of calibration points that score exactly 1.0 (i.e., every')
    print('misclassified calibration point). This is a known limitation of the')
    print('non-randomized APS variant specifically in the 2-class case, not a bug --')
    print('the randomized version (with the U*pi term) would break this degeneracy,')
    print('but was explicitly out of scope for this check per the task spec.')
    print('This result is a genuine, reportable finding: it explains why LAC (not APS)')
    print('was this project\'s primary nonconformity score choice for a binary problem.')
    print()

results_df.to_csv('results/aps_robustness_coverage.csv', index=False)

# ---------------------------------------------------------------------------
# Side-by-side: LAC gap vs APS gap, both nominal levels
# ---------------------------------------------------------------------------
lac_cov = pd.read_csv('results/coverage_results.csv')
lac_indo = lac_cov[lac_cov['dataset'] == 'Indonesia (out-of-distribution)'][['nominal_coverage', 'coverage_gap']]
lac_indo = lac_indo.rename(columns={'coverage_gap': 'LAC_gap'})
aps_indo = results_df[results_df['dataset'] == 'Indonesia (out-of-distribution)'][['nominal_coverage', 'coverage_gap']]
aps_indo = aps_indo.rename(columns={'coverage_gap': 'APS_gap'})
compare = lac_indo.merge(aps_indo, on='nominal_coverage')

print('=== LAC vs APS: Indonesia coverage gap comparison ===')
print(compare.to_string(index=False))
print()
print('Saved -> results/aps_robustness_coverage.csv')
