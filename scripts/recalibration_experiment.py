"""
PART 1: Minimum recalibration experiment.

Question: how many Indonesia samples added to the (Italy) calibration set
are needed to restore valid coverage on Indonesia?

Reuses persisted artifacts (rf_model_italy.joblib, scaler_italy.joblib,
results/indonesia_eval.csv) rather than retraining anything. The Italy
train/calibration/test split is reconstructed deterministically (same
RANDOM_STATE, same train_test_split calls as pipeline_core.py) purely to
recover the Italy calibration set's nonconformity scores, which were not
persisted as a standalone array previously.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
SIZES = [0, 25, 50, 100, 200]
N_REPEATS = 20
ALPHAS = [(0.10, 0.90), (0.05, 0.95)]
TEST_HOLDOUT_N = 300

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration set + its nonconformity scores
#    (identical split logic to pipeline_core.py; loads the persisted model
#    and Italy scaler rather than retraining)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')

X_cal = italy_scaler.transform(ita_cal[FEATURES])
y_cal = ita_cal[TARGET].values
proba_cal = model.predict_proba(X_cal)
assert list(model.classes_) == [0, 1]
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal_italy = 1 - proba_true_cal
print(f'Reconstructed Italy calibration set: n={len(scores_cal_italy)} (expect 1104)')

# ---------------------------------------------------------------------------
# 2. Fixed Indonesia test hold-out (300, stratified) -- never used for calibration
# ---------------------------------------------------------------------------
indo = pd.read_csv('results/indonesia_eval.csv')
indo_pool, indo_test300 = train_test_split(
    indo, test_size=TEST_HOLDOUT_N, stratify=indo[TARGET], random_state=RANDOM_STATE
)
print(f'Indonesia fixed test hold-out: n={len(indo_test300)} '
      f'(positive rate {indo_test300[TARGET].mean():.4f})')
print(f'Indonesia remaining pool for calibration sampling: n={len(indo_pool)} '
      f'(positive rate {indo_pool[TARGET].mean():.4f})')
print()

# nonconformity score of the true class for every Indonesia pool / test point
def nonconformity(proba_class1, target):
    proba_true = np.where(target == 1, proba_class1, 1 - proba_class1)
    return 1 - proba_true

pool_scores = nonconformity(indo_pool['proba_class1'].values, indo_pool[TARGET].values)
pool_n = len(indo_pool)

test_proba_class1 = indo_test300['proba_class1'].values
test_target = indo_test300[TARGET].values
test_proba_true = np.where(test_target == 1, test_proba_class1, 1 - test_proba_class1)

# ---------------------------------------------------------------------------
# 3. Learning curve: at each calibration-add size, 20 repeats of random
#    Indonesia subsets pooled into the Italy calibration scores.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
rows = []
for size in SIZES:
    for rep in range(N_REPEATS):
        if size == 0:
            added_scores = np.empty(0)
        else:
            idx = rng.choice(pool_n, size=size, replace=False)
            added_scores = pool_scores[idx]
        pooled_scores = np.concatenate([scores_cal_italy, added_scores])

        for alpha, nominal in ALPHAS:
            q_hat = conformal_qhat(pooled_scores, alpha)
            covered = test_proba_true >= (1 - q_hat)
            emp_cov = covered.mean()
            rows.append({
                'calibration_size_added': size,
                'repeat': rep,
                'nominal_coverage': nominal,
                'q_hat': q_hat,
                'empirical_coverage': emp_cov,
            })

detail = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 4. Aggregate: mean +/- std empirical coverage per (size, nominal level)
# ---------------------------------------------------------------------------
agg = detail.groupby(['calibration_size_added', 'nominal_coverage'])['empirical_coverage'].agg(
    ['mean', 'std']
).reset_index()
agg.columns = ['calibration_size_added', 'nominal_coverage', 'mean_empirical_coverage', 'std_empirical_coverage']
agg['coverage_gap'] = agg['mean_empirical_coverage'] - agg['nominal_coverage']
agg['n_repeats'] = N_REPEATS
agg['n_test'] = TEST_HOLDOUT_N
agg['total_calibration_n'] = agg['calibration_size_added'] + len(scores_cal_italy)

agg = agg.sort_values(['nominal_coverage', 'calibration_size_added']).reset_index(drop=True)

print('=== RECALIBRATION LEARNING CURVE (mean +/- std over 20 repeats) ===')
print(agg[['nominal_coverage', 'calibration_size_added', 'total_calibration_n',
           'mean_empirical_coverage', 'std_empirical_coverage', 'coverage_gap']].to_string(index=False))
print()

# Reference: original Italy-test noise band from the core pipeline (n=1104 test)
noise_band = (0.007, 0.015)
print(f'Reference: original Italy-test coverage_gap noise band ~ {noise_band}')
for nominal in [0.90, 0.95]:
    sub = agg[agg['nominal_coverage'] == nominal]
    within = sub[(sub['coverage_gap'] >= -noise_band[1]) & (sub['coverage_gap'] <= noise_band[1])]
    # report smallest size where the gap first falls within +/- upper noise band, and stays reasonable
    print(f'nominal={nominal:.2f}:')
    for _, r in sub.iterrows():
        flag = 'within +/-0.015 band' if abs(r['coverage_gap']) <= noise_band[1] else ''
        print(f"  size_added={int(r['calibration_size_added']):4d}  gap={r['coverage_gap']:+.4f}  {flag}")
print()

agg.to_csv('results/recalibration_learning_curve.csv', index=False)
detail.to_csv('results/recalibration_learning_curve_detail.csv', index=False)
print('Saved -> results/recalibration_learning_curve.csv (summary), '
      'results/recalibration_learning_curve_detail.csv (all 200 raw repeats)')
