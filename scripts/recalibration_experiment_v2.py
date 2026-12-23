"""
PART 1 v2: Minimum recalibration experiment, fixed design.

v1 used a single fixed 300-point Indonesia test split (random_state=42),
which happened to land on an atypically well-calibrated subset (baseline
gap +0.0067 instead of the full-set -0.013/-0.015). This version repeats
the whole experiment over 20 different test-set seeds and averages, so
each (calibration_size, nominal_coverage) cell is a mean over
20 test splits x 20 calibration subsamples = 400 evaluations.

Reuses the same persisted model/scaler artifacts and the same
deterministically-reconstructed Italy calibration scores as v1 (unaffected
by the Indonesia test-set seed, since it's purely Italy data).
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42          # Italy split only (unchanged from pipeline_core.py)
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
SIZES = [0, 25, 50, 100, 200]
N_CAL_REPEATS = 20
N_TEST_SEEDS = 20
TEST_SEEDS = list(range(N_TEST_SEEDS))  # 0..19, per instruction
ALPHAS = [(0.10, 0.90), (0.05, 0.95)]
TEST_HOLDOUT_N = 300

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')


def nonconformity(proba_class1, target):
    proba_true = np.where(target == 1, proba_class1, 1 - proba_class1)
    return 1 - proba_true


# ---------------------------------------------------------------------------
# 1. Reconstruct Italy calibration set + its nonconformity scores (unchanged
#    from v1 -- this doesn't depend on the Indonesia test-set seed at all)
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
print()

indo = pd.read_csv('results/indonesia_eval.csv')

# ---------------------------------------------------------------------------
# 2. Outer loop: 20 different Indonesia test-set seeds
#    Inner loop: calibration-size sweep, 20 repeats each
# ---------------------------------------------------------------------------
rows = []
for test_seed in TEST_SEEDS:
    indo_pool, indo_test300 = train_test_split(
        indo, test_size=TEST_HOLDOUT_N, stratify=indo[TARGET], random_state=test_seed
    )
    pool_scores = nonconformity(indo_pool['proba_class1'].values, indo_pool[TARGET].values)
    pool_n = len(indo_pool)

    test_proba_class1 = indo_test300['proba_class1'].values
    test_target = indo_test300[TARGET].values
    test_proba_true = np.where(test_target == 1, test_proba_class1, 1 - test_proba_class1)

    rng = np.random.default_rng(test_seed)  # calibration-subsample rng, keyed to this test seed

    for size in SIZES:
        for rep in range(N_CAL_REPEATS):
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
                    'test_seed': test_seed,
                    'calibration_size_added': size,
                    'cal_repeat': rep,
                    'nominal_coverage': nominal,
                    'q_hat': q_hat,
                    'empirical_coverage': emp_cov,
                })

detail = pd.DataFrame(rows)
print(f'Total evaluations: {len(detail)} (expect {N_TEST_SEEDS} x {len(SIZES)} x {N_CAL_REPEATS} x 2 = '
      f'{N_TEST_SEEDS * len(SIZES) * N_CAL_REPEATS * 2})')
print()

# ---------------------------------------------------------------------------
# 3. Sanity check: baseline (size=0) gap averaged over the 20 test splits,
#    vs. the original full-Indonesia-set gap (-0.013 @ 90%, -0.015 @ 95%)
# ---------------------------------------------------------------------------
baseline = detail[detail['calibration_size_added'] == 0]
print('=== SANITY CHECK: baseline (size=0) gap averaged over 20 test-set seeds ===')
for nominal in [0.90, 0.95]:
    sub = baseline[baseline['nominal_coverage'] == nominal]
    mean_cov = sub['empirical_coverage'].mean()
    std_cov = sub['empirical_coverage'].std()
    gap = mean_cov - nominal
    orig_gap = -0.013055 if nominal == 0.90 else -0.014603
    print(f'nominal={nominal:.2f}: mean_emp_coverage={mean_cov:.4f} (std={std_cov:.4f}), '
          f'gap={gap:+.4f}  |  original full-Indonesia-set gap={orig_gap:+.4f}  '
          f'|  diff={gap - orig_gap:+.4f}')
print()

# ---------------------------------------------------------------------------
# 4. Final aggregated table: mean +/- std over all 400 evaluations per cell
# ---------------------------------------------------------------------------
agg = detail.groupby(['calibration_size_added', 'nominal_coverage'])['empirical_coverage'].agg(
    ['mean', 'std', 'count']
).reset_index()
agg.columns = ['calibration_size_added', 'nominal_coverage', 'mean_empirical_coverage',
               'std_empirical_coverage', 'n_evaluations']
agg['coverage_gap'] = agg['mean_empirical_coverage'] - agg['nominal_coverage']
agg['total_calibration_n'] = agg['calibration_size_added'] + len(scores_cal_italy)
agg['n_test_seeds'] = N_TEST_SEEDS
agg['n_cal_repeats'] = N_CAL_REPEATS

agg = agg.sort_values(['nominal_coverage', 'calibration_size_added']).reset_index(drop=True)

print('=== FINAL RECALIBRATION LEARNING CURVE (mean +/- std over 400 evaluations/cell) ===')
print(agg[['nominal_coverage', 'calibration_size_added', 'total_calibration_n', 'n_evaluations',
           'mean_empirical_coverage', 'std_empirical_coverage', 'coverage_gap']].to_string(index=False))
print()

agg.to_csv('results/recalibration_learning_curve_v2.csv', index=False)
detail.to_csv('results/recalibration_learning_curve_v2_detail.csv', index=False)
print('Saved -> results/recalibration_learning_curve_v2.csv (summary), '
      'results/recalibration_learning_curve_v2_detail.csv (all 4000 raw evaluations)')
