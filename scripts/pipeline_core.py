"""
Core experiment pipeline: train on Italy, split-conformal calibrate on Italy,
evaluate empirical coverage in-distribution (Italy test) vs out-of-distribution
(Indonesia, Washington) at 90% and 95% nominal coverage.

Third-region (Washington) extension: reads the 3-region combined file
(data/combined_common4_predictors_3region.csv) instead of the original
2-region file. Italy and Indonesia rows are copied into that file unchanged
(same rows, same order -- only Washington rows are appended), so the Italy
train/cal/test splits and Indonesia evaluation are expected to reproduce the
already-committed results/coverage_results.csv numbers exactly. This is
verified below as an explicit, automated Gate 4 regression check (comparing
against the git-committed HEAD version of that file) before anything is
overwritten -- not a manual eyeball diff.

Features (4 common predictors agreed with user): slope, curvature, northness, eastness
Target: presence1 (Italy) / lslpts (Indonesia) / USGS landslide inventory (Washington),
unified as 'target' in the combined CSV.

NOTE on splitting: the user specified "train 70% / calibration 30%" for Italy, but
also asked for evaluation on a "held-out Italy test set" distinct from calibration.
Testing coverage on the same points used to derive the conformal threshold would be
close to tautological (the threshold is chosen from those exact scores), so this
script resolves the ambiguity by splitting Italy 70% train / 15% calibration / 15%
test (i.e. the remaining 30% is split evenly into calibration and test). Flagged
back to the user alongside the results.

NOTE on scaling: curvature has a ~22x larger std in Indonesia than Italy (raw point
sample of profile curvature vs. slope-unit average of total curvature -- different
statistic, different spatial support, as previously flagged). Per user instruction,
features are standardized SEPARATELY per region: Italy's scaler is fit on the Italy
TRAIN split only (and applied to Italy train/cal/test); Indonesia gets its own
scaler fit on the full Indonesia set. This removes pure scale artifacts but also
means the experiment is no longer sensitive to marginal covariate shift in scale --
only to shifts in shape/correlation/label mechanism. This is a deliberate modeling
choice, not a neutral default -- flagged back to the user.
"""

import io
import json
import subprocess
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [0.10, 0.05]  # -> 90%, 95% nominal coverage

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# 1. Load combined data, split by region
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors_3region.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)
washington = df[df['region'] == 'USA-WA'].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. Split Italy: 70% train / 15% calibration / 15% test, stratified by target
# ---------------------------------------------------------------------------
ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

print('=== SPLIT SIZES (Italy) ===')
print(f'train      : {len(ita_train):5d}  (positive rate {ita_train[TARGET].mean():.4f})')
print(f'calibration: {len(ita_cal):5d}  (positive rate {ita_cal[TARGET].mean():.4f})')
print(f'test       : {len(ita_test):5d}  (positive rate {ita_test[TARGET].mean():.4f})')
print(f'Indonesia  : {len(indonesia):5d}  (positive rate {indonesia[TARGET].mean():.4f})')
print(f'Washington : {len(washington):5d}  (positive rate {washington[TARGET].mean():.4f})')
print()

# ---------------------------------------------------------------------------
# 3. Standardize -- separately per region (per user instruction)
# ---------------------------------------------------------------------------
italy_scaler = StandardScaler().fit(ita_train[FEATURES])
X_train = italy_scaler.transform(ita_train[FEATURES])
X_cal = italy_scaler.transform(ita_cal[FEATURES])
X_test = italy_scaler.transform(ita_test[FEATURES])

indonesia_scaler = StandardScaler().fit(indonesia[FEATURES])
X_indo = indonesia_scaler.transform(indonesia[FEATURES])

# Washington: own scaler fit on the full Washington set, same convention as
# Indonesia (a pure eval/OOD region, never mixed with Italy's train-only scaler).
washington_scaler = StandardScaler().fit(washington[FEATURES])
X_wa = washington_scaler.transform(washington[FEATURES])

y_train = ita_train[TARGET].values
y_cal = ita_cal[TARGET].values
y_test = ita_test[TARGET].values
y_indo = indonesia[TARGET].values
y_wa = washington[TARGET].values

# ---------------------------------------------------------------------------
# 4. Model selection: 5-fold CV Brier score on Italy train, LR vs RF
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)

lr_proba_cv = cross_val_predict(lr, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
rf_proba_cv = cross_val_predict(rf, X_train, y_train, cv=cv, method='predict_proba')[:, 1]

lr_brier = brier_score_loss(y_train, lr_proba_cv)
rf_brier = brier_score_loss(y_train, rf_proba_cv)

print('=== MODEL SELECTION (5-fold CV Brier score on Italy train, lower=better) ===')
print(f'Logistic Regression : {lr_brier:.5f}')
print(f'Random Forest        : {rf_brier:.5f}')

if lr_brier <= rf_brier:
    chosen_name = 'Logistic Regression'
    model = lr
else:
    chosen_name = 'Random Forest'
    model = rf
print(f'--> chosen model: {chosen_name}')
print()

# Refit chosen model on the full Italy train set
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 5. Split conformal calibration (LAC / Sadinle et al. 2019 nonconformity score)
#    score(x, y) = 1 - phat(y | x)
#    q_hat = quantile(scores, ceil((n+1)(1-alpha))/n), interpolation='higher'
#    Prediction set C(x) = { y : phat(y|x) >= 1 - q_hat }
# ---------------------------------------------------------------------------
proba_cal = model.predict_proba(X_cal)  # columns correspond to model.classes_
classes = model.classes_  # should be [0, 1]
assert list(classes) == [0, 1], f'unexpected class order: {classes}'

# nonconformity score of the TRUE class for each calibration point
proba_true_cal = proba_cal[np.arange(len(y_cal)), y_cal.astype(int)]
scores_cal = 1 - proba_true_cal

def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return np.quantile(scores, q_level, method='higher')

def prediction_sets(proba, q_hat):
    """proba: (n_samples, 2) array for classes [0,1]. Returns boolean (n,2) inclusion mask."""
    return proba >= (1 - q_hat)

def evaluate(proba, y_true, q_hat):
    incl = prediction_sets(proba, q_hat)  # (n,2) bool, col0=class0 incl, col1=class1 incl
    set_sizes = incl.sum(axis=1)
    covered = incl[np.arange(len(y_true)), y_true.astype(int)]
    empirical_coverage = covered.mean()
    avg_set_size = set_sizes.mean()
    n_covered = covered.sum()
    n_total = len(y_true)
    size_dist = {s: int((set_sizes == s).sum()) for s in [0, 1, 2]}
    return {
        'n_total': n_total,
        'n_covered': int(n_covered),
        'empirical_coverage': empirical_coverage,
        'avg_set_size': avg_set_size,
        'set_size_dist': size_dist,
    }

proba_test = model.predict_proba(X_test)
proba_indo = model.predict_proba(X_indo)
proba_wa = model.predict_proba(X_wa)

results = []
for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)

    res_test = evaluate(proba_test, y_test, q_hat)
    res_indo = evaluate(proba_indo, y_indo, q_hat)

    results.append({
        'nominal_coverage': nominal,
        'q_hat': q_hat,
        'dataset': 'Italy test (in-distribution)',
        **res_test,
    })
    results.append({
        'nominal_coverage': nominal,
        'q_hat': q_hat,
        'dataset': 'Indonesia (out-of-distribution)',
        **res_indo,
    })

# Washington appended in a SEPARATE loop (not interleaved into the block
# above) so the first 4 rows -- the ones Gate 4 regression-checks against the
# committed results/coverage_results.csv -- keep their original row order
# and values completely undisturbed. The regression check below compares by
# (nominal_coverage, dataset) key anyway, not raw row position, but keeping
# the original rows untouched here makes the diff trivially inspectable too.
for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    res_wa = evaluate(proba_wa, y_wa, q_hat)
    results.append({
        'nominal_coverage': nominal,
        'q_hat': q_hat,
        'dataset': 'Washington (out-of-distribution)',
        **res_wa,
    })

results_df = pd.DataFrame(results)
results_df['coverage_gap'] = results_df['empirical_coverage'] - results_df['nominal_coverage']

# ---------------------------------------------------------------------------
# GATE 4 REGRESSION CHECK -- hard blocker, run before anything is overwritten.
# Compares the newly computed Italy/Indonesia rows against the git-committed
# HEAD version of results/coverage_results.csv, matched by (nominal_coverage,
# dataset) key (robust to row-order, unlike a raw line diff). Any numeric
# discrepancy, however small, stops the script.
# ---------------------------------------------------------------------------
try:
    old_csv_text = subprocess.run(
        ['git', 'show', 'HEAD:results/coverage_results.csv'],
        capture_output=True, text=True, check=True,
    ).stdout
except subprocess.CalledProcessError as e:
    raise SystemExit(f'GATE 4 CHECK COULD NOT RUN -- failed to read committed results/coverage_results.csv '
                      f'from git HEAD: {e.stderr}. STOPPING -- do not proceed without this baseline.')

old_df = pd.read_csv(io.StringIO(old_csv_text))
old_df = old_df[old_df['dataset'].isin(
    ['Italy test (in-distribution)', 'Indonesia (out-of-distribution)']
)].reset_index(drop=True)
new_df = results_df[results_df['dataset'].isin(
    ['Italy test (in-distribution)', 'Indonesia (out-of-distribution)']
)].reset_index(drop=True)

merged = old_df.merge(new_df, on=['nominal_coverage', 'dataset'], suffixes=('_old', '_new'), how='outer', indicator=True)
unmatched = merged[merged['_merge'] != 'both']
print('=== GATE 4 REGRESSION CHECK (Italy/Indonesia vs. committed coverage_results.csv) ===')
if len(unmatched) > 0:
    print(unmatched)
    raise SystemExit('GATE 4 REGRESSION FAILED -- row (nominal_coverage, dataset) mismatch between the '
                      'committed baseline and the new run. STOPPING before any file is overwritten.')

numeric_cols = ['q_hat', 'n_total', 'n_covered', 'empirical_coverage', 'avg_set_size', 'coverage_gap']
max_diff = 0.0
for col in numeric_cols:
    diff = (merged[f'{col}_old'] - merged[f'{col}_new']).abs()
    max_diff = max(max_diff, diff.max())
    print(f'  {col}: max abs diff = {diff.max():.2e}')
print(f'Max absolute discrepancy across all compared columns: {max_diff:.2e}')
if max_diff > 1e-9:
    raise SystemExit(f'GATE 4 REGRESSION FAILED -- Italy/Indonesia numbers changed by up to {max_diff:.2e} '
                      f'after the 3-region extension. STOPPING before any file is overwritten -- '
                      f'do not trust or commit this run.')
print('GATE 4 REGRESSION CHECK PASSED -- Italy/Indonesia numbers are bit-for-bit unchanged.')
print()

print('=== CONFORMAL CALIBRATION THRESHOLDS (q_hat, from Italy calibration set) ===')
for alpha in ALPHAS:
    q = conformal_qhat(scores_cal, alpha)
    print(f'alpha={alpha:.2f} (nominal {1-alpha:.0%}): q_hat = {q:.4f}')
print()

print('=== COVERAGE RESULTS ===')
display_cols = ['nominal_coverage', 'dataset', 'n_total', 'n_covered',
                 'empirical_coverage', 'coverage_gap', 'avg_set_size']
print(results_df[display_cols].to_string(index=False))
print()

print('=== PREDICTION SET SIZE DISTRIBUTION (counts of |C(x)| = 0, 1, 2) ===')
for r in results:
    print(f"alpha={1-r['nominal_coverage']:.2f} nominal | {r['dataset']:35s} | {r['set_size_dist']}")
print()

results_df.to_csv('results/coverage_results.csv', index=False)
print('Saved -> results/coverage_results.csv')

# ---------------------------------------------------------------------------
# 6. Persist artifacts for downstream steps (e.g. SHAP diagnostic) so they
#    reuse this exact trained model/scalers/splits rather than re-running
#    (re-running would be equivalent given the fixed RANDOM_STATE, but
#    loading saved artifacts avoids any risk of drift between scripts).
# ---------------------------------------------------------------------------
joblib.dump(model, 'results/model_rf.joblib')
joblib.dump(model, 'results/rf_model_italy.joblib')  # same fitted model, name matches scaler_*.joblib convention
joblib.dump(italy_scaler, 'results/scaler_italy.joblib')
joblib.dump(indonesia_scaler, 'results/scaler_indonesia.joblib')
joblib.dump(washington_scaler, 'results/scaler_washington.joblib')

# Conformal calibration thresholds (q_hat per nominal level), as a small
# standalone artifact -- these are also present per-row in coverage_results.csv,
# but this gives a single, direct-to-load reference for downstream reuse.
conformal_thresholds = {
    'nonconformity_score': 'LAC (Sadinle et al. 2019): score(x,y) = 1 - phat(y|x)',
    'calibration_set_size': len(scores_cal),
    'q_hat_90': float(conformal_qhat(scores_cal, 0.10)),
    'q_hat_95': float(conformal_qhat(scores_cal, 0.05)),
}
with open('results/conformal_thresholds.json', 'w') as f:
    json.dump(conformal_thresholds, f, indent=2)

# Indonesia eval table: raw features + standardized features + target +
# predicted probs + per-alpha coverage flags, for the SHAP diagnostic step.
indo_eval = indonesia[['id'] + FEATURES + [TARGET]].copy()
for i, feat in enumerate(FEATURES):
    indo_eval[f'{feat}_std'] = X_indo[:, i]
indo_eval['proba_class1'] = proba_indo[:, 1]

for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    incl = prediction_sets(proba_indo, q_hat)
    covered = incl[np.arange(len(y_indo)), y_indo.astype(int)]
    set_size = incl.sum(axis=1)
    tag = f'{int(nominal*100)}'
    indo_eval[f'covered_{tag}'] = covered
    indo_eval[f'set_size_{tag}'] = set_size

indo_eval.to_csv('results/indonesia_eval.csv', index=False)

# Washington eval table: same structure as indo_eval, for the SHAP diagnostic
# step's parallel Tier-1 re-run (results/thirdregion_eval.csv, per the plan).
wa_eval = washington[['id'] + FEATURES + [TARGET]].copy()
for i, feat in enumerate(FEATURES):
    wa_eval[f'{feat}_std'] = X_wa[:, i]
wa_eval['proba_class1'] = proba_wa[:, 1]

for alpha in ALPHAS:
    nominal = 1 - alpha
    q_hat = conformal_qhat(scores_cal, alpha)
    incl = prediction_sets(proba_wa, q_hat)
    covered = incl[np.arange(len(y_wa)), y_wa.astype(int)]
    set_size = incl.sum(axis=1)
    tag = f'{int(nominal*100)}'
    wa_eval[f'covered_{tag}'] = covered
    wa_eval[f'set_size_{tag}'] = set_size

wa_eval.to_csv('results/thirdregion_eval.csv', index=False)
print('Saved -> results/model_rf.joblib, results/rf_model_italy.joblib, '
      'results/scaler_italy.joblib, results/scaler_indonesia.joblib, results/scaler_washington.joblib, '
      'results/conformal_thresholds.json, results/indonesia_eval.csv, results/thirdregion_eval.csv')
