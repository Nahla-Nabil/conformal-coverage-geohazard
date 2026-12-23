"""
Addition A: base-classifier performance report.

Reports plain-threshold (0.5) classifier metrics for the trained Random
Forest itself -- accuracy/precision/recall/F1 (per-class + macro),
ROC-AUC, confusion matrix -- on Italy-test (in-distribution) and on all
of Indonesia (out-of-distribution). This is a DIFFERENT decision rule
from the LAC conformal prediction sets in results/coverage_results.csv
(which use a calibration-derived quantile threshold, not 0.5) -- the two
should not be conflated when writing this up.

Reuses persisted artifacts (rf_model_italy.joblib, scaler_italy.joblib,
scaler_indonesia.joblib); reconstructs the Italy train/cal/test split via
the exact same two-stage train_test_split block used throughout this repo
(pipeline_core.py, mondrian_slope_stratified.py), copied verbatim.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# ---------------------------------------------------------------------------
# Reconstruct Italy train/cal/test split (verbatim from mondrian_slope_stratified.py)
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
print(f'Reconstructed Italy test set: n={len(ita_test)} (expect 1104)')

model = joblib.load('results/rf_model_italy.joblib')
italy_scaler = joblib.load('results/scaler_italy.joblib')
indonesia_scaler = joblib.load('results/scaler_indonesia.joblib')
assert list(model.classes_) == [0, 1]

# ---------------------------------------------------------------------------
# Predict: Italy-test (0.5 threshold) and all of Indonesia
# ---------------------------------------------------------------------------
X_test = italy_scaler.transform(ita_test[FEATURES])
proba_test = model.predict_proba(X_test)[:, 1]
y_test = ita_test[TARGET].values
pred_test = (proba_test >= 0.5).astype(int)

X_indo = indonesia_scaler.transform(indonesia[FEATURES])
proba_indo = model.predict_proba(X_indo)[:, 1]
y_indo = indonesia[TARGET].values
pred_indo = (proba_indo >= 0.5).astype(int)

# ---------------------------------------------------------------------------
# HARD SANITY CHECK: recomputed Indonesia proba_class1 must match
# results/indonesia_eval.csv (produced by pipeline_core.py) -- stop here if not.
# ---------------------------------------------------------------------------
indo_eval = pd.read_csv('results/indonesia_eval.csv')
indo_check = indonesia[['id']].copy()
indo_check['proba_recomputed'] = proba_indo
merged = indo_check.merge(indo_eval[['id', 'proba_class1']], on='id', validate='one_to_one')
assert len(merged) == len(indonesia), (
    f'Sanity check FAILED: merge produced {len(merged)} rows, expected {len(indonesia)}'
)
max_diff = np.max(np.abs(merged['proba_recomputed'] - merged['proba_class1']))
print(f'SANITY CHECK: max |recomputed proba - indonesia_eval.csv proba| = {max_diff:.10f}')
if max_diff > 1e-9:
    raise SystemExit(
        f'SANITY CHECK FAILED: max diff {max_diff} exceeds float tolerance 1e-9. '
        f'STOPPING -- do not trust downstream numbers until this is resolved.'
    )
print('SANITY CHECK PASSED.')
print()

# ---------------------------------------------------------------------------
# Metrics: per-class + macro precision/recall/F1, accuracy, ROC-AUC, confusion matrix
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba, label):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    auc = roc_auc_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        'dataset': label,
        'n': len(y_true),
        'accuracy': acc,
        'precision_0': prec[0], 'precision_1': prec[1],
        'recall_0': rec[0], 'recall_1': rec[1],
        'f1_0': f1[0], 'f1_1': f1[1],
        'macro_precision': macro_prec, 'macro_recall': macro_rec, 'macro_f1': macro_f1,
        'roc_auc': auc,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }

results = [
    compute_metrics(y_test, pred_test, proba_test, 'Italy test (in-distribution)'),
    compute_metrics(y_indo, pred_indo, proba_indo, 'Indonesia (out-of-distribution)'),
]
results_df = pd.DataFrame(results)

print('=== BASE-CLASSIFIER PERFORMANCE (0.5 threshold -- NOT the conformal sets) ===')
print(results_df.to_string(index=False))
print()

results_df.to_csv('results/classifier_performance.csv', index=False)

# Save Italy-test predictions for the ROC-curve figure script
italy_test_out = ita_test[['id', TARGET]].copy()
italy_test_out['proba_class1'] = proba_test
italy_test_out['pred_class'] = pred_test
italy_test_out.to_csv('results/italy_test_predictions.csv', index=False)

print('Saved -> results/classifier_performance.csv, results/italy_test_predictions.csv')
print()
print('NOTE: this uses a plain 0.5-probability-threshold decision rule for point')
print('predictions. This is DIFFERENT from the LAC conformal prediction sets in')
print('results/coverage_results.csv (which use a calibration-derived quantile')
print('threshold, not 0.5) -- do not describe these as the same evaluation.')
