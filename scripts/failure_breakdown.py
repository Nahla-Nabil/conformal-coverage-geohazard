"""
2x2 breakdown of the 96 conformal coverage-failure cases (95% nominal level)
on the Indonesia set: true label (landslide=1 / 0) x point-prediction
correctness (model's argmax prediction, not the conformal set).

Just counts -- no further analysis.
"""

import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

indo = pd.read_csv('results/indonesia_eval.csv')

failure = indo[~indo['covered_95'].astype(bool)].copy()
failure['point_pred'] = (failure['proba_class1'] >= 0.5).astype(int)
failure['pred_correct'] = failure['point_pred'] == failure['target']

failure['true_label'] = failure['target'].map({0: 'True label = 0 (no landslide)', 1: 'True label = 1 (landslide)'})
failure['pred_status'] = failure['pred_correct'].map({True: 'Point prediction correct', False: 'Point prediction wrong'})

breakdown = pd.crosstab(failure['true_label'], failure['pred_status'])
breakdown['Total'] = breakdown.sum(axis=1)
breakdown.loc['Total'] = breakdown.sum(axis=0)

print(f'=== 2x2 BREAKDOWN OF THE {len(failure)} COVERAGE-FAILURE CASES (95% nominal) ===')
print(breakdown)
print()

breakdown.to_csv('results/failure_breakdown_95.csv')
print('Saved -> results/failure_breakdown_95.csv')
