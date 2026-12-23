"""
Render the base-classifier performance figure: 2x2 grid.
Top row: confusion-matrix heatmaps (Italy-test | Indonesia).
Bottom row: ROC curves (Italy blue | Indonesia orange).

Palette matches the existing figures (dataviz skill reference instance).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, auc

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_ITALY = '#2a78d6'      # categorical slot 1 (blue)
COLOR_INDONESIA = '#eb6834'  # categorical slot 2 (orange)

SEQ_BLUE_STEPS = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
seq_blue_cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ_BLUE_STEPS, N=256)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

perf = pd.read_csv('results/classifier_performance.csv')
italy_pred = pd.read_csv('results/italy_test_predictions.csv')
indo_eval = pd.read_csv('results/indonesia_eval.csv')

wa_eval = pd.read_csv('results/thirdregion_eval.csv')
COLOR_WASHINGTON = '#1a9e72'

# revision-1 (R1 minor 3, R1.4): redrawn at print size; Washington added; in-figure title and footnote
# removed (the caption carries them). Confusion matrices recomputed from the stored predictions with the
# 0.5-threshold rule of scripts/classifier_performance.py (class 1 iff p1 >= 0.5) and checked against results/classifier_performance.csv.
SPECS = [('Italy test', 'Italy test (in-distribution)', italy_pred, COLOR_ITALY),
         ('Indonesia', 'Indonesia (out-of-distribution)', indo_eval, COLOR_INDONESIA),
         ('Washington', None, wa_eval, COLOR_WASHINGTON)]
fig, axes = plt.subplots(2, 3, figsize=(4.77, 3.6), facecolor=SURFACE, height_ratios=[1, 1.15])
for col, (title, perf_name, d, color) in enumerate(SPECS):
    y_true = d['target'].values.astype(int)
    y_proba = d['proba_class1'].values
    y_hat = (y_proba >= 0.5).astype(int)  # same rule as scripts/classifier_performance.py
    cm = np.array([[((y_true == 0) & (y_hat == 0)).sum(), ((y_true == 0) & (y_hat == 1)).sum()],
                   [((y_true == 1) & (y_hat == 0)).sum(), ((y_true == 1) & (y_hat == 1)).sum()]])
    if perf_name is not None:
        row = perf[perf['dataset'] == perf_name].iloc[0]
        assert (cm == np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]])).all(), title
    cm_norm = cm / cm.sum()
    ax = axes[0, col]
    region_cmap = LinearSegmentedColormap.from_list(f'seq_{col}', ['#f4f3ef', color], N=256)  # one hue per region (semantic roles)
    ax.imshow(cm_norm, cmap=region_cmap, vmin=0, vmax=0.45)
    for i in range(2):
        for j in range(2):
            txt_color = INK_PRIMARY  # dark text reads on every step of the region ramps up to 0.45
            ax.text(j, i, f'{cm[i, j]:,}\n{cm_norm[i, j]:.0%}', ha='center', va='center', fontsize=7.5,
                    color=txt_color)
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    ax.set_title(f'{title}\naccuracy {acc:.1%}', fontsize=8, color=color, loc='left')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred 0', 'Pred 1'], fontsize=7.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['True 0', 'True 1'] if col == 0 else ['', ''], fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)

    ax = axes[1, col]
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linewidth=0.8, linestyle='--')
    ax.plot(fpr, tpr, color=color, linewidth=1.5)
    ax.fill_between(fpr, tpr, alpha=0.12, color=color)
    ax.text(0.96, 0.05, f'AUC {auc(fpr, tpr):.3f}', ha='right', va='bottom', fontsize=7.5, color=INK_SECONDARY)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=7.5)
    if col != 0:
        ax.set_yticklabels([])
    ax.grid(True, color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
axes[1, 0].set_ylabel('True positive rate', fontsize=8)
axes[1, 1].set_xlabel('False positive rate', fontsize=8)
fig.tight_layout(h_pad=0.8, w_pad=0.6)

import sys as _sys
_sys.path.insert(0, 'scripts')
import fig_style as _fs
_fs.finalize(fig, 'results/classifier_performance_figure.png', width_frac=1.0,
             extra_paths=('figures/fig_classifier_performance.png', 'figures/fig_classifier_performance.pdf'))
print('Saved -> results/classifier_performance_figure.png')
