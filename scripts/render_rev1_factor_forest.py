"""
Revision-1 figure: factor decomposition of low-slope coverage (95 % nominal).
One message: across every data-construction and model factor tested, a low-slope failure persists; which
region fails is set by the harmonization scheme. Data: results/rev1_factor_decomposition_block.csv
(12 km block-bootstrap intervals; pseudo-absence rows: range over ten redraws), round 3.
Drawn at print width (full \\textwidth) so fonts print at their nominal size.
Output: figures/fig_rev1_factor_decomposition.png (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
d = pd.read_csv('results/rev1_factor_decomposition_block.csv')
d = d[np.isclose(d.nominal, 0.95)]
ORDER = [
    ('reference', 'Paper pipeline'),
    ('harmonization', 'Italian scaler, all features (1a)'),
    ('harmonization', "Italian scaler, without curvature (1a')"),
    ('feature definition', 'Without curvature'),
    ('feature definition', 'Curvature recomputed (25 m, one algorithm)'),
    ('feature definition', 'All features recomputed (25 m, one algorithm)'),
    ('feature set', 'Without aspect terms'),
    ('feature set', 'Slope only'),
    ('pseudo-absences', 'Pseudo-absences, 0 m buffer (10 draws)'),
    ('pseudo-absences', 'Pseudo-absences, 100 m buffer (10 draws)'),
    ('pseudo-absences', 'Pseudo-absences, 250 m buffer (10 draws)'),
    ('pseudo-absences', 'Pseudo-absences, 500 m buffer (10 draws)'),
    ('classifier', 'Logistic regression'),
    ('classifier', 'Tuned gradient boosting'),
    ('spatial support', 'Focal mean 375 m'),
    ('spatial support', 'Focal mean 750 m (slope-unit scale)'),
    ('spatial support', 'Focal mean 1,500 m'),
]
LABEL = {'Pseudo-absences, 0 m buffer (10 draws)': 'Pseudo-absences, 0 m buffer',
         'Pseudo-absences, 100 m buffer (10 draws)': 'Pseudo-absences, 100 m buffer',
         'Paper pipeline': 'Main pipeline',
         'Pseudo-absences, 250 m buffer (10 draws)': 'Pseudo-absences, 250 m buffer',
         'Pseudo-absences, 500 m buffer (10 draws)': 'Pseudo-absences, 500 m buffer',
         'Curvature recomputed (25 m, one algorithm)': 'Curvature recomputed, 25 m',
         'All features recomputed (25 m, one algorithm)': 'All features recomputed, 25 m',
         'Focal mean 750 m (slope-unit scale)': 'Focal mean 750 m (slope-unit size)',
         'Italian scaler, all features (1a)': 'Italian scaler, all features',
         "Italian scaler, without curvature (1a')": 'Italian scaler, no curvature'}
# redesign 2026-10-13: colour = region (panel), shape = scheme (fig_style semantic roles)
SCHEMES = [('per_region', 'Per-region scaling', None, 'o', -0.17),
           ('hybrid', 'Source-unit scaling', None, 's', 0.17),
           ('italy', 'Italian scaler (pre-registered)', None, 'D', 0.0)]

# y positions with a gap between factor groups
ys, y, prev = [], 0.0, None
for f, v in ORDER:
    if prev is not None and f != prev:
        y += 0.6
    ys.append(y)
    y += 1.0
    prev = f

fig, axes = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 6.0), sharey=True)
for ax, region in zip(axes, ('Indonesia', 'Washington')):
    ax.axvline(0.95, color=S.INK_MUTED, ls='--', lw=0.9, zorder=1)
    for sch, lab, _, mk, off in SCHEMES:
        col = S.REGION_COLOR[region]
        for (f, v), yy in zip(ORDER, ys):
            r = d[(d.variant == v) & (d.scheme == sch) & (d.region == region)]
            if r.empty:
                continue
            r = r.iloc[0]
            fails = r.ci_hi < 0.95
            ax.plot([r.ci_lo, r.ci_hi], [yy + off] * 2, color=col, lw=1.3, zorder=2)
            ax.plot(r.coverage, yy + off, marker=mk, ms=4.6, zorder=3, color=col,
                    markerfacecolor=col if fails else S.SURFACE, markeredgewidth=1.1)
    ax.set_title(region, fontsize=9, color=S.REGION_COLOR[region], loc='left')
    ax.set_xlim(0.60, 1.005)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(['0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=7.5)
    ax.text(0.95, -0.9, 'nominal', ha='center', va='bottom', fontsize=7.5, color=S.INK_MUTED)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='y', visible=False)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([LABEL.get(v, v) for _, v in ORDER], fontsize=7.5, color=S.INK_SECONDARY)
axes[0].invert_yaxis()
handles = [Line2D([], [], color=S.INK_SECONDARY, marker=m, lw=1.3, ms=4.6, label=l) for _, l, _, m, _ in SCHEMES]
handles += [Line2D([], [], color=S.INK_SECONDARY, marker='o', lw=0, ms=4.6, label='Filled: CI below nominal'),
            Line2D([], [], color=S.INK_SECONDARY, marker='o', lw=0, ms=4.6, markerfacecolor=S.SURFACE,
                   label='Open: CI reaches nominal')]
fig.supxlabel('Low-slope stratum coverage (nominal 0.95)', fontsize=8, x=0.67, y=0.115,
              color=S.INK_SECONDARY)
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.55, -0.005))
fig.subplots_adjust(left=0.36, right=0.98, top=0.95, bottom=0.2, wspace=0.16)
S.finalize(fig, 'figures/fig_rev1_factor_decomposition.png', width_frac=1.0,
           extra_paths=('figures/fig_rev1_factor_decomposition.pdf',))
