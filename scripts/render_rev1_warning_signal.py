"""
Revision-1 figure (content round, pre-registration deviation 9b): label-free warning signal.
One message: strata whose prediction sets are more often single-label than the same stratum on the source test set are
the strata that lose coverage; steep-stratum shortfalls without excess confidence are not flagged.
Data: results/rev1_wp9_warning_conditions.csv (21 Italian splits x 3 terciles x 2 regions x 2 schemes x 2 levels).
Output: figures/fig_rev1_warning_signal.png (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
B = pd.read_csv('results/rev1_wp9_warning_conditions.csv')
# self-review round 4 (guide §2.3: key statistic on the figure, label points directly); per-level statistics are read
# from the committed summary, not retyped
SUM = pd.read_csv('results/rev1_wp9_warning_summary.csv').set_index('subset')
STAT = {nom: (SUM.loc[f'nominal {nom}', 'spearman_rho'], SUM.loc[f'nominal {nom}', 'auc_failure']) for nom in (0.9, 0.95)}
# direct labels: (text, text xy, arrow target xy) per panel, in data coordinates
LABELS = {
    0.90: [('Indonesia low\nper-region', (0.61, 7.4), (0.50, 11.6), S.INDONESIA, 'right'),
           ('Washington low\nsource-unit', (0.61, -2.6), (0.33, 2.4), S.WASHINGTON, 'right'),
           ('steep:\nno excess', (-0.29, 13.2), (-0.01, 9.0), S.INK_SECONDARY, 'left')],
    0.95: [('Indonesia low\nper-region', (0.69, 8.4), (0.58, 12.6), S.INDONESIA, 'right'),
           ('Washington low\nsource-unit', (0.69, -2.6), (0.37, 3.4), S.WASHINGTON, 'right'),
           ('steep:\nno excess', (-0.18, 12.0), (0.00, 6.6), S.INK_SECONDARY, 'left')],
}
# redesign: colour = region (semantic roles), shape = slope tercile; the low tercile is filled for emphasis
MK = {'low': 'o', 'mid': '^', 'high': 's'}
fig, axes = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 3.2), sharey=True)
for ax, nom in zip(axes, (0.90, 0.95)):
    g = B[np.isclose(B.nominal, nom)]
    for ter in ('high', 'mid', 'low'):  # low drawn last, on top
        for reg in ('Washington', 'Indonesia'):
            d = g[(g.tercile == ter) & (g.region == reg)]
            col = S.REGION_COLOR[reg]
            ax.scatter(d.singleton_excess, d.shortfall * 100, s=16 if ter == 'low' else 13, marker=MK[ter],
                       facecolor=col if ter == 'low' else 'none', edgecolor=col, linewidth=0.8, alpha=0.85)
    ax.axhline(3, color=S.INK_MUTED, ls='--', lw=0.9)
    ax.axvline(0.10, color=S.INK_MUTED, ls=':', lw=0.9)
    ax.axhline(0, color=S.BASELINE, lw=0.7)
    rho, auc = STAT[nom]
    ax.set_title(f'{"AB"[int(nom > 0.92)]}. {int(nom * 100)} % nominal\nSpearman ρ = {rho:.2f}, AUC {auc:.2f}',
                 fontsize=8.5, loc='left', color=S.INK_PRIMARY, linespacing=1.15)
    for txt, xy, tgt, col, ha in LABELS[nom]:
        ax.annotate(txt, xy=tgt, xytext=xy, fontsize=7.5, color=col, ha=ha, va='center', linespacing=1.05,
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.6, shrinkA=1, shrinkB=2))
    ax.tick_params(labelsize=7.5)
axes[0].set_ylabel('Coverage shortfall (points)', fontsize=8)
handles = [Line2D([], [], marker='o', ls='', color=S.INDONESIA, label='Indonesia'),
           Line2D([], [], marker='o', ls='', color=S.WASHINGTON, label='Washington'),
           Line2D([], [], marker='o', ls='', color=S.INK_SECONDARY, label='Low-slope tercile (filled)'),
           Line2D([], [], marker='^', ls='', color=S.INK_SECONDARY, markerfacecolor='none', label='Mid-slope tercile'),
           Line2D([], [], marker='s', ls='', color=S.INK_SECONDARY, markerfacecolor='none', label='High-slope tercile'),
           Line2D([], [], ls='--', color=S.INK_MUTED, label='Shortfall 3 points'),
           Line2D([], [], ls=':', color=S.INK_MUTED, label='Excess 0.10')]
fig.supxlabel('Singleton excess over the source: target minus Italian test share of single-label sets', fontsize=8, y=0.25, color=S.INK_SECONDARY)
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, -0.01))
fig.subplots_adjust(left=0.1, right=0.98, top=0.84, bottom=0.42, wspace=0.08)
S.finalize(fig, 'figures/fig_rev1_warning_signal.png', extra_paths=('figures/fig_rev1_warning_signal.pdf',))
