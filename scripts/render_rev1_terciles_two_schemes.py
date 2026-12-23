"""
Revision-1 figure (redesigned 2026-10-13): slope-tercile Mondrian coverage at 95 % nominal for Indonesia and Washington
under the two harmonization schemes, with 12 km spatial block-bootstrap 95 % CIs.
One message: pooled coverage looks fine in both regions, but one low-slope stratum fails, and which region it is
depends on the harmonization scheme.
Design: dot-and-interval (coverage sits near 0.95, so bars on a truncated axis would distort lengths); region by colour
(fig_style roles), scheme by marker shape; filled = interval below nominal, open = interval reaches nominal; the failing
points carry a direct label.
Data: results/rev1_wp3a_block_bootstrap.csv.
Output: figures/fig_rev1_terciles_two_schemes.png (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
b = pd.read_csv('results/rev1_wp3a_block_bootstrap.csv')
b = b[np.isclose(b.nominal, 0.95) & b.dataset.isin(['Indonesia', 'Washington'])]
GROUPS = ['pooled', 'tercile low', 'tercile mid', 'tercile high']
GLAB = ['Pooled', 'Low\n< 7.1°', 'Mid\n7.1–10.8°', 'High\n> 10.8°']
REGIONS = ['Indonesia', 'Washington']
fig, axes = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 2.9), sharey=True)
for ax, (sch, title) in zip(axes, [('per_region', 'A. Per-region scaling'), ('hybrid', 'B. Source-unit scaling')]):
    x = np.arange(len(GROUPS))
    ax.axhspan(0.95, 1.0, color=S.NOMINAL_BAND, zorder=0, lw=0)
    ax.axhline(0.95, color=S.INK_MUTED, ls='--', lw=0.9, zorder=1)
    ax.axvspan(0.5, 1.5, ymax=(0.95 - 0.6) / 0.4, color='#f3f1ea', zorder=0, lw=0)  # highlight the low-slope column
    for k, reg in enumerate(REGIONS):
        col = S.REGION_COLOR[reg]
        g = b[(b.scheme == sch) & (b.dataset == reg)].set_index('group').loc[GROUPS]
        xs = x + (k - 0.5) * 0.30
        for xi, r in zip(xs, g.itertuples()):
            fails = r.block_ci_hi < 0.95
            ax.plot([xi, xi], [r.block_ci_lo, r.block_ci_hi], color=col, lw=1.6, solid_capstyle='round', zorder=2)
            ax.plot(xi, r.coverage, marker=S.SCHEME_MARKER[sch], ms=5.2 if sch == 'hybrid' else 6, color=col, mec=col, mew=1.4,
                    mfc=col if fails else S.SURFACE, zorder=3)
            if fails:
                ax.annotate(f'{r.coverage:.3f}', (xi, r.block_ci_lo), xytext=(0, -4), textcoords='offset points',
                            ha='center', va='top', fontsize=7.5, color=S.INK_PRIMARY)
    ax.set_xticks(x)
    ax.set_xticklabels(GLAB, fontsize=7.5)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_ylim(0.6, 1.0)
    ax.tick_params(axis='y', labelsize=7.5)
    ax.grid(axis='x', visible=False)
    ax.set_title(title, fontsize=8.5, loc='left', color=S.INK_PRIMARY)
axes[0].set_ylabel('Coverage at 95 % nominal', fontsize=8)
handles = [Line2D([], [], color=S.INDONESIA, marker='o', lw=1.6, ms=6, label='Indonesia'),
           Line2D([], [], color=S.WASHINGTON, marker='o', lw=1.6, ms=6, label='Washington'),
           Line2D([], [], color=S.INK_SECONDARY, marker='o', lw=0, ms=6, label='Filled: interval below nominal'),
           Line2D([], [], color=S.INK_SECONDARY, marker='o', lw=0, ms=6, mfc=S.SURFACE, label='Open: interval reaches nominal'),
           Line2D([], [], color=S.INK_MUTED, ls='--', lw=0.9, label='Nominal 0.95'),
           Line2D([], [], color=S.INK_SECONDARY, marker='s', lw=0, ms=5, mfc=S.SURFACE, label='Square: source-unit scaling')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, -0.01),
           handlelength=1.6, columnspacing=1.4)
fig.subplots_adjust(left=0.11, right=0.99, top=0.9, bottom=0.33, wspace=0.06)
S.finalize(fig, 'figures/fig_rev1_terciles_two_schemes.png', extra_paths=('figures/fig_rev1_terciles_two_schemes.pdf',))
