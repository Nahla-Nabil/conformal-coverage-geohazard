"""
Render the targeted (low-slope donor) recalibration figure: two panels
sharing the y-axis (90% nominal, 95% nominal), each a line+marker plot of
mean empirical coverage vs. number of targeted calibration points added,
with a +/- std shaded band and a horizontal nominal reference line.

Palette matches the earlier SHAP/Mondrian figures (dataviz skill reference
instance) for visual consistency across the paper's figure set.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'
COLOR_LINE = '#2a78d6'   # categorical slot 1 (blue), consistent with earlier figures

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

df = pd.read_csv('results/targeted_recalibration_low_slope.csv')

fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True, facecolor=SURFACE)

for ax, nominal in zip(axes, [0.90, 0.95]):
    sub = df[df['nominal_coverage'] == nominal].sort_values('targeted_added_n')
    x = sub['targeted_added_n'].values
    mean_cov = sub['mean_empirical_coverage'].values
    std_cov = sub['std_empirical_coverage'].values

    ax.set_facecolor(SURFACE)
    ax.fill_between(x, mean_cov - std_cov, mean_cov + std_cov,
                     color=COLOR_LINE, alpha=0.15, zorder=2, linewidth=0)
    ax.plot(x, mean_cov, color=COLOR_LINE, linewidth=2, marker='o',
            markersize=6, markerfacecolor=COLOR_LINE, markeredgecolor=SURFACE,
            markeredgewidth=1, zorder=4)

    ax.axhline(nominal, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=3)
    ax.text(x.max(), nominal + 0.004, f'nominal = {nominal:.0%}',
            ha='right', va='bottom', fontsize=8.5, color=INK_MUTED)

    gap_first = sub.iloc[0]['coverage_gap']
    gap_last = sub.iloc[-1]['coverage_gap']
    ax.annotate(
        f'gap: {gap_first:+.3f} -> {gap_last:+.3f}',
        xy=(0.5, 0.06), xycoords='axes fraction',
        ha='center', va='bottom', fontsize=9.5, color=INK_SECONDARY, fontweight='bold'
    )

    ax.set_xlabel('Targeted low-slope points added', fontsize=10)
    ax.set_xticks(x)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(left=False)
    ax.set_title(f'{nominal:.0%} nominal coverage', fontsize=10.5, color=INK_SECONDARY,
                  loc='left', pad=10)

axes[0].set_ylabel('Mean empirical coverage', fontsize=10)
axes[0].set_ylim(0.70, 1.00)

fig.tight_layout(rect=[0, 0.01, 1, 1])
fig.savefig('results/targeted_recal_figure.png', dpi=300, facecolor=SURFACE)
print('Saved -> results/targeted_recal_figure.png')
