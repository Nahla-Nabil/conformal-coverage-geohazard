"""
Development-plan item C: a figure for the {Indonesia, Washington} x
{own SHAP-dominant variable, other variable} 2x2 comparison that
build_2x2_cross_stratification_summary.py already computes but never had a
figure built from it -- only a results CSV.

Question this figure answers visually: does each region's worst
miscalibration occur under the SAME feature SHAP already flagged as that
region's own dominant driver (Indonesia: slope: Washington: curvature), or
does some other variable actually produce a worse gap? Confirms the SHAP
diagnostic is doing real, specific work rather than just correlating with
whichever stratification happens to be tried.

Not yet referenced anywhere in main.tex -- built ahead of the writing stage
per instruction, so it is ready when integration starts. No in-image title
or explanatory paragraph, per this session's established figure style: a
caption will carry that when this is written up.

Colors: "own SHAP-dominant variable" bars in the established failure
orange (this is literally where each region's diagnosed driver predicts the
worst gap should be); "other variable" bars in the established neutral
blue -- the same class-outcome semantic already used throughout this
project's figures, not a new color meaning.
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

COLOR_OWN = '#eb6834'    # categorical slot 2 (orange) -- own SHAP-dominant variable
COLOR_OTHER = '#2a78d6'  # categorical slot 1 (blue) -- other variable

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

df = pd.read_csv('results/cross_stratification_2x2_summary.csv')
print(df.to_string(index=False))

regions = ['Indonesia', 'Washington']
own_label = {'Indonesia': 'slope', 'Washington': 'curvature'}

fig, ax = plt.subplots(figsize=(7.5, 5.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

bar_w = 0.32
x = np.arange(len(regions))

for offset, kind_match, color, legend_label in [
    (-bar_w / 2 - 0.01, 'own', COLOR_OWN, 'Own SHAP-dominant variable'),
    (bar_w / 2 + 0.01, 'other', COLOR_OTHER, 'Other variable'),
]:
    gaps, ci_los, ci_his, labels = [], [], [], []
    for r in regions:
        row = df[(df['region'] == r) & (df['stratification'].str.contains(kind_match))].iloc[0]
        nominal = row['worst_nominal']
        gap = row['worst_coverage_gap']
        lo = row['ci_95_lower'] - nominal
        hi = row['ci_95_upper'] - nominal
        gaps.append(gap)
        ci_los.append(gap - lo)
        ci_his.append(hi - gap)
        labels.append(f"{row['worst_bin']} bin, {nominal:.0%} nom.")

    xi = x + offset
    bars = ax.bar(xi, gaps, width=bar_w, color=color, zorder=3, label=legend_label,
                   yerr=[ci_los, ci_his], capsize=5,
                   error_kw={'ecolor': INK_SECONDARY, 'elinewidth': 1.3, 'zorder': 4})
    for xpos, g, lo, hi, lab in zip(xi, gaps, ci_los, ci_his, labels):
        top = g + hi if g >= 0 else g - lo
        va = 'bottom' if g >= 0 else 'top'
        pad = 0.008 if g >= 0 else -0.018
        ax.text(xpos, top + pad, f'{g:+.3f}\n({lab})', ha='center', va=va,
                 fontsize=7.8, color=INK_SECONDARY, fontweight='bold', linespacing=1.35)

ax.axhline(0, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([f'{r}\n(own driver: {own_label[r]})' for r in regions], fontsize=10.5)
ax.tick_params(axis='x', pad=8)
ax.set_ylabel('Worst-bin coverage gap (empirical - nominal)', fontsize=10)
ax.set_ylim(-0.27, 0.09)
ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
ax.set_axisbelow(True)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color(BASELINE)
ax.spines['left'].set_color(BASELINE)
ax.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK_SECONDARY)

fig.tight_layout()
fig.savefig('figures/fig_cross_stratification_2x2.png', dpi=200, facecolor=SURFACE)
print('Saved -> figures/fig_cross_stratification_2x2.png (not yet referenced in main.tex)')
