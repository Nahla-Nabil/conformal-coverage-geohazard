"""
Render the Mondrian slope-stratified coverage figure: two panels
(90% nominal, 95% nominal), each a 3-bar chart across the slope bins
(low / mid / high), with a horizontal reference line at the nominal
level and the coverage gap labeled on each bar.

Palette matches results/shap_coverage_failure_slope.png (dataviz skill
reference instance) for visual consistency: the "low" bin (the headline
failure case) uses the same orange used for "Coverage failure" there;
"mid"/"high" use the same blue used for "Covered correctly".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- palette (dataviz skill reference instance, light mode -- matches the
#     SHAP figure exactly) --------------------------------------------------
INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_NEUTRAL = '#2a78d6'   # categorical slot 1 (blue) -- mid/high bins
COLOR_FAILURE = '#eb6834'   # categorical slot 2 (orange) -- low bin (headline failure)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv('results/mondrian_slope_stratified.csv')
per_bin = df[df['bin'].isin(['low', 'mid', 'high'])].copy()
pooled = df[df['bin'] == 'ALL (pooled across bins)'].copy()

bin_order = ['low', 'mid', 'high']
bin_n = per_bin.drop_duplicates('bin').set_index('bin')['n_indonesia'].to_dict()
bin_labels = {
    'low': f"Low\n(<7.08°, n={bin_n['low']})",
    'mid': f"Mid\n(7.08-10.80°, n={bin_n['mid']})",
    'high': f"High\n(>10.80°, n={bin_n['high']})",
}
bin_colors = {'low': COLOR_FAILURE, 'mid': COLOR_NEUTRAL, 'high': COLOR_NEUTRAL}

pooled_ref = {
    row['nominal_coverage']: row['empirical_coverage']
    for _, row in pooled.iterrows()
}

# ---------------------------------------------------------------------------
# Figure: 2 panels side by side, one per nominal level
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 6), facecolor=SURFACE)

fig.text(
    0.02, 0.99,
    f"Pooled overall coverage: 90% nominal -> {pooled_ref[0.90]:.3f}   |   95% nominal -> {pooled_ref[0.95]:.3f}",
    fontsize=10, color=INK_SECONDARY, fontweight='bold', ha='left', va='top'
)

for ax, nominal in zip(axes, [0.90, 0.95]):
    sub = per_bin[per_bin['nominal_coverage'] == nominal].set_index('bin').loc[bin_order]
    ax.set_facecolor(SURFACE)

    x = np.arange(len(bin_order))
    heights = sub['empirical_coverage'].values
    gaps = sub['coverage_gap'].values
    colors = [bin_colors[b] for b in bin_order]

    bars = ax.bar(x, heights, width=0.55, color=colors, zorder=3)

    # nominal reference line -- label sits in the open space above the low bar,
    # away from the high bar's value/gap labels (which crowd the line on the right)
    ax.axhline(nominal, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=2)
    ax.text(-0.38, nominal + 0.008, f'nominal = {nominal:.0%}',
            ha='left', va='bottom', fontsize=8.5, color=INK_MUTED)

    # gap labels above each bar
    for xi, h, g in zip(x, heights, gaps):
        ax.text(xi, h + 0.012, f'{g:+.3f}', ha='center', va='bottom',
                 fontsize=9.5, color=INK_SECONDARY, fontweight='bold')
        ax.text(xi, h - 0.028, f'{h:.3f}', ha='center', va='top',
                 fontsize=8, color=SURFACE, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([bin_labels[b] for b in bin_order], fontsize=9.5)
    ax.set_ylim(0.70, 1.03)
    ax.set_ylabel('Empirical coverage' if nominal == 0.90 else '', fontsize=10)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(left=False)
    ax.set_title(f'{nominal:.0%} nominal coverage', fontsize=10.5, color=INK_SECONDARY,
                  loc='left', pad=10)

fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig('results/mondrian_coverage_by_bin.png', dpi=300, facecolor=SURFACE)
print('Saved -> results/mondrian_coverage_by_bin.png')
