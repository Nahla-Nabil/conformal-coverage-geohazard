"""
Render the low-slope-bin coverage-gap region-comparison figure: two panels
(90% nominal, 95% nominal), each a 2-bar chart across {Indonesia, Washington},
with a bootstrap CI error bar per bar, a zero line, and point-estimate + CI
labels. Mirrors render_mondrian_figure.py's two-panel layout (same figure
size proportions, same axis/spine/grid treatment, same font stack) since
this figure is a direct sibling of fig2_mondrian.png, not a new style.

Colors: Indonesia uses the same failure-semantic orange already established
for the low-slope bin in render_mondrian_figure.py / render_shap_figure.py
(#eb6834); Washington uses the established region-identity aqua
(#199e70, render_study_area_map.py's COLOR_WASHINGTON_ACCENT).

Each bar's error bar is that REGION'S OWN bootstrap CI on its own low-slope
coverage (Indonesia: results/mondrian_slope_bootstrap_ci_indonesia.csv --
the same numbers already quoted in main.tex's prose; Washington:
results/mondrian_thirdregion_bootstrap_ci.csv), not the region-difference
CI -- a difference CI describes the gap BETWEEN the two regions and is not
a valid per-region error bar. The region-difference CI itself
(results/lowbin_region_difference_bootstrap_ci.csv) is printed to console
and reported in main.tex's body prose and LaTeX caption, not baked into
the image -- the in-image footer is kept to the one line needed to read
the plot's colors, per this session's move away from long explanatory
paragraphs embedded in the PNG itself.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- palette (dataviz skill reference instance, light mode -- matches
#     render_mondrian_figure.py / render_shap_figure.py exactly) -----------
INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_INDONESIA = '#eb6834'          # categorical slot 2 (orange) -- failure semantic
COLOR_WASHINGTON = '#199e70'         # region-identity palette slot 3 (aqua, dark variant)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

# ---------------------------------------------------------------------------
# Load data -- read directly, not retyped
# ---------------------------------------------------------------------------
diff_df = pd.read_csv('results/lowbin_region_difference_bootstrap_ci.csv')
indo_df = pd.read_csv('results/mondrian_slope_bootstrap_ci_indonesia.csv')
indo_df = indo_df[indo_df['bin'] == 'low']
wa_df = pd.read_csv('results/mondrian_thirdregion_bootstrap_ci.csv')
wa_df = wa_df[wa_df['bin'] == 'low']
print(diff_df.to_string(index=False))
print(indo_df.to_string(index=False))
print(wa_df.to_string(index=False))

region_order = ['Indonesia', 'Washington']
region_colors = {'Indonesia': COLOR_INDONESIA, 'Washington': COLOR_WASHINGTON}

# ---------------------------------------------------------------------------
# Figure: 2 panels side by side, one per nominal level
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), facecolor=SURFACE)

for ax, nominal in zip(axes, [0.90, 0.95]):
    indo_row = indo_df[indo_df['nominal_coverage'] == nominal].iloc[0]
    wa_row = wa_df[wa_df['nominal_coverage'] == nominal].iloc[0]
    ax.set_facecolor(SURFACE)

    indo_gap = indo_row['empirical_coverage'] - nominal
    wa_gap = wa_row['empirical_coverage'] - nominal
    gaps = [indo_gap, wa_gap]

    # Each region's own bootstrap CI (on that region's own coverage,
    # shifted by -nominal into gap space), not the region-difference CI.
    indo_lo, indo_hi = indo_row['ci_95_lower'] - nominal, indo_row['ci_95_upper'] - nominal
    wa_lo, wa_hi = wa_row['ci_95_lower'] - nominal, wa_row['ci_95_upper'] - nominal
    err_lo = [indo_gap - indo_lo, wa_gap - wa_lo]
    err_hi = [indo_hi - indo_gap, wa_hi - wa_gap]

    x = np.arange(2)
    colors = [region_colors[r] for r in region_order]

    bars = ax.bar(x, gaps, width=0.5, color=colors, zorder=3,
                   yerr=[err_lo, err_hi], capsize=6,
                   error_kw={'ecolor': INK_SECONDARY, 'elinewidth': 1.4, 'zorder': 4})

    ax.axhline(0, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=2)

    cis = [(indo_lo, indo_hi), (wa_lo, wa_hi)]
    for xi, g, (lo, hi) in zip(x, gaps, cis):
        label_y = hi + 0.012 if g >= 0 else lo - 0.022
        va = 'bottom' if g >= 0 else 'top'
        ax.text(xi, label_y, f'{g:+.3f}\n[{lo:+.3f}, {hi:+.3f}]',
                ha='center', va=va, fontsize=8.5, color=INK_SECONDARY, fontweight='bold', linespacing=1.4)

    ax.set_xticks(x)
    ax.set_xticklabels(region_order, fontsize=10.5)
    ax.tick_params(axis='x', pad=8)
    ax.set_ylim(-0.32, 0.09)
    ax.set_ylabel('Coverage gap (empirical - nominal)' if nominal == 0.90 else '', fontsize=10)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(left=False)
    ax.set_title(f'{nominal:.0%} nominal coverage', fontsize=10.5, color=INK_SECONDARY,
                 loc='left', pad=10)

# Print the region-difference numbers to console for the record -- not baked
# into the image. They are already stated in main.tex's body prose
# immediately before this figure and in its LaTeX caption, so repeating them
# as in-image text would be redundant (see module docstring).
d90 = diff_df[diff_df['nominal_coverage'] == 0.90].iloc[0]
d95 = diff_df[diff_df['nominal_coverage'] == 0.95].iloc[0]
print(f"Region-difference CI: +{d90['difference_wa_minus_indo']*100:.1f}pp "
      f"[{d90['diff_ci_95_lower']*100:+.1f}, {d90['diff_ci_95_upper']*100:+.1f}] at 90%; "
      f"+{d95['difference_wa_minus_indo']*100:.1f}pp "
      f"[{d95['diff_ci_95_lower']*100:+.1f}, {d95['diff_ci_95_upper']*100:+.1f}] at 95%")

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig('figures/fig_region_comparison.png', dpi=200, facecolor=SURFACE)
print('Saved -> figures/fig_region_comparison.png')
