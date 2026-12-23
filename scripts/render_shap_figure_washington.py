"""
Washington counterpart to render_shap_figure.py -- same 2-panel structure,
own output file (does not touch results/shap_coverage_failure_slope.png or
any Indonesia input). Uses the project's class-outcome palette (blue=covered,
orange=failure), which is the correct semantic here (comparing covered vs.
failure WITHIN Washington, not comparing regions -- no conflict with the
region-identity palette used in lowbin_terrain_comparison.py).

Panel B highlights CURVATURE, not slope -- because that is Washington's own
top differentiator (results/shap_group_comparison_95_washington.csv), not
Indonesia's. Reusing "slope" here just because Indonesia's figure used it
would misrepresent what the Washington data actually shows.

SHAP values here come from a RANDOM_STATE=42 stratified subsample (n=2,500)
of the full Washington set (n=24,380) -- see shap_diagnostic.py's module
docstring for why exact TreeExplainer on the full set is computationally
intractable for this forest. Stated explicitly in the figure caption.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TOP_FEATURE = 'curvature'  # Washington's own top differentiator, not Indonesia's

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_COVERED = '#2a78d6'
COLOR_FAILURE = '#eb6834'

SEQ_BLUE_STEPS = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
seq_blue_cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ_BLUE_STEPS, N=256)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

shap_df = pd.read_csv('results/shap_washington.csv')
summary = pd.read_csv('results/shap_group_comparison_95_washington.csv')

group_label = shap_df['covered_95'].map({True: 'Covered correctly', False: 'Coverage failure'})
shap_df['group'] = group_label
n_covered = shap_df['covered_95'].sum()
n_failure = (~shap_df['covered_95']).sum()

fig, (axA, axB) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[1, 1.3], facecolor=SURFACE)
# No in-image title/methodology paragraph -- carried by this figure's LaTeX
# caption instead, per this session's move away from dashboard-style
# headlines and footnotes baked into the raster (see render_shap_figure.py
# for the same treatment applied to the Indonesia counterpart).

axA.set_facecolor(SURFACE)
x = np.arange(len(FEATURES))
bar_w = 0.32
vals_cov = [summary.set_index('feature').loc[f, 'mean_abs_shap_covered'] for f in FEATURES]
vals_miss = [summary.set_index('feature').loc[f, 'mean_abs_shap_miss'] for f in FEATURES]

bars_cov = axA.bar(x - bar_w/2 - 0.01, vals_cov, width=bar_w, color=COLOR_COVERED,
                    label=f'Covered correctly (n={n_covered})', zorder=3)
bars_miss = axA.bar(x + bar_w/2 + 0.01, vals_miss, width=bar_w, color=COLOR_FAILURE,
                     label=f'Coverage failure (n={n_failure})', zorder=3)
for b in list(bars_cov) + list(bars_miss):
    h = b.get_height()
    axA.text(b.get_x() + b.get_width()/2, h + 0.003, f'{h:.3f}',
              ha='center', va='bottom', fontsize=8.5, color=INK_SECONDARY)

pmap = summary.set_index('feature')['mannwhitney_p']
for xi, f in zip(x, FEATURES):
    p = pmap[f]
    mark = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))
    top = max(vals_cov[xi], vals_miss[xi]) + 0.012
    axA.text(xi, top, mark, ha='center', va='bottom', fontsize=9, color=INK_MUTED)

axA.set_xticks(x)
axA.set_xticklabels(FEATURES, fontsize=10.5)
axA.set_ylabel('mean |SHAP value|', fontsize=10)
axA.set_ylim(0, max(vals_miss) * 1.28)
axA.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
axA.set_axisbelow(True)
for spine in ['top', 'right', 'left']:
    axA.spines[spine].set_visible(False)
axA.spines['bottom'].set_color(BASELINE)
axA.tick_params(left=False)
axA.set_title('A. Mean |SHAP| per feature, by coverage outcome (Washington)', fontsize=10.5,
               color=INK_SECONDARY, loc='left', pad=8)
axA.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK_SECONDARY)

axB.set_facecolor(SURFACE)
rng = np.random.default_rng(42)
groups_order = ['Coverage failure', 'Covered correctly']
y_positions = {'Coverage failure': 1, 'Covered correctly': 0}

top_raw_all = shap_df[f'{TOP_FEATURE}_raw'].values
vmin, vmax = np.percentile(top_raw_all, [2, 98])

sc = None
for g in groups_order:
    sub = shap_df[shap_df['group'] == g]
    y0 = y_positions[g]
    jitter = rng.uniform(-0.32, 0.32, size=len(sub))
    sc = axB.scatter(sub[TOP_FEATURE], y0 + jitter, c=sub[f'{TOP_FEATURE}_raw'], cmap=seq_blue_cmap,
                      vmin=vmin, vmax=vmax, s=22, alpha=0.85, linewidths=0.3, edgecolors=SURFACE, zorder=3)
    mean_val = sub[TOP_FEATURE].mean()
    axB.scatter([mean_val], [y0], marker='|', s=400, color=INK_PRIMARY, zorder=4, linewidths=2)

axB.axvline(0, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=2)
axB.text(0, 1.62, 'SHAP = 0', ha='center', va='bottom', fontsize=8.5, color=INK_MUTED)
axB.set_yticks([0, 1])
axB.set_yticklabels([f'Covered correctly\n(n={n_covered})', f'Coverage failure\n(n={n_failure})'], fontsize=10)
axB.set_ylim(-0.55, 1.75)
axB.set_xlabel(f'SHAP value for {TOP_FEATURE} (contribution to P(landslide))', fontsize=10)
axB.xaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
axB.set_axisbelow(True)
for spine in ['top', 'right', 'left']:
    axB.spines[spine].set_visible(False)
axB.spines['bottom'].set_color(BASELINE)
axB.tick_params(left=False)
axB.set_title(f'B. Per-sample SHAP({TOP_FEATURE}), covered vs. coverage-failure groups (Washington)',
              fontsize=10.5, color=INK_SECONDARY, loc='left', pad=8)

cbar = fig.colorbar(sc, ax=axB, orientation='vertical', fraction=0.05, pad=0.02)
cbar.set_label(f'{TOP_FEATURE.capitalize()} (raw)', fontsize=9, color=INK_SECONDARY)
cbar.ax.tick_params(labelsize=8, color=INK_MUTED, labelcolor=INK_SECONDARY)
cbar.outline.set_visible(False)

legend_elems = [Line2D([0], [0], marker='|', color=INK_PRIMARY, linestyle='None',
                        markersize=14, markeredgewidth=2, label='group mean')]
axB.legend(handles=legend_elems, loc='lower right', frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY)

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig('results/shap_coverage_failure_washington.png', dpi=200, facecolor=SURFACE)
print('Saved -> results/shap_coverage_failure_washington.png')
