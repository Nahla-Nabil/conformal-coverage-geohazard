"""
Render the SHAP coverage-failure diagnostic figure (2 panels):
  A - grouped bar chart: mean |SHAP| per feature, covered vs coverage-failure
  B - horizontal beeswarm/strip: per-sample SHAP value for `slope` (the top
      differentiator), split by group, points colored by raw slope value,
      with a vertical reference line at SHAP = 0.

Palette: dataviz skill reference palette (categorical slots 1/2 for the two
groups; single-hue blue sequential ramp for the slope color scale).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

FEATURES = ['slope', 'curvature', 'northness', 'eastness']

# --- palette (dataviz skill reference instance, light mode) -----------------
INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_COVERED = '#898781'      # neutral (semantic roles 2026-10-13: blue is reserved for Italy)
COLOR_FAILURE = '#eb6834'      # Indonesia role: coverage failures of Indonesian points

SEQ_BLUE_STEPS = ['#b9b5aa', '#a29e93', '#8b877d', '#747068', '#5d5a53', '#47453f', '#31302c']  # neutral ramp for raw slope
seq_blue_cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ_BLUE_STEPS, N=256)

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
shap_df = pd.read_csv('results/shap_indonesia.csv')
summary = pd.read_csv('results/shap_group_comparison_95.csv')

group_label = shap_df['covered_95'].map({True: 'Covered correctly', False: 'Coverage failure'})
shap_df['group'] = group_label

n_covered = (shap_df['covered_95']).sum()
n_failure = (~shap_df['covered_95']).sum()

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
# revision-1 (R1 minor 3): redrawn at print size (full 	extwidth) instead of an 8x9 in canvas that printed
# at ~5 pt. Same data and encoding; panel A uses horizontal bars so labels never collide.
fig, (axA, axB) = plt.subplots(
    2, 1, figsize=(4.77, 5.0), height_ratios=[1, 1.35],
    facecolor=SURFACE
)

# --- Panel A: mean |SHAP| by feature x group (horizontal) -------------------
axA.set_facecolor(SURFACE)
y = np.arange(len(FEATURES))[::-1]
bar_h = 0.36
vals_cov = [summary.set_index('feature').loc[f, 'mean_abs_shap_covered'] for f in FEATURES]
vals_miss = [summary.set_index('feature').loc[f, 'mean_abs_shap_miss'] for f in FEATURES]
pmap = summary.set_index('feature')['mannwhitney_p']
axA.barh(y + bar_h / 2, vals_cov, height=bar_h, color=COLOR_COVERED,
         label=f'Covered correctly (n={n_covered})', zorder=3)
axA.barh(y - bar_h / 2, vals_miss, height=bar_h, color=COLOR_FAILURE,
         label=f'Coverage failure (n={n_failure})', zorder=3)
for yi, vc, vm, f in zip(y, vals_cov, vals_miss, FEATURES):
    axA.text(vc + 0.003, yi + bar_h / 2, f'{vc:.3f}', va='center', fontsize=7.5, color=INK_SECONDARY)
    axA.text(vm + 0.003, yi - bar_h / 2, f'{vm:.3f}', va='center', fontsize=7.5, color=INK_SECONDARY)
    p = pmap[f]
    mark = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))
    axA.text(max(vc, vm) + 0.035, yi, mark, va='center', fontsize=7.5, color=INK_MUTED)
axA.set_yticks(y)
axA.set_yticklabels(FEATURES, fontsize=8)
axA.set_xlim(0, max(vals_miss) * 1.32)
axA.set_xlabel('Mean |SHAP value|', fontsize=8)
axA.tick_params(axis='x', labelsize=7.5)
axA.xaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
axA.set_axisbelow(True)
for spine in ['top', 'right', 'left']:
    axA.spines[spine].set_visible(False)
axA.tick_params(left=False)
axA.set_title('A. Mean |SHAP| per feature, by coverage outcome', fontsize=8.5,
              color=INK_PRIMARY, loc='left')
axA.legend(loc='lower right', frameon=False, fontsize=7.5, labelcolor=INK_SECONDARY)

# --- Panel B: per-sample SHAP for slope -------------------------------------
axB.set_facecolor(SURFACE)
rng = np.random.default_rng(42)
groups_order = ['Coverage failure', 'Covered correctly']
y_positions = {'Coverage failure': 1, 'Covered correctly': 0}
slope_raw_all = shap_df['slope_raw'].values
vmin, vmax = np.percentile(slope_raw_all, [2, 98])
sc = None
for g in groups_order:
    sub = shap_df[shap_df['group'] == g]
    y0 = y_positions[g]
    jitter = rng.uniform(-0.3, 0.3, size=len(sub))
    sc = axB.scatter(sub['slope'], y0 + jitter, c=sub['slope_raw'], cmap=seq_blue_cmap, vmin=vmin, vmax=vmax,
                     s=5, alpha=0.85, linewidths=0, zorder=3)
    axB.plot([sub['slope'].mean()] * 2, [y0 - 0.38, y0 + 0.38], color=INK_PRIMARY, lw=1.6, zorder=4)
axB.axvline(0, color=INK_MUTED, linewidth=0.9, linestyle='--', zorder=2)
axB.set_yticks([0, 1])
axB.set_yticklabels([f'Covered\n(n={n_covered})', f'Failure\n(n={n_failure})'], fontsize=8)
axB.set_ylim(-0.5, 1.5)
axB.set_xlabel('SHAP value for slope (contribution to P(landslide))', fontsize=8)
axB.tick_params(axis='x', labelsize=7.5)
axB.xaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
axB.set_axisbelow(True)
for spine in ['top', 'right', 'left']:
    axB.spines[spine].set_visible(False)
axB.tick_params(left=False)
axB.set_title('B. Per-point SHAP for slope (black bar = group mean)', fontsize=8.5, color=INK_PRIMARY, loc='left')
cbar = fig.colorbar(sc, ax=axB, orientation='vertical', fraction=0.04, pad=0.02)
cbar.set_label('Raw slope (degrees)', fontsize=8, color=INK_SECONDARY)
cbar.ax.tick_params(labelsize=7.5, color=INK_MUTED, labelcolor=INK_SECONDARY)
cbar.outline.set_visible(False)

fig.tight_layout(h_pad=1.2)
import sys as _sys
_sys.path.insert(0, 'scripts')
import fig_style as _fs
_fs.finalize(fig, 'results/shap_coverage_failure_slope.png', width_frac=1.0,
             extra_paths=('figures/fig1_shap.png',))
print('Saved -> results/shap_coverage_failure_slope.png')
