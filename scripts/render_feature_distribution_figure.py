"""
Addition C: feature-distribution comparison, Italy vs Indonesia vs
Washington, by class.

2x2 grid, one panel per feature (slope, curvature, northness, eastness),
each with 6 grouped violin plots: Italy-neg, Italy-pos, Indonesia-neg,
Indonesia-pos, Washington-neg, Washington-pos (blue=class 0, orange=class 1
-- unchanged from the original design; confirmed with the user to keep
color encoding class-based rather than switching to region-based, since
the figure's original semantic and legend should not change just because a
third region was added).

Washington's region identity is cued via an ACCENT, not a new fill color:
its two x-axis tick labels are colored in the project's established
region-identity aqua (matching lowbin_terrain_comparison_figure.png and the
continuous coverage-vs-slope curve), so a reader can spot which pair is
Washington's without a legend lookup, while the actual violin fill stays
blue/orange like every other region -- this avoids "improvising a new
color" for Washington while also avoiding a second, conflicting color
semantic in one figure (CLAUDE.md's own rule: the same colors must not mean
different things across -- or within -- figures).

Curvature axis handling, now for three regions: THREE separate y-axes (one
per region), not a shared Indonesia/Washington axis. A shared-axis version
was tried first, reasoning that Indonesia and Washington are the "same
order of magnitude" (std ratio ~3.6x, see lowbin_terrain_comparison.py's
cross-region point-level comparison) -- but rendering it showed the exact
flattening problem this whole per-region-axis design exists to avoid:
Washington's wider range (up to +-0.5) still dominated the shared axis
enough to flatten Indonesia's violins (range -0.025 to +0.018) into
invisible slivers, visually erasing the similarity the shared axis was
meant to show. Three separate, auto-scaled axes (Washington's offset
further outward) let each region's actual distribution shape read clearly;
the "same order of magnitude" finding is stated in the caption text instead
of relied on visually.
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

COLOR_CLASS0 = '#898781'   # class role NO_LANDSLIDE (fig_style, semantic colours 2026-10-13)
COLOR_CLASS1 = '#8b4513'   # class role LANDSLIDE (fig_style)
COLOR_WASHINGTON_ACCENT = '#199e70'  # region-identity palette slot 3 (aqua, dark variant) -- tick-label accent only

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

FEATURES = ['slope', 'curvature', 'northness', 'eastness']
FEATURE_LABELS = {
    'slope': 'Slope (degrees)',
    'curvature': 'Curvature',
    'northness': 'Northness',
    'eastness': 'Eastness',
}

df = pd.read_csv('data/combined_common4_predictors_3region.csv')

groups = [
    ('Italy\nno landslide', df[(df.region == 'Italy') & (df.target == 0)]),
    ('Italy\nlandslide', df[(df.region == 'Italy') & (df.target == 1)]),
    ('Indonesia\nno landslide', df[(df.region == 'Indonesia') & (df.target == 0)]),
    ('Indonesia\nlandslide', df[(df.region == 'Indonesia') & (df.target == 1)]),
    ('Washington\nno landslide', df[(df.region == 'USA-WA') & (df.target == 0)]),
    ('Washington\nlandslide', df[(df.region == 'USA-WA') & (df.target == 1)]),
]
group_colors = [COLOR_CLASS0, COLOR_CLASS1, COLOR_CLASS0, COLOR_CLASS1, COLOR_CLASS0, COLOR_CLASS1]

# ---------------------------------------------------------------------------
# Summary CSV
# ---------------------------------------------------------------------------
rows = []
for feat in FEATURES:
    for label, gdf in groups:
        region, cls = label.replace('\n', ' ').split(' ', 1)
        vals = gdf[feat]
        rows.append({
            'feature': feat, 'region': region, 'class': cls, 'n': len(vals),
            'mean': vals.mean(), 'median': vals.median(), 'std': vals.std(),
            'min': vals.min(), 'max': vals.max(),
        })
summary = pd.DataFrame(rows)
summary.to_csv('results/feature_distribution_summary.csv', index=False)
print('=== Group sizes ===')
print(summary[summary['feature'] == 'slope'][['region', 'class', 'n']].to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
# revision-1 (R1 minor 3): redrawn at print size. One tick label per region (class shown by colour +
# legend) so labels cannot collide; curvature is shown as within-region z-scores on one axis, with each
# region's raw standard deviation printed under its label (replaces the three stacked y-axes).
from matplotlib.patches import Patch
fig, axes = plt.subplots(2, 2, figsize=(4.77, 4.9), facecolor=SURFACE)
pair_centers = [1.0, 2.6, 4.2]
x_positions = [0.7, 1.3, 2.3, 2.9, 3.9, 4.5]
REGIONS = ['Italy', 'Indonesia', 'Washington']


def style_violin(parts, colors):
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_edgecolor(SURFACE)
        pc.set_alpha(0.85)
        pc.set_linewidth(0.5)
    for key in ('cmins', 'cmaxes', 'cbars', 'cmedians'):
        if key in parts:
            parts[key].set_color(INK_SECONDARY)
            parts[key].set_linewidth(0.7)


raw_sd = {r: df[df.region == {'Italy': 'Italy', 'Indonesia': 'Indonesia', 'Washington': 'USA-WA'}[r]]['curvature'].std()
          for r in REGIONS}
for ax, feat in zip(axes.flat, FEATURES):
    ax.set_facecolor(SURFACE)
    data = []
    for (label, gdf), r in zip(groups, [REGIONS[i // 2] for i in range(6)]):
        v = gdf[feat].values
        if feat == 'curvature':
            reg = df[df.region == {'Italy': 'Italy', 'Indonesia': 'Indonesia', 'Washington': 'USA-WA'}[r]]['curvature']
            v = (v - reg.mean()) / reg.std()
        data.append(v)
    parts = ax.violinplot(data, positions=x_positions, widths=0.55, showmedians=True, showextrema=False)
    style_violin(parts, group_colors)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(left=False, labelsize=7.5)
    ax.set_xticks(pair_centers)
    if feat == 'curvature':
        ax.set_ylim(-5, 5)
        ax.set_xticklabels([f'{r}\nSD {raw_sd[r]:.1e}' for r in REGIONS], fontsize=7.5)
        ax.set_title('Curvature (within-region z-score)', fontsize=8.5, color=INK_PRIMARY, loc='left')
    else:
        ax.set_xticklabels(REGIONS, fontsize=7.5)
        ax.set_title(FEATURE_LABELS[feat], fontsize=8.5, color=INK_PRIMARY, loc='left')
    for lab, c in zip(ax.get_xticklabels(), ('#2a78d6', '#eb6834', '#1a9e72')):  # region roles
        lab.set_color(c)
fig.legend(handles=[Patch(color=COLOR_CLASS0, label='No landslide'), Patch(color=COLOR_CLASS1, label='Landslide')],
           loc='lower center', ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=1.0, w_pad=1.0)
import sys as _sys
_sys.path.insert(0, 'scripts')
import fig_style as _fs
_fs.finalize(fig, 'results/feature_distribution_figure.png', width_frac=1.0,
             extra_paths=('figures/fig_feature_distribution.png', 'figures/fig_feature_distribution.pdf'))
print('Saved -> results/feature_distribution_figure.png, results/feature_distribution_summary.csv')
