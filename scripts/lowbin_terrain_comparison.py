"""
Confound check, run BEFORE trusting any SHAP-based causal story about
Washington's reversed low-slope coverage result: is Washington's low-slope
(<=7.079 deg) bin geomorphologically the SAME kind of terrain as Indonesia's
low-slope bin (just scored differently by the model), or is it a
structurally DIFFERENT kind of terrain that happens to share the same slope
range? Compares the full distributions of the three non-slope features
(curvature, northness, eastness) between the two regions' low-slope subsets.

Same style as Addition C (render_feature_distribution_figure.py): descriptive
stats table + a visual distribution check. Colored by REGION here (not by
class, since Addition C's blue/no-landslide vs orange/landslide encoding
means something different -- reusing it here for a region comparison would
conflate two different color codings, which CLAUDE.md's figure convention
explicitly warns against). Uses the project's region-identity palette:
Indonesia = orange (#eb6834, slot 2), Washington = aqua (#199e70, slot 3).

Both a Mann-Whitney U test (significance) and an effect-size measure
(standardized mean difference) are reported per feature -- with n=167 vs
n=7,523, a plain p-value would be close to guaranteed "significant" even for
a trivially small difference, so effect size is what should actually drive
the "meaningfully different" call, not the p-value alone.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_INDONESIA = '#eb6834'  # region-identity palette slot 2 (orange)
COLOR_WASHINGTON = '#199e70'  # region-identity palette slot 3 (aqua, dark variant)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

C1 = 7.079  # low-slope tercile cutpoint, Italy-calibration-derived (see mondrian_slope_stratified.py)
FEATURES = ['curvature', 'northness', 'eastness']
FEATURE_LABELS = {'curvature': 'Curvature', 'northness': 'Northness', 'eastness': 'Eastness'}

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

indo_full = pd.read_csv('results/indonesia_eval.csv')
wa_full = pd.read_csv('results/thirdregion_eval.csv')

indo_low = indo_full[indo_full['slope'] <= C1]
wa_low = wa_full[wa_full['slope'] <= C1]

print(f'Indonesia low-slope bin: n={len(indo_low)}  slope range=[{indo_low["slope"].min():.3f}, {indo_low["slope"].max():.3f}]')
print(f'Washington low-slope bin: n={len(wa_low)}  slope range=[{wa_low["slope"].min():.3f}, {wa_low["slope"].max():.3f}]')
print('(Both bins share the same upper bound by construction -- the cutpoint c1 -- confirming the two '
      'bins being compared are actually slope-matched, not an artifact of different cutpoints.)')
print()

# =============================================================================
# Descriptive stats + Mann-Whitney + effect size, per feature
# =============================================================================
rows = []
for feat in FEATURES:
    a = indo_low[feat].values
    b = wa_low[feat].values
    u_stat, p_val = mannwhitneyu(a, b, alternative='two-sided')
    pooled_std = np.sqrt(((len(a) - 1) * a.std(ddof=1)**2 + (len(b) - 1) * b.std(ddof=1)**2) / (len(a) + len(b) - 2))
    std_mean_diff = (b.mean() - a.mean()) / pooled_std if pooled_std > 0 else np.nan  # Cohen's d, WA - Indonesia
    rows.append({
        'feature': feat,
        'indo_n': len(a), 'indo_mean': a.mean(), 'indo_median': np.median(a), 'indo_std': a.std(),
        'indo_min': a.min(), 'indo_max': a.max(),
        'wa_n': len(b), 'wa_mean': b.mean(), 'wa_median': np.median(b), 'wa_std': b.std(),
        'wa_min': b.min(), 'wa_max': b.max(),
        'mannwhitney_p': p_val,
        'cohens_d_wa_minus_indo': std_mean_diff,
    })
summary = pd.DataFrame(rows)
summary.to_csv('results/lowbin_terrain_comparison_summary.csv', index=False)

print('=== LOW-SLOPE BIN: CURVATURE / NORTHNESS / EASTNESS, INDONESIA vs WASHINGTON ===')
print(summary[['feature', 'indo_n', 'indo_mean', 'indo_median', 'indo_std', 'indo_min', 'indo_max',
                'wa_n', 'wa_mean', 'wa_median', 'wa_std', 'wa_min', 'wa_max',
                'mannwhitney_p', 'cohens_d_wa_minus_indo']].to_string(index=False))
print()

print('=== EFFECT-SIZE READ (|Cohen\'s d|: <0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >0.8 large) ===')
for _, r in summary.iterrows():
    d = abs(r['cohens_d_wa_minus_indo'])
    if d < 0.2:
        tier = 'negligible'
    elif d < 0.5:
        tier = 'small'
    elif d < 0.8:
        tier = 'medium'
    else:
        tier = 'large'
    print(f"  {r['feature']:10s}: d={r['cohens_d_wa_minus_indo']:+.3f} ({tier}); Mann-Whitney p={r['mannwhitney_p']:.2e}")
print()

# =============================================================================
# Visual check: overlaid density/violin comparison, region-colored
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), facecolor=SURFACE)
fig.suptitle('Low-slope bin (≤ 7.079°) terrain composition: Indonesia vs Washington',
             fontsize=12.5, color=INK_PRIMARY, fontweight='bold', x=0.02, ha='left', y=1.02)

for ax, feat in zip(axes, FEATURES):
    ax.set_facecolor(SURFACE)
    data = [indo_low[feat].values, wa_low[feat].values]
    parts = ax.violinplot(data, positions=[1, 2], widths=0.7, showmedians=True)
    for pc, color in zip(parts['bodies'], [COLOR_INDONESIA, COLOR_WASHINGTON]):
        pc.set_facecolor(color)
        pc.set_edgecolor(SURFACE)
        pc.set_alpha(0.85)
    for key in ('cmins', 'cmaxes', 'cbars', 'cmedians'):
        if key in parts:
            parts[key].set_color(INK_SECONDARY)
            parts[key].set_linewidth(1)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Indonesia', 'Washington'], fontsize=9.5)
    ax.set_title(FEATURE_LABELS[feat], fontsize=10.5, color=INK_SECONDARY, loc='left', pad=8)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(left=False)

handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_INDONESIA, alpha=0.85),
           plt.Rectangle((0, 0), 1, 1, color=COLOR_WASHINGTON, alpha=0.85)]
fig.legend(handles, ['Indonesia', 'Washington'], loc='upper right', frameon=False, fontsize=9,
           bbox_to_anchor=(0.99, 1.02))

fig.text(0.02, 0.01,
         'Both subsets restricted to slope <= 7.079° (the Italy-calibration-derived low-slope tercile cutpoint). '
         'Compares whether "low slope" reflects the same kind of terrain in both regions.',
         fontsize=7.5, color=INK_MUTED, ha='left', va='bottom')

fig.tight_layout(rect=[0, 0.05, 1, 0.90])
fig.savefig('results/lowbin_terrain_comparison_figure.png', dpi=200, facecolor=SURFACE)
print('Saved -> results/lowbin_terrain_comparison_summary.csv, results/lowbin_terrain_comparison_figure.png')
