"""
Task 2: real (data-derived) slope distribution figure, Italy calibration set
vs Indonesia full set -- replaces the schematic top panel of
figures/fig_concept_overlap.png conceptually, but saved as a NEW file
(figures/fig_slope_overlap_real.png) so the original schematic isn't lost.

Italy calibration set = the same 1,104-point Italy calibration set used to
derive the Mondrian tercile cutpoints (reconstructed via the same
two-stage train_test_split block, verbatim, RANDOM_STATE=42).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = 'target'
C1, C2 = 7.079, 10.803  # Mondrian tercile cutpoints, from Italy calibration set's raw slope

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'
COLOR_ITALY = '#2a78d6'
COLOR_INDONESIA = '#eb6834'

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

# ---------------------------------------------------------------------------
# Reconstruct Italy calibration set (verbatim split block)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(
    italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE
)
ita_cal, ita_test = train_test_split(
    ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE
)

italy_slope = ita_cal['slope'].values
indo_slope = indonesia['slope'].values

# ---------------------------------------------------------------------------
# Sanity check (printed, per task spec -- compares against manuscript-text
# numbers). NOTE: the manuscript's "Italy mean 9.7, max 30.4" refers to the
# FULL Italy dataset (n=7,360), not the 1,104-point calibration subset
# plotted here -- printing both for clarity rather than asserting a false
# equivalence between a subsample and the full population.
# ---------------------------------------------------------------------------
print('=== SANITY CHECK ===')
print(f'Italy calibration subset (n={len(italy_slope)}): mean={italy_slope.mean():.4f}, '
      f'std={italy_slope.std():.4f}, max={italy_slope.max():.4f}')
print(f'  (manuscript text reports FULL Italy set, n=7360: mean=9.7038, max=30.4377 -- '
      f'a 1,104-point stratified subsample should be close but is not expected to hit the exact max)')
print(f'Indonesia full set (n={len(indo_slope)}): mean={indo_slope.mean():.4f}, std={indo_slope.std():.4f}')

indo_eval = pd.read_csv('results/indonesia_eval.csv')
fail_mean = indo_eval.loc[~indo_eval['covered_95'], 'slope'].mean()
cov_mean = indo_eval.loc[indo_eval['covered_95'], 'slope'].mean()
print(f'  cross-check -- Indonesia failure-group mean={fail_mean:.4f} (expect ~12.9), '
      f'covered-group mean={cov_mean:.4f} (expect ~19.3)')
assert abs(fail_mean - 12.9) <= 0.05 and abs(cov_mean - 19.3) <= 0.05, 'Sanity check FAILED on subgroup means'
print('SANITY CHECK PASSED (subgroup cross-check matches within tolerance).')
print()

# ---------------------------------------------------------------------------
# KDE (smoother than a histogram given Italy-cal n=1,104 vs Indonesia n=1,486
# -- comparable sample sizes, KDE is not noisy here)
# ---------------------------------------------------------------------------
x_grid = np.linspace(0, max(italy_slope.max(), indo_slope.max()) * 1.05, 500)
kde_italy = gaussian_kde(italy_slope)(x_grid)
kde_indo = gaussian_kde(indo_slope)(x_grid)
overlap = np.minimum(kde_italy, kde_indo)

fig, ax = plt.subplots(figsize=(8.5, 5.5), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

ax.fill_between(x_grid, overlap, color=INK_SECONDARY, alpha=0.25, zorder=2, label='Overlap region')
ax.plot(x_grid, kde_italy, color=COLOR_ITALY, linewidth=2.2, zorder=3, label=f'Italy calibration set (n={len(italy_slope)})')
ax.fill_between(x_grid, kde_italy, color=COLOR_ITALY, alpha=0.12, zorder=1)
ax.plot(x_grid, kde_indo, color=COLOR_INDONESIA, linewidth=2.2, zorder=3, label=f'Indonesia full set (n={len(indo_slope)})')
ax.fill_between(x_grid, kde_indo, color=COLOR_INDONESIA, alpha=0.12, zorder=1)

for cut, label in [(C1, f'{C1}°'), (C2, f'{C2}°')]:
    ax.axvline(cut, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=4)

ax.set_xlabel('Slope (degrees)', fontsize=10.5)
ax.set_ylabel('Density', fontsize=10.5)

ymax = ax.get_ylim()[1]
# revision-1: cutpoint labels placed below the x range of the curves' peak, horizontal, so they do not
# sit on the Italy density curve at print size
ax.text(C1 - 0.4, ymax * 0.03, f'{C1:.2f}°', ha='right', va='bottom', fontsize=8.5, color=INK_SECONDARY)
ax.text(C2 + 0.4, ymax * 0.03, f'{C2:.2f}°', ha='left', va='bottom', fontsize=8.5, color=INK_SECONDARY)

ax.xaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
ax.set_axisbelow(True)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color(BASELINE)
ax.spines['left'].set_color(BASELINE)
ax.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK_SECONDARY)

import sys
sys.path.insert(0, 'scripts')
import fig_style
fig_style.finalize_resize(fig, 'figures/fig_slope_overlap_real.png', width_frac=1.0, height_scale=1.1,
                          tight_rect=[0, 0, 1, 1])  # revision-1: print-size fonts (R1 minor 3)
print('Saved -> figures/fig_slope_overlap_real.png')
