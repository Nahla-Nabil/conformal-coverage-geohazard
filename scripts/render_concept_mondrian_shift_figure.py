"""
Render the new Figure 1 concept figure: two side-by-side panels showing
REAL (not schematic) Mondrian slope-stratified empirical coverage for
Indonesia vs. Washington at 95% nominal coverage, making the headline claim
visible at a glance -- the same low-slope stratum collapses in one
out-of-distribution region and over-covers in the other.

Replaces figures/fig_concept_overlap.png as Figure 1 CONCEPTUALLY only --
per instructions, that file is left untouched in the repo, this saves to a
new path (figures/fig_concept_mondrian_shift.png).

Data source: results/mondrian_slope_stratified.csv (per-bin empirical
coverage, both regions) and results/mondrian_slope_bootstrap_ci_indonesia.csv
/ results/mondrian_thirdregion_bootstrap_ci.csv (per-bin bootstrap CIs).
Nothing here is recomputed from raw predictions -- all three CSVs are
pre-existing, committed results.

Two flags surfaced explicitly (not silently resolved), per the task's own
request to flag rather than silently pick when something doesn't match:

1. The originating task description assumed Washington's bins come from
   "Washington's own z-score-based cutpoints." That stratification does not
   exist anywhere in this repo. The actual, already-computed Mondrian
   result (mondrian_slope_stratified.py) applies the SAME fixed cutpoints
   derived once from Italy's calibration slope distribution (7.079 deg,
   10.803 deg) to BOTH Indonesia and Washington -- this is a documented,
   deliberate design choice in that script, not an oversight. This figure
   uses the real, existing per-region bins (same cutpoints, region-specific
   n and coverage), NOT a fabricated separate Washington stratification.
2. The task mentioned two "still open" numeric ambiguities (a pooled-gap
   conflict, a Washington sample-size discrepancy) as things to check the
   plotted numbers against. Searching main.tex and every relevant results
   CSV turned up no unresolved conflict on either count: Washington's
   n=24,380 is identical everywhere it appears (thirdregion_eval.csv,
   coverage_results.csv, mondrian_slope_stratified.csv, main.tex Table
   "Cross-regional dataset comparability"), and main.tex Sec. "Stratified
   evaluation" explicitly states the Mondrian-pooled figure (89.2%/93.2%)
   is arithmetically consistent with the original pooled estimate. Neither
   of the two plotted low-slope numbers below is part of an open
   discrepancy as far as this repo's committed files show -- flagged here
   rather than silently assumed clean.

Palette: reuses the exact tokens from render_shap_figure.py (surface/ink/
gridline/baseline) and the established categorical colors already in use
elsewhere in this repo -- COLOR_FAILURE (#eb6834) is the same hex already
used as both "coverage failure" (render_shap_figure.py) and "Indonesia"
(render_region_comparison_figure.py); COLOR_WASHINGTON (#199e70) is the
same region-identity aqua from render_study_area_map.py /
render_region_comparison_figure.py. Every use of color is labeled in the
shared legend below, per the repo convention that color meaning is never
assumed obvious across figures.
"""

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NOMINAL = 0.95  # per task spec: both panels plotted at the 95% nominal level

# --- palette (matches render_shap_figure.py / render_region_comparison_figure.py) ---
INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_FAILURE = '#eb6834'      # = COLOR_INDONESIA elsewhere; "failure/Indonesia" semantic
COLOR_WASHINGTON = '#199e70'   # region-identity aqua; doubles as "safe/over" here, not red
COLOR_NEUTRAL = BASELINE       # mid/high, non-highlighted strata

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

BIN_ORDER = ['low', 'mid', 'high']

# ---------------------------------------------------------------------------
# Load data -- read directly from committed results, nothing recomputed
# ---------------------------------------------------------------------------
per_bin = pd.read_csv('results/mondrian_slope_stratified.csv')
per_bin = per_bin[per_bin['bin'].isin(BIN_ORDER)]  # drop the pooled row
indo_ci = pd.read_csv('results/mondrian_slope_bootstrap_ci_indonesia.csv')
wa_ci = pd.read_csv('results/mondrian_thirdregion_bootstrap_ci.csv')

pb95 = per_bin[np.isclose(per_bin['nominal_coverage'], NOMINAL)].set_index('bin').loc[BIN_ORDER]
indo_ci95 = indo_ci[np.isclose(indo_ci['nominal_coverage'], NOMINAL)].set_index('bin').loc[BIN_ORDER]
wa_ci95 = wa_ci[np.isclose(wa_ci['nominal_coverage'], NOMINAL)].set_index('bin').loc[BIN_ORDER]

indo_cov = pb95['empirical_coverage'].values
wa_cov = pb95['wa_empirical_coverage'].values
indo_n = pb95['n_indonesia'].values
wa_n = pb95['n_washington'].values

indo_lo = indo_ci95['ci_95_lower'].values
indo_hi = indo_ci95['ci_95_upper'].values
wa_lo = wa_ci95['ci_95_lower'].values
wa_hi = wa_ci95['ci_95_upper'].values

# Slope-range x-tick labels, parsed straight out of the existing slope_range
# strings rather than re-deriving/hardcoding the tercile cutpoints.
def parse_bounds(s):
    return [float(x) for x in re.findall(r'-?\d+\.\d+', s)]

c1 = parse_bounds(pb95.loc['low', 'slope_range'])[0]
c2 = parse_bounds(pb95.loc['mid', 'slope_range'])[1]
xtick_labels = [f'Low\n(≤{c1:.2f}°)', f'Mid\n({c1:.2f}–{c2:.2f}°)', f'High\n(>{c2:.2f}°)']

# ---------------------------------------------------------------------------
# Sanity checks (printed + asserted) before the figure is trusted
# ---------------------------------------------------------------------------
print('=== SANITY CHECK: plotted values vs. manuscript-reported numbers ===')
print(f"Indonesia low-slope, 95% nominal: coverage={indo_cov[0]*100:.2f}%  "
      f"CI=[{indo_lo[0]*100:.2f}%, {indo_hi[0]*100:.2f}%]  n={indo_n[0]}  "
      f"(source: results/mondrian_slope_stratified.csv, "
      f"results/mondrian_slope_bootstrap_ci_indonesia.csv)")
print(f"Washington low-slope, 95% nominal: coverage={wa_cov[0]*100:.2f}%  "
      f"CI=[{wa_lo[0]*100:.2f}%, {wa_hi[0]*100:.2f}%]  n={wa_n[0]}  "
      f"(source: results/mondrian_slope_stratified.csv, "
      f"results/mondrian_thirdregion_bootstrap_ci.csv)")

assert abs(indo_cov[0] * 100 - 78.4) < 0.1, \
    f"Indonesia low-slope value {indo_cov[0]*100:.2f}% does not match manuscript's reported 78.4%"
assert abs(wa_cov[0] * 100 - 97.0) < 0.1, \
    f"Washington low-slope value {wa_cov[0]*100:.2f}% does not match manuscript's reported 97.0%"
print('Both values match main.tex (summary-of-evidence table, row 5 & row 7: "77.2%/78.4%" '
      'and "91.9%/97.0%") within 0.1pp. PASSED.')
print()
print('=== FLAGS (per task request: flag rather than silently pick) ===')
print('1. No "z-score-based" Washington stratification exists in this repo -- Washington uses the '
      'SAME fixed Italy-derived cutpoints as Indonesia (mondrian_slope_stratified.py, by design). '
      'Used the real existing per-region bins instead of fabricating a separate scheme.')
print('2. Checked main.tex + all Washington-n-bearing result CSVs for the "pooled gap conflict" / '
      '"Washington sample size discrepancy" mentioned in the task: found no unresolved conflict '
      '(n=24,380 is consistent everywhere; main.tex states the Mondrian-pooled figure is '
      'arithmetically consistent with the original pooled estimate). Neither plotted number here '
      'appears to be one of those open ambiguities as far as the committed repo shows.')
print()

# ---------------------------------------------------------------------------
# Figure: 2 panels, matched y-axis, low-slope stratum highlighted per region
# ---------------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5.8), facecolor=SURFACE)
YLIM = (0.65, 1.03)

panels = [
    (axL, indo_cov, indo_lo, indo_hi, indo_n, COLOR_FAILURE,
     'Indonesia: low-slope under-coverage'),
    (axR, wa_cov, wa_lo, wa_hi, wa_n, COLOR_WASHINGTON,
     'Washington: low-slope over-coverage'),
]

for ax, cov, lo, hi, n, highlight_color, title in panels:
    ax.set_facecolor(SURFACE)
    x = np.arange(3)
    colors = [highlight_color, COLOR_NEUTRAL, COLOR_NEUTRAL]
    err_lo = cov - lo
    err_hi = hi - cov

    ax.bar(x, cov, width=0.55, color=colors, zorder=3,
           yerr=[err_lo, err_hi], capsize=5,
           error_kw={'ecolor': INK_SECONDARY, 'elinewidth': 1.2, 'zorder': 4})

    ax.axhline(NOMINAL, color=INK_MUTED, linewidth=1.3, linestyle='--', zorder=2)

    for xi, c, l, h, ni in zip(x, cov, lo, hi, n):
        is_low = (xi == 0)
        label = f'{c*100:.1f}%\n[{l*100:.1f}, {h*100:.1f}]\nn={ni}' if is_low else f'{c*100:.1f}%'
        ax.text(xi, h + 0.015, label, ha='center', va='bottom',
                 fontsize=8.8 if is_low else 8.2,
                 fontweight='bold' if is_low else 'normal',
                 color=INK_SECONDARY, linespacing=1.35)

    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=9.5)
    ax.tick_params(axis='x', pad=6)
    ax.set_ylim(*YLIM)
    ax.set_ylabel('Empirical coverage' if ax is axL else '', fontsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v*100:.0f}%')
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.spines['left'].set_color(BASELINE)
    ax.set_title(title, fontsize=11, color=INK_SECONDARY, loc='left', pad=10, fontweight='bold')

assert axL.get_ylim() == axR.get_ylim() == YLIM, 'Panels do not share identical y-axis limits'
print(f'Confirmed both panels share identical y-axis limits: {YLIM}')

fig.suptitle('Mondrian calibration reveals opposite low-slope behavior across regions',
             fontsize=12.5, color=INK_PRIMARY, y=1.01, fontweight='bold')

legend_elems = [
    Patch(facecolor=COLOR_FAILURE, label='Indonesia low-slope (under-coverage)'),
    Patch(facecolor=COLOR_WASHINGTON, label='Washington low-slope (over-coverage)'),
    Patch(facecolor=COLOR_NEUTRAL, label='Mid / high strata (near-nominal, both regions)'),
    Line2D([0], [0], color=INK_MUTED, linestyle='--', linewidth=1.3, label='95% nominal target'),
]
fig.legend(handles=legend_elems, loc='lower center', ncol=4, frameon=False,
           fontsize=8.8, labelcolor=INK_SECONDARY, bbox_to_anchor=(0.5, -0.04))

fig.tight_layout(rect=[0, 0.04, 1, 0.98])
fig.savefig('figures/fig_concept_mondrian_shift.png', dpi=300, facecolor=SURFACE, bbox_inches='tight')
print()
print('Saved -> figures/fig_concept_mondrian_shift.png')
print('figures/fig_concept_overlap.png left untouched (not deleted/overwritten), per instructions.')
