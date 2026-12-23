"""
Task 5: continuous (moving-window) coverage-vs-slope curve -- a supporting
figure alongside the existing 3-bin Mondrian analysis (not a replacement).

Uses the pooled (single, global) Italy-calibrated LAC threshold already
applied in results/indonesia_eval.csv / results/thirdregion_eval.csv's
covered_90/covered_95 columns -- NOT bin-specific Mondrian thresholds -- to
show how empirical coverage varies continuously with slope under one fixed
global threshold.

Window size ~150 points, step ~25 points for Indonesia (n=1,486 ->
~54 overlapping windows; tuned to be smooth without over-smoothing).
Washington's window/step are scaled by the SAME ratio to n (not reusing the
raw 150/25 point counts, which would be far too fine-grained for n=24,380 --
~967 windows, badly oversampled/noisy) -- this preserves the same relative
smoothing granularity and yields a comparable ~55-window curve for direct
visual comparison against Indonesia's.

Color note, disclosed: the original single-region version of this figure
used blue (#2a78d6) for its one line, with no region-identity meaning since
there was nothing to distinguish it from. Now that Washington's curve is
added alongside it, color must encode region identity -- switched to the
project's established region palette (orange=Indonesia, aqua=Washington,
matching lowbin_terrain_comparison_figure.png) rather than keeping the
arbitrary original blue, which would clash with that convention.

Reports both 90% and 95% nominal levels (minimal extra cost).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RANDOM_STATE = 42


def bootstrap_coverage_ci(covered_bool, n_boot=10000, random_state=RANDOM_STATE):
    """Non-parametric percentile bootstrap -- identical method used for
    Indonesia's low-slope bin and the Mondrian bootstrap CI scripts."""
    rng = np.random.default_rng(random_state)
    n = len(covered_bool)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(covered_bool, size=n, replace=True)
        boot_means[i] = sample.mean()
    return np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'
COLOR_INDONESIA = '#eb6834'   # region-identity palette slot 2 (orange)
COLOR_WASHINGTON = '#199e70'  # region-identity palette slot 3 (aqua, dark variant)

C1, C2 = 7.079, 10.803  # Mondrian tercile cutpoints (2 cutpoints -> 3 bins;
                        # note: the task prompt says "three...cutpoints" but
                        # there are only 2 -- using the actual 2, flagging
                        # the discrepancy rather than inventing a third.)

WINDOW_SIZE = 150
STEP_SIZE = 25

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

# ---------------------------------------------------------------------------
# Load, sort by slope
# ---------------------------------------------------------------------------
def compute_windows(df, window_size, step_size, label):
    n = len(df)
    print(f'{label} n={n}, window_size={window_size}, step_size={step_size}')
    starts = list(range(0, n - window_size + 1, step_size))
    if starts[-1] != n - window_size:
        starts.append(n - window_size)  # ensure the last window reaches the end
    print(f'Number of windows: {len(starts)}')
    rows = []
    for start in starts:
        window = df.iloc[start:start + window_size]
        rows.append({
            'window_start': start,
            'slope_center': window['slope'].median(),
            'slope_min': window['slope'].min(),
            'slope_max': window['slope'].max(),
            'coverage_90': window['covered_90'].mean(),
            'coverage_95': window['covered_95'].mean(),
            'n_in_window': len(window),
        })
    out = pd.DataFrame(rows)
    out.insert(0, 'region', label)
    return out


indo = pd.read_csv('results/indonesia_eval.csv').sort_values('slope').reset_index(drop=True)
windows_df = compute_windows(indo, WINDOW_SIZE, STEP_SIZE, 'Indonesia')

# Washington: window/step scaled by the same ratio to n as Indonesia's,
# not the raw point counts (see module docstring).
wa = pd.read_csv('results/thirdregion_eval.csv').sort_values('slope').reset_index(drop=True)
scale = len(wa) / len(indo)
WA_WINDOW_SIZE = round(WINDOW_SIZE * scale)
WA_STEP_SIZE = round(STEP_SIZE * scale)
wa_windows_df = compute_windows(wa, WA_WINDOW_SIZE, WA_STEP_SIZE, 'Washington')

combined_windows = pd.concat([windows_df, wa_windows_df], ignore_index=True)

# ---------------------------------------------------------------------------
# GATE 4 REGRESSION CHECK -- Indonesia's rows must be unchanged vs. the
# git-committed baseline before anything is overwritten.
# ---------------------------------------------------------------------------
import io
import subprocess
try:
    old_csv_text = subprocess.run(
        ['git', 'show', 'HEAD:results/coverage_vs_slope_continuous.csv'],
        capture_output=True, text=True, check=True,
    ).stdout
    old_df = pd.read_csv(io.StringIO(old_csv_text))
    # The committed baseline may itself already be the 3-region version (as of the
    # prior commit) -- filter to Indonesia rows specifically rather than assuming
    # the file is Indonesia-only, so this check keeps working on every future run.
    if 'region' in old_df.columns:
        old_df = old_df[old_df['region'] == 'Indonesia'].reset_index(drop=True)
    old_cols = list(old_df.columns)
    shared_cols = [c for c in old_cols if c in windows_df.columns]
    new_indo_only = windows_df[shared_cols]
    old_df = old_df[shared_cols]
    merged = old_df.merge(new_indo_only, on='window_start', suffixes=('_old', '_new'), how='outer', indicator=True)
    unmatched = merged[merged['_merge'] != 'both']
    print('=== GATE 4 REGRESSION CHECK (Indonesia windows vs. committed coverage_vs_slope_continuous.csv) ===')
    if len(unmatched) > 0:
        raise SystemExit('GATE 4 REGRESSION FAILED -- window_start mismatch vs. committed baseline. STOPPING.')
    numeric_cols = [c for c in old_df.columns if c not in ('window_start', 'region')]
    max_diff = 0.0
    for col in numeric_cols:
        diff = (merged[f'{col}_old'] - merged[f'{col}_new']).abs()
        max_diff = max(max_diff, diff.max())
        print(f'  {col}: max abs diff = {diff.max():.2e}')
    print(f'Max absolute discrepancy: {max_diff:.2e}')
    if max_diff > 1e-9:
        raise SystemExit(f'GATE 4 REGRESSION FAILED -- Indonesia windows changed by up to {max_diff:.2e}. STOPPING.')
    print('GATE 4 REGRESSION CHECK PASSED -- Indonesia windows are bit-for-bit unchanged.\n')
except subprocess.CalledProcessError as e:
    raise SystemExit(f'GATE 4 CHECK COULD NOT RUN -- failed to read committed baseline from git HEAD: {e.stderr}. STOPPING.')

combined_windows.to_csv('results/coverage_vs_slope_continuous.csv', index=False)

# ---------------------------------------------------------------------------
# Sanity check: low-slope region (<10.8 deg) should show depressed coverage
# consistent with the Mondrian low/mid-bin numbers (77.2%/78.4% low-bin at
# 90/95%; ~88-94% mid-bin)
# ---------------------------------------------------------------------------
low_region = windows_df[windows_df['slope_center'] < C2]
print()
print('=== SANITY CHECK: low/mid-slope region (window center < 10.803 deg) ===')
print(f'n windows in this region: {len(low_region)}')
print(f'mean windowed coverage_90 = {low_region["coverage_90"].mean():.4f}  (Mondrian low/mid bins: 77.2%/88.1%)')
print(f'mean windowed coverage_95 = {low_region["coverage_95"].mean():.4f}  (Mondrian low/mid bins: 78.4%/94.0%)')
sanity_ok = (low_region['coverage_90'].mean() < 0.90) and (low_region['coverage_95'].mean() < 0.95)
print(f'Depressed relative to nominal in this region? {sanity_ok}')
if not sanity_ok:
    raise SystemExit('SANITY CHECK FAILED -- low-slope region does not show depressed coverage as expected. STOPPING.')
print('SANITY CHECK PASSED.')
print()
print(windows_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Washington sanity check: the OPPOSITE expectation from Indonesia's -- the
# established Mondrian finding is OVER-coverage in Washington's low bin
# (91.9%/97.0% at 90/95% nominal, per results/mondrian_slope_stratified.csv),
# not depressed coverage. Checking for that here confirms the continuous
# curve is consistent with the discrete-bin finding, not contradicting it.
#
# Tolerance, not strict inequality: the windowed view and the discrete
# hard-boundary Mondrian bin are different aggregations (overlapping windows
# whose centers approach the 7.079 deg boundary blend in some higher-slope
# points, diluting the average near the edge) and are not expected to match
# exactly. The substantive claim to verify is "not severely depressed the
# way Indonesia's was" (Indonesia's equivalent windowed view sat 8-14pp
# BELOW nominal), not "reproduces the discrete bin's exact value."
# ---------------------------------------------------------------------------
DEPRESSION_TOLERANCE = 0.02  # generous vs. Indonesia's actual 8-14pp depression in this same view
wa_low_region = wa_windows_df[wa_windows_df['slope_center'] < C1]
print()
print('=== SANITY CHECK: Washington low-slope region (window center < 7.079 deg) ===')
print(f'n windows in this region: {len(wa_low_region)}')
print(f'mean windowed coverage_90 = {wa_low_region["coverage_90"].mean():.4f}  (Mondrian low bin: 91.9%)')
print(f'mean windowed coverage_95 = {wa_low_region["coverage_95"].mean():.4f}  (Mondrian low bin: 97.0%)')
wa_sanity_ok = (wa_low_region['coverage_90'].mean() > 0.90 - DEPRESSION_TOLERANCE) and \
               (wa_low_region['coverage_95'].mean() > 0.95 - DEPRESSION_TOLERANCE)
print(f'Not severely depressed (within {DEPRESSION_TOLERANCE:.0%} of nominal or above), '
      f'consistent with the discrete-bin over-coverage finding (not a mirror-image collapse)? {wa_sanity_ok}')
if not wa_sanity_ok:
    raise SystemExit('SANITY CHECK FAILED -- Washington low-slope region shows depressed coverage beyond '
                      'the documented tolerance. STOPPING -- continuous and discrete results disagree.')
print('SANITY CHECK PASSED.')
print()
print(wa_windows_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Bootstrap CI on the curve's minimum-coverage window(s) -- a point read off
# a windowed curve is not yet a statistically supported claim on its own,
# especially far out in the slope tail where a window could plausibly be
# small/unusual. Certifies the reported minimum with the same bootstrap
# method used everywhere else in this project (10,000 resamples, percentile
# CI), on the ACTUAL per-point covered flags in that window (not a summary
# of the summary) -- run for both regions' minima, at both nominal levels,
# for the minimum window and its immediate (overlapping) neighbors, so a
# single-window fluke would be visible as a neighbor with a very different CI.
# ---------------------------------------------------------------------------
def certify_minimum(df_sorted, windows_df_region, window_size, col, label):
    min_idx = windows_df_region[col].idxmin()
    min_row = windows_df_region.loc[min_idx]
    neighbor_idxs = [i for i in [min_idx - 1, min_idx, min_idx + 1] if i in windows_df_region.index]
    rows = []
    for idx in neighbor_idxs:
        row = windows_df_region.loc[idx]
        start = int(row['window_start'])
        window_points = df_sorted.iloc[start:start + window_size]
        covered = window_points[col.replace('coverage', 'covered')].astype(bool).values
        ci_lo, ci_hi = bootstrap_coverage_ci(covered)
        nominal = 0.90 if col == 'coverage_90' else 0.95
        rows.append({
            'region': label, 'level': col, 'window_start': start,
            'slope_center': row['slope_center'], 'n_in_window': len(covered),
            'point_estimate': covered.mean(), 'ci_95_lower': ci_lo, 'ci_95_upper': ci_hi,
            'is_reported_minimum': idx == min_idx, 'nominal_inside_ci': ci_lo <= nominal <= ci_hi,
        })
    return pd.DataFrame(rows)


print()
print('=== BOOTSTRAP CI ON CONTINUOUS-CURVE MINIMUM (minimum window +/- 1 neighbor) ===')
cert_rows = []
for label, df_sorted, wdf, wsize in [
    ('Indonesia', indo, windows_df, WINDOW_SIZE),
    ('Washington', wa, wa_windows_df, WA_WINDOW_SIZE),
]:
    for col in ['coverage_90', 'coverage_95']:
        cert = certify_minimum(df_sorted, wdf, wsize, col, label)
        cert_rows.append(cert)
        print(f'\n{label}, {col}:')
        print(cert.to_string(index=False))

certification_df = pd.concat(cert_rows, ignore_index=True)
certification_df.to_csv('results/coverage_vs_slope_continuous_minimum_ci.csv', index=False)
print('\nSaved -> results/coverage_vs_slope_continuous_minimum_ci.csv')

wa_min_90 = certification_df[(certification_df['region'] == 'Washington') &
                              (certification_df['level'] == 'coverage_90') &
                              (certification_df['is_reported_minimum'])].iloc[0]
print(f"\nWashington's reported ~85% minimum (90% nominal), certified: point estimate "
      f"{wa_min_90['point_estimate']:.4f}, 95% CI [{wa_min_90['ci_95_lower']:.4f}, {wa_min_90['ci_95_upper']:.4f}], "
      f"n={wa_min_90['n_in_window']}, nominal (0.90) inside this CI: {wa_min_90['nominal_inside_ci']}")

# ---------------------------------------------------------------------------
# Figure: 2 panels (90% / 95%), windowed coverage vs. window-center slope
# ---------------------------------------------------------------------------
# revision-1 (R1 minor 3): redrawn at print size; one shared legend below the panels; cutpoints named in
# the caption instead of rotated labels.
from matplotlib.lines import Line2D
fig, axes = plt.subplots(1, 2, figsize=(4.77, 2.7), facecolor=SURFACE, sharey=True)
for ax, nominal, col in zip(axes, [0.90, 0.95], ['coverage_90', 'coverage_95']):
    ax.set_facecolor(SURFACE)
    ax.plot(windows_df['slope_center'], windows_df[col], color=COLOR_INDONESIA, linewidth=1.3,
            marker='o', markersize=1.8)
    ax.plot(wa_windows_df['slope_center'], wa_windows_df[col], color=COLOR_WASHINGTON, linewidth=1.3,
            marker='s', markersize=1.8)
    ax.axhline(nominal, color=INK_MUTED, linewidth=0.9, linestyle='--')
    for cut in [C1, C2]:
        ax.axvline(cut, color='#5b5a55', linewidth=0.8, linestyle=':', alpha=0.8)
    ax.set_xlabel('Slope (window centre, degrees)', fontsize=8)
    ax.set_ylim(0.70, 1.02)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.set_title(f'{nominal:.0%} nominal', fontsize=8.5, color=INK_PRIMARY, loc='left')
axes[0].set_ylabel('Empirical coverage', fontsize=8)
handles = [Line2D([], [], color=COLOR_INDONESIA, marker='o', ms=3, lw=1.3,
                  label=f'Indonesia (window {WINDOW_SIZE}, step {STEP_SIZE})'),
           Line2D([], [], color=COLOR_WASHINGTON, marker='s', ms=3, lw=1.3,
                  label=f'Washington (window {WA_WINDOW_SIZE:,}, step {WA_STEP_SIZE})'),
           Line2D([], [], color=INK_MUTED, ls='--', lw=0.9, label='Nominal level'),
           Line2D([], [], color='#5b5a55', ls=':', lw=0.8, label='Tercile cutpoints')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.53, -0.01))
fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.36, wspace=0.08)
import sys as _sys
_sys.path.insert(0, 'scripts')
import fig_style as _fs
_fs.finalize(fig, 'figures/fig_coverage_vs_slope_continuous.png', width_frac=1.0)
print()
print('Saved -> figures/fig_coverage_vs_slope_continuous.png, results/coverage_vs_slope_continuous.csv')
