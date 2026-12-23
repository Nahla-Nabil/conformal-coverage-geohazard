"""
Figure 1 (redesign 2026-10-13): slope distributions and what the model sees under each harmonization scheme.
One message: Indonesia's and Washington's slopes are steeper than Italy's, and per-region scaling re-maps them onto the
Italian scale, so a gentle target slope is presented to the model as flatter still (an Indonesian 5 deg slope reads as an
Italian 2.4 deg slope).
A: raw slope in degrees (what the model sees under source-unit scaling).
B: slope as presented to the model under per-region scaling, expressed in Italian-equivalent degrees
   (Italian training mean + z x Italian training sd, with z standardized within the target region).
Colours: region roles (fig_style). Dashed: Mondrian tercile cutpoints from the Italian calibration set.
Gate: Italian-equivalent of an Indonesian 5 deg slope = 2.42 deg (manuscript, Section 3.3).
Output: figures/fig_slope_overlap_real.png (+ .pdf) (file name kept: the manuscript includes it)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D

sys.path.insert(0, 'scripts')
import fig_style as S
from rev1_common import load_regions, split_italy, tercile_cutpoints

S.apply_style()
it, ind, wa = load_regions()
tr, cal, te = split_italy(it)
mi, si = tr.slope.mean(), tr.slope.std(ddof=0)
c1, c2 = tercile_cutpoints(cal.slope.values)


def italian_equiv(s):
    return mi + (s - s.mean()) / s.std(ddof=0) * si


eq5 = mi + (5 - ind.slope.mean()) / ind.slope.std(ddof=0) * si
assert round(eq5, 2) == 2.42, eq5
SERIES = [('Italy', cal.slope.values, cal.slope.values, f'Italy calibration set (n = {len(cal):,})'),
          ('Indonesia', ind.slope.values, italian_equiv(ind.slope.values), f'Indonesia (n = {len(ind):,})'),
          ('Washington', wa.slope.values, italian_equiv(wa.slope.values), f'Washington (n = {len(wa):,})')]
fig, axes = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 2.75), sharey=False)
for k, ax in enumerate(axes):
    grid = np.linspace(-5 if k else 0, 60 if k == 0 else 35, 600)
    for reg, raw, eq, lab in SERIES:
        v = raw if k == 0 else eq
        dens = gaussian_kde(v)(grid)
        col = S.REGION_COLOR[reg]
        ax.fill_between(grid, dens, color=col, alpha=0.10, lw=0)
        ax.plot(grid, dens, color=col, lw=1.6, label=lab)
    for c in (c1, c2):
        ax.axvline(c, color=S.INK_MUTED, ls='--', lw=0.9)
    ax.set_xlabel('Slope (degrees)' if k == 0 else 'Slope seen by the model (Italian-equivalent °)', fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(bottom=0)
    ax.set_yticks([])
axes[0].set_title('A. Raw slope (source-unit scaling)', fontsize=8.5, loc='left', color=S.INK_PRIMARY)
axes[1].set_title('B. Per-region scaling', fontsize=8.5, loc='left', color=S.INK_PRIMARY)
axes[0].set_ylabel('Density', fontsize=8)
axes[0].set_xlim(0, 60)
axes[1].set_xlim(-5, 35)
# the 5 deg example
y5 = axes[1].get_ylim()[1] * 0.80
axes[0].annotate('Indonesian 5°', (5, 0), xytext=(15, axes[0].get_ylim()[1] * 0.62), ha='left', va='center', fontsize=7.5,
                 color=S.INDONESIA, bbox=dict(boxstyle='round,pad=0.15', fc=S.SURFACE, ec='none', alpha=0.9),
                 arrowprops=dict(arrowstyle='-|>', color=S.INDONESIA, lw=0.9))
axes[1].annotate(f'an Indonesian 5° slope\nreads as {eq5:.1f}°', (eq5, 0), xytext=(eq5 + 15.5, y5), ha='left', va='center', bbox=dict(boxstyle='round,pad=0.15', fc=S.SURFACE, ec='none', alpha=0.9),
                 fontsize=7.5, color=S.INDONESIA, arrowprops=dict(arrowstyle='-|>', color=S.INDONESIA, lw=0.9))
h, l = axes[0].get_legend_handles_labels()
h.append(Line2D([], [], color=S.INK_MUTED, ls='--', lw=0.9))
l.append('Tercile cutpoints (7.08°, 10.80°)')
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, -0.01))
fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.36, wspace=0.12)
S.finalize(fig, 'figures/fig_slope_overlap_real.png', extra_paths=('figures/fig_slope_overlap_real.pdf',))
