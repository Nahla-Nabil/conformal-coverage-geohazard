"""
Revision-1 figure (R3.8): landslide-class conditional coverage as a smooth function of slope (95 % nominal,
slope-Mondrian LAC thresholds), for the region that fails under each harmonization scheme.
One message: on gentle slopes, mapped landslides are mostly left out of the prediction sets.
Data: results/rev1_wp3c_conditional_curves.csv (spline logistic fit, 500-resample bootstrap 95 % band).
Output: figures/fig_rev1_conditional_coverage.png (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
c = pd.read_csv('results/rev1_wp3c_conditional_curves.csv')
c = c[np.isclose(c.nominal, 0.95) & (c.threshold == 'slope-Mondrian LAC')]
binned = pd.read_csv('results/rev1_wp7_binned_coverage.csv')  # bins split at the Mondrian cutpoints (round 3)
binned = binned[np.isclose(binned.nominal, 0.95)]
PANELS = [('per_region', 'Indonesia', 'A. Indonesia, per-region scaling', S.ORANGE),
          ('hybrid', 'Washington', 'B. Washington, source-unit scaling', S.AQUA)]
fig, axes = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 3.3), sharey=True)
for ax, (sch, reg, title, col) in zip(axes, PANELS):
    for cls, ls, lab in (('landslide', '-', 'Landslide points'), ('non-landslide', ':', 'Non-landslide points')):
        g = c[(c.scheme == sch) & (c.region == reg) & (c.cls == cls)].sort_values('slope')
        g = g[g.slope <= 40]
        if cls == 'landslide':
            ax.fill_between(g.slope, g.ci_lo, g.ci_hi, color=col, alpha=0.22, lw=0)
        ax.plot(g.slope, g.coverage, ls=ls, color=col if cls == 'landslide' else S.INK_SECONDARY, lw=1.6, label=lab)
    bn = binned[(binned.scheme == sch) & (binned.region == reg) & (binned.n > 0)]
    ax.errorbar(bn.slope_mean, bn.coverage, yerr=[bn.coverage - bn.cp_lo, bn.cp_hi - bn.coverage], fmt='o', ms=3.8,
                color=col, mec=S.INK_PRIMARY, mew=0.6, ecolor=S.INK_SECONDARY, elinewidth=0.8, capsize=1.5,
                zorder=4, label='Binned landslide coverage (95 % CI)')
    ax.axhline(0.95, color=S.INK_MUTED, ls='--', lw=0.9, label='Nominal 0.95')
    ax.axvline(7.079, color=S.BASELINE, lw=0.9)
    ax.text(7.4, 0.04, 'low-slope\ncutpoint', fontsize=7.5, color=S.INK_MUTED, va='bottom')
    ax.set_title(title, fontsize=8.5, loc='left', color=S.INK_PRIMARY)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel('Slope (degrees)', fontsize=8)
    ax.tick_params(labelsize=7.5)
axes[0].set_ylabel('Coverage (95 % nominal)', fontsize=8)
h0, l0 = axes[0].get_legend_handles_labels()
h1, l1 = axes[1].get_legend_handles_labels()
from matplotlib.legend_handler import HandlerTuple
fig.legend([h0[0], h1[0], h0[1], (h0[3], h1[3]), h0[2]],
           ['Landslides, spline fit (Indonesia)', 'Landslides, spline fit (Washington)', 'Non-landslides, spline fit',
            'Landslides, binned (95 % CI)', 'Nominal 0.95'],
           handler_map={tuple: HandlerTuple(ndivide=None)},
           loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, -0.01))
fig.subplots_adjust(left=0.11, right=0.98, top=0.9, bottom=0.36, wspace=0.08)
S.finalize(fig, 'figures/fig_rev1_conditional_coverage.png', extra_paths=('figures/fig_rev1_conditional_coverage.pdf',))
