"""
Revision-1 figure (R3.11, R3.12; round-2 efficiency panels): low-slope recalibration, three arms on identical test
partitions (95 % nominal).
Top row: coverage. A few labelled target-region low-slope points restore coverage when used on their own; mixing them
into the much larger source calibration set barely moves it.
Bottom row: share of two-class prediction sets in each arm, against the same stratum on the Italian test set, showing
that the restored coverage comes mostly from two-class sets.
Data: results/rev1_wp4b_recal_efficiency_lowslope.csv (30 test partitions x 20 calibration draws; band = +-1 SD;
coverage identical to results/rev1_wp4_recal_lowslope.csv by the gate in rev1_wp4b_recal_efficiency.py);
in-distribution reference from results/rev1_wp6_indist_efficiency.csv.
Output: figures/fig_rev1_recalibration_3arm.png (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
L = pd.read_csv('results/rev1_wp4b_recal_efficiency_lowslope.csv')
L = L[np.isclose(L.nominal, 0.95)].copy()
L['two_class'] = 1 - L.singleton_rate - L.empty_rate
R = pd.read_csv('results/rev1_wp6_indist_efficiency.csv')
ref_two = R[R.group.str.startswith('low') & np.isclose(R.nominal, 0.95)].two_class_rate.iloc[0]

PANELS = [('per_region', 'Indonesia', 'Indonesia, per-region scaling'),
          ('hybrid', 'Washington', 'Washington, source-unit scaling')]
ARMS = [('target-only', 'Target-only calibration (region colour)', None, 'o', '-'),  # redesign: target data in the target region's colour
        ('mixed', 'Source + target (mixed)', S.INK_SECONDARY, 's', '-')]
ROWS = [('coverage', 'Low-slope coverage', (0.70, 1.02), 0.95, 'Nominal 0.95'),
        ('two_class', 'Share of two-class sets', (0.0, 1.02), ref_two, f'Italy test, same stratum ({ref_two:.0%})')]
fig, axes = plt.subplots(2, 2, figsize=(S.TEXTWIDTH_IN, 4.6), sharex=True)
letters = iter('ABCD')
for r, (col_name, ylab, ylim, ref, ref_lab) in enumerate(ROWS):
    for c, (sch, reg, title) in enumerate(PANELS):
        ax = axes[r, c]
        g = L[(L.scheme == sch) & (L.region == reg)]
        src = g[g.arm == 'source-only'][col_name]
        ax.axhspan(src.mean() - src.std(), src.mean() + src.std(), color=S.ITALY, alpha=0.10, lw=0)
        ax.axhline(src.mean(), color=S.ITALY, lw=1.3, ls='-.', label='Source-only (Italy) calibration')
        for arm, lab, colr, mk, ls in ARMS:
            colr = colr or S.REGION_COLOR[reg]
            a = g[g.arm == arm].groupby('k_target')[col_name].agg(['mean', 'std']).reset_index()
            a = a[a.k_target >= 20]  # k = 10 cannot reach 95 % (q_hat = 1, trivial full sets)
            ax.fill_between(a.k_target, a['mean'] - a['std'], a['mean'] + a['std'], color=colr, alpha=0.18, lw=0)
            ax.plot(a.k_target, a['mean'], color=colr, marker=mk, ms=4, lw=1.4, ls=ls, label=lab)
        ax.axhline(ref, color=S.INK_MUTED, ls='--' if r == 0 else ':', lw=1.0, label=ref_lab)
        ax.set_title(f'{next(letters)}. {title}', fontsize=8.5, loc='left', color=S.REGION_COLOR[reg])
        ax.set_ylim(*ylim)
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.tick_params(labelsize=7.5)
        if c == 0:
            ax.set_ylabel(ylab + ' (95 % nominal)' if r == 0 else ylab, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        if r == 1:
            ax.set_xlabel('Target low-slope points used', fontsize=8)
h0, l0 = axes[0, 0].get_legend_handles_labels()
h1, l1 = axes[1, 0].get_legend_handles_labels()
fig.legend(h0 + h1[-1:], l0 + l1[-1:], loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, -0.01))
fig.subplots_adjust(left=0.11, right=0.98, top=0.94, bottom=0.2, wspace=0.08, hspace=0.3)
S.finalize(fig, 'figures/fig_rev1_recalibration_3arm.png', extra_paths=('figures/fig_rev1_recalibration_3arm.pdf',))
