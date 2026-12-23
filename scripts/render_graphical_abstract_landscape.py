"""
Graphical abstract for Editorial Manager (Elsevier format: readable at 5 x 13 cm, minimum 531 x 1328 px, h x w).
Same four-step message and the same asserted numbers as scripts/render_graphical_abstract.py, laid out in one row.
Output: figures/graphical_abstract_elsevier.png (13 x 5 cm at 300 dpi = 1535 x 591 px) (+ .pdf)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, 'scripts')
import fig_style as S

S.apply_style()
on = pd.read_csv('results/rev1_wp3a_onesided.csv')
pooled = on[(on.scheme == 'per_region') & np.isclose(on.nominal, 0.95) & (on.dataset == 'Indonesia') & (on.group == 'pooled')].coverage.iloc[0]
hc = pd.read_csv('results/rev1_wp7_headline_cp.csv')
h = hc[(hc.scheme == 'per_region') & (hc.region == 'Indonesia') & np.isclose(hc.nominal, 0.95)].iloc[0]
sh = pd.read_csv('results/rev1_wp9_shift_types.csv')
st = sh[(sh.scheme == 'per_region') & (sh.region == 'Indonesia')].iloc[0]
ws = pd.read_csv('results/rev1_wp9_warning_summary.csv').set_index('subset').loc['all']
ef = pd.read_csv('results/rev1_wp4b_recal_efficiency_summary.csv')
tg = ef[(ef.region == 'Indonesia') & np.isclose(ef.nominal, 0.95) & (ef.arm == 'target-only') & ef.k_target.between(20, 100)]
assert round(pooled, 3) == 0.935 and int(h.covered) == 4 and int(h.n) == 40
assert round(st.low_pred_target, 2) == 0.09 and round(st.low_share_target, 2) == 0.24 and round(ws.spearman_rho, 2) == 0.77

W_IN, H_IN = 13 / 2.54, 5 / 2.54
fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 130)
ax.set_ylim(0, 50)
ax.axis('off')
BW, GAP, Y0, BH = 29.5, 3.0, 2.0, 46.0
xs = [1.0 + i * (BW + GAP) for i in range(4)]
TITLES = ['Pooled check passes', 'Landslides missed', 'Why: under-prediction', 'Detect, then repair']
FS, FT = 6.6, 6.8
for i, x in enumerate(xs):
    ax.add_patch(FancyBboxPatch((x, Y0), BW, BH, boxstyle='round,pad=0,rounding_size=1.5', fc=S.SURFACE, ec=S.BASELINE, lw=0.7))
    ax.text(x + 1.5, Y0 + BH - 4.0, f'{i + 1}  {TITLES[i]}', fontsize=FT, color=S.INK_PRIMARY, fontweight='bold', va='center')
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + BW + 0.3, Y0 + BH / 2), (x + BW + GAP - 0.3, Y0 + BH / 2), arrowstyle='-|>',
                                     mutation_scale=7, color=S.INK_MUTED, lw=0.8))
x = xs[0]
ax.text(x + BW / 2, 29, f'{pooled:.3f}', fontsize=15, color=S.INDONESIA, ha='center', va='center', fontweight='bold')
ax.text(x + BW / 2, 17, 'pooled coverage,\nIndonesia (nominal 0.95)', fontsize=FS, color=S.INK_SECONDARY, ha='center', va='center')
ax.text(x + BW / 2, 7, 'a shortfall of 1.5 points', fontsize=FS, color=S.INK_MUTED, ha='center', va='center')
x = xs[1]
for k in range(40):
    ax.plot(x + 3.0 + (k % 10) * 2.6, 33.5 - (k // 10) * 3.4, 'o', ms=3.3, mfc=S.LANDSLIDE if k < int(h.covered) else S.SURFACE,
            mec=S.LANDSLIDE, mew=0.7)
ax.text(x + BW / 2, 13, f'{int(h.covered)} of {int(h.n)} gentle-slope\nlandslides covered', fontsize=FS, color=S.INK_PRIMARY,
        ha='center', va='center')
ax.text(x + BW / 2, 5.5, 'filled = covered', fontsize=FS, color=S.INK_MUTED, ha='center', va='center')
x = xs[2]
bx0, sc = x + 10.5, 14.0 / 0.30
for j, (lab, val, col) in enumerate([('predicted', st.low_pred_target, S.NO_LANDSLIDE), ('observed', st.low_share_target, S.LANDSLIDE)]):
    yy = 32 - j * 6
    ax.add_patch(FancyBboxPatch((bx0, yy - 1.6), sc * val, 3.2, boxstyle='round,pad=0,rounding_size=0.6', fc=col, ec='none'))
    ax.text(bx0 - 0.8, yy, lab, fontsize=FS, color=S.INK_SECONDARY, ha='right', va='center')
    ax.text(bx0 + sc * val + 0.8, yy, f'{val:.2f}', fontsize=FS, color=S.INK_PRIMARY, ha='left', va='center')
ax.text(x + BW / 2, 13, 'landslide share on gentle\nslopes: model expects too few', fontsize=FS, color=S.INK_PRIMARY,
        ha='center', va='center')
ax.text(x + BW / 2, 5.5, 'confident, wrong sets', fontsize=FS, color=S.INK_MUTED, ha='center', va='center')
x = xs[3]
ax.text(x + 1.8, 33.5, 'Detect (no labels):', fontsize=FS, color=S.INK_PRIMARY, fontweight='bold', va='center')
ax.text(x + 1.8, 27.0, 'excess single-label sets\nvs the source (ρ = 0.77)', fontsize=FS, color=S.INK_SECONDARY, va='center')
ax.text(x + 1.8, 17.5, 'Repair (20–100 labels):', fontsize=FS, color=S.INK_PRIMARY, fontweight='bold', va='center')
ax.text(x + 1.8, 10.5, f'coverage {tg.coverage.min():.3f}–{tg.coverage.max():.3f},\nmostly two-class sets', fontsize=FS,
        color=S.INK_SECONDARY, va='center')
fig.savefig('figures/graphical_abstract_elsevier.png', dpi=300, facecolor=S.SURFACE)
fig.savefig('figures/graphical_abstract_elsevier.pdf', facecolor=S.SURFACE)
print('Saved -> figures/graphical_abstract_elsevier.png')
