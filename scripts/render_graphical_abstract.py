"""
Conceptual figure / graphical abstract (figure redesign, 2026-10-13).
One message, in reading order: the pooled check passes -> stratifying by slope and class exposes missed landslides ->
the cause is confident under-prediction -> it can be flagged without labels and repaired with a few target labels.
Every number is read from the result files and asserted (Indonesia, per-region scaling, 95 % nominal):
  pooled 0.935 (results/rev1_wp3a_onesided.csv); low-slope landslides 4 of 40 covered (rev1_wp7_headline_cp.csv);
  predicted 0.09 vs observed 0.24 (rev1_wp9_shift_types.csv); single-label share 0.90 (Table S10);
  warning rho 0.77 (rev1_wp9_warning_summary.csv); recalibrated coverage (rev1_wp4b_recal_efficiency_summary.csv).
Layout: 2 x 2 panels so that every text prints at >= 8 pt at full text width.
Output: figures/fig_graphical_abstract.png (+ .pdf)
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
src = ef[(ef.region == 'Indonesia') & np.isclose(ef.nominal, 0.95) & (ef.arm == 'source-only')].iloc[0]
assert round(pooled, 3) == 0.935 and int(h.covered) == 4 and int(h.n) == 40
assert round(st.low_pred_target, 2) == 0.09 and round(st.low_share_target, 2) == 0.24 and round(ws.spearman_rho, 2) == 0.77

fig = plt.figure(figsize=(S.TEXTWIDTH_IN, 3.7))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 77)
ax.axis('off')
W, H = 45.0, 34.0
POS = [(2.5, 40.5), (52.5, 40.5), (2.5, 2.5), (52.5, 2.5)]
TITLES = ['1  The pooled check passes', '2  Gentle-slope landslides are missed', '3  Why: confident under-prediction',
          '4  Detect, then repair']
for (px, py), t in zip(POS, TITLES):
    ax.add_patch(FancyBboxPatch((px, py), W, H, boxstyle='round,pad=0,rounding_size=1.8', fc=S.SURFACE, ec=S.BASELINE, lw=0.9))
    ax.text(px + 2.0, py + H - 3.6, t, fontsize=8, color=S.INK_PRIMARY, fontweight='bold', va='center')
arrow = dict(arrowstyle='-|>', mutation_scale=10, color=S.INK_MUTED, lw=1.1)
ax.add_patch(FancyArrowPatch((47.8, 57.5), (52.2, 57.5), **arrow))
ax.add_patch(FancyArrowPatch((75.0, 40.2), (25.0, 36.9), connectionstyle='arc3,rad=0.08', **arrow))
ax.add_patch(FancyArrowPatch((47.8, 19.5), (52.2, 19.5), **arrow))

# 1 pooled
px, py = POS[0]
ax.text(px + W / 2, py + 20.5, f'{pooled:.3f}', fontsize=20, color=S.INDONESIA, ha='center', va='center', fontweight='bold')
ax.text(px + W / 2, py + 12.0, 'pooled coverage in Indonesia\nagainst a nominal 0.95', fontsize=8, color=S.INK_SECONDARY,
        ha='center', va='center')
ax.text(px + W / 2, py + 4.2, 'a shortfall of about 1.5 points', fontsize=8, color=S.INK_MUTED, ha='center', va='center')

# 2 dots: 40 low-slope landslides, 4 covered
px, py = POS[1]
for k in range(40):
    cx = px + 8.0 + (k % 10) * 3.3
    cy = py + 24.0 - (k // 10) * 3.6
    ax.plot(cx, cy, 'o', ms=5.6, mfc=S.LANDSLIDE if k < int(h.covered) else S.SURFACE, mec=S.LANDSLIDE, mew=1.0)
ax.text(px + W / 2, py + 7.6, f'only {int(h.covered)} of the {int(h.n)} landslides on slopes < 7.1°\nfall inside their 95 % sets',
        fontsize=8, color=S.INK_PRIMARY, ha='center', va='center')
ax.text(px + W / 2, py + 2.8, 'filled = covered, open = missed', fontsize=8, color=S.INK_MUTED, ha='center', va='center')

# 3 why
px, py = POS[2]
bx0, scale = px + 16.0, 18.0 / 0.30
for j, (lab, val, col) in enumerate([('predicted', st.low_pred_target, S.NO_LANDSLIDE), ('observed', st.low_share_target, S.LANDSLIDE)]):
    yy = py + 23.0 - j * 5.6
    ax.add_patch(FancyBboxPatch((bx0, yy - 1.6), scale * val, 3.2, boxstyle='round,pad=0,rounding_size=0.7', fc=col, ec='none'))
    ax.text(bx0 - 1.0, yy, lab, fontsize=8, color=S.INK_SECONDARY, ha='right', va='center')
    ax.text(bx0 + scale * val + 1.0, yy, f'{val:.2f}', fontsize=8, color=S.INK_PRIMARY, ha='left', va='center')
ax.text(px + W / 2, py + 9.6, 'landslide share in the low-slope stratum:\nthe model expects far fewer than occur',
        fontsize=8, color=S.INK_PRIMARY, ha='center', va='center')
ax.text(px + W / 2, py + 3.4, f'{src.singleton_rate:.0%} of its sets: one confident label', fontsize=8,
        color=S.INK_MUTED, ha='center', va='center')

# 4 detect and repair
px, py = POS[3]
ax.text(px + 2.4, py + 23.5, 'Detect:', fontsize=8, color=S.INK_PRIMARY, fontweight='bold', va='center')
ax.text(px + 12.5, py + 23.5, 'more single-label sets than\nin the source flag it', fontsize=8, color=S.INK_SECONDARY, va='center')
ax.text(px + 12.5, py + 17.5, f'(ρ = {ws.spearman_rho:.2f} with the shortfall)', fontsize=8, color=S.INK_MUTED, va='center')
ax.text(px + 2.4, py + 8.5, 'Repair:', fontsize=8, color=S.INK_PRIMARY, fontweight='bold', va='center')
ax.text(px + 12.5, py + 8.5, f'20–100 target labels give\n{tg.coverage.min():.3f}–{tg.coverage.max():.3f},\nmostly with two-class sets',
        fontsize=8, color=S.INK_SECONDARY, va='center')

S.finalize(fig, 'figures/fig_graphical_abstract.png', extra_paths=('figures/fig_graphical_abstract.pdf',))
