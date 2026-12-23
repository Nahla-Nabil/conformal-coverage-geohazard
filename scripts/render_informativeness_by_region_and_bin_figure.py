"""
Task 3 (round-2 verification request, 2026-08-26): supplementary figure
making the Indonesia-singleton vs. Washington-full-set contrast (flagged in
round 1, formally tested in results/singleton_rate_region_comparison.csv)
immediately visible.

One panel, 95% nominal only, six groups side by side (Indonesia low/mid/high,
Washington low/mid/high). Each bar is stacked: singleton fraction (bottom)
+ full two-class-set fraction (top), summing to 100% (LAC sets are never
empty in this binary setting, per this project's own established
invariant -- verified again here before plotting).

Not yet referenced anywhere in main.tex, per this session's scope (data/
figure assets only, no manuscript prose) -- built so it's ready when
integration into the Discussion/Limitations sections happens by hand.

Palette: reuses the existing COLOR_COVERED (blue) / COLOR_FAILURE (orange)
tokens already defined in scripts/render_shap_figure.py, per CLAUDE.md's
"reuse the existing hex tokens, don't invent a new palette per figure"
rule -- mapped here to the analogous "desirable outcome" (singleton,
confident/informative) vs. "less desirable outcome" (full two-class set,
uninformative hedge) semantic, matching how those same two tokens are
already used for "covered" vs "coverage failure" elsewhere. Washington's
region identity is cued via the established aqua tick-label accent
(COLOR_WASHINGTON_ACCENT, from scripts/render_feature_distribution_figure.py),
not a new fill color -- same convention as that figure, for the same reason
(the fill color's meaning here is informativeness, not region; a region
accent belongs on the tick labels, not the bars). Explicit legend included
per CLAUDE.md (never color-only).
"""

import pandas as pd
import matplotlib.pyplot as plt

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'

COLOR_SINGLETON = '#2a78d6'         # COLOR_COVERED token (blue) -- confident, informative
COLOR_FULL = '#eb6834'              # COLOR_FAILURE token (orange) -- uninformative hedge
COLOR_WASHINGTON_ACCENT = '#199e70'  # established region-identity accent (tick labels only)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
plt.rcParams['text.color'] = INK_PRIMARY
plt.rcParams['axes.edgecolor'] = BASELINE
plt.rcParams['axes.labelcolor'] = INK_SECONDARY
plt.rcParams['xtick.color'] = INK_MUTED
plt.rcParams['ytick.color'] = INK_MUTED

# ---------------------------------------------------------------------------
# Pull the six (region, bin) rows at 95% nominal from the already-committed
# efficiency CSVs -- does not recompute anything.
# ---------------------------------------------------------------------------
indo = pd.read_csv('results/prediction_set_efficiency.csv')
wa = pd.read_csv('results/washington_mondrian_efficiency.csv')

groups = [
    ('Indonesia\nlow-slope', indo, 'Indonesia low-slope bin (Mondrian)'),
    ('Indonesia\nmid-slope', indo, 'Indonesia mid-slope bin (Mondrian)'),
    ('Indonesia\nhigh-slope', indo, 'Indonesia high-slope bin (Mondrian)'),
    ('Washington\nlow-slope', wa, 'Washington low-slope bin (Mondrian)'),
    ('Washington\nmid-slope', wa, 'Washington mid-slope bin (Mondrian)'),
    ('Washington\nhigh-slope', wa, 'Washington high-slope bin (Mondrian)'),
]

labels, singleton_pct, full_pct, ns = [], [], [], []
for label, df, group_name in groups:
    row = df[(df['group'] == group_name) & (df['nominal_coverage'] == 0.95)].iloc[0]
    assert abs(row['prop_singleton'] + row['prop_full_two_class'] - 1.0) < 1e-9, (
        f'singleton + full-set fractions do not sum to 1.0 for {group_name} -- '
        f'unexpected empty LAC set(s)?'
    )
    labels.append(label)
    singleton_pct.append(row['prop_singleton'] * 100)
    full_pct.append(row['prop_full_two_class'] * 100)
    ns.append(int(row['n']))

print('=== Data plotted (95% nominal) ===')
for lab, s, f, n in zip(labels, singleton_pct, full_pct, ns):
    print(f'{lab.replace(chr(10), " "):22s} n={n:6d}  singleton={s:5.1f}%  full-set={f:5.1f}%')
print()

# ---------------------------------------------------------------------------
# Figure: single panel, 6 grouped stacked bars, small gap within region,
# bigger gap between regions (same x-spacing pattern as
# render_feature_distribution_figure.py's region pairs).
# ---------------------------------------------------------------------------
x_positions = [1, 2, 3, 4.3, 5.3, 6.3]
WA_IDXS = [3, 4, 5]

fig, ax = plt.subplots(figsize=(9.5, 6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

bars_singleton = ax.bar(x_positions, singleton_pct, width=0.75, color=COLOR_SINGLETON,
                         zorder=3, label='Singleton sets (|C(x)|=1) — confident, informative')
bars_full = ax.bar(x_positions, full_pct, width=0.75, bottom=singleton_pct, color=COLOR_FULL,
                    zorder=3, label='Full two-class sets (|C(x)|=2) — uninformative hedge')

for xpos, s, f, n in zip(x_positions, singleton_pct, full_pct, ns):
    if s >= 6:
        ax.text(xpos, s / 2, f'{s:.1f}%', ha='center', va='center', fontsize=9,
                 color='white', fontweight='bold')
    if f >= 6:
        ax.text(xpos, s + f / 2, f'{f:.1f}%', ha='center', va='center', fontsize=9,
                 color='white', fontweight='bold')
    ax.text(xpos, 102.5, f'n={n:,}', ha='center', va='bottom', fontsize=8, color=INK_MUTED)

ax.set_xticks(x_positions)
ax.set_xticklabels(labels, fontsize=10)
for idx in WA_IDXS:
    ax.get_xticklabels()[idx].set_color(COLOR_WASHINGTON_ACCENT)
    ax.get_xticklabels()[idx].set_fontweight('bold')

ax.set_ylabel('% of prediction sets, 95% nominal level', fontsize=10.5)
ax.set_ylim(0, 112)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
ax.set_axisbelow(True)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color(BASELINE)
ax.spines['left'].set_color(BASELINE)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
          fontsize=9.5, labelcolor=INK_SECONDARY)

fig.tight_layout()
fig.savefig('results/figures/informativeness_by_region_and_bin_95pct.png', dpi=200,
            facecolor=SURFACE, bbox_inches='tight')
fig.savefig('results/figures/informativeness_by_region_and_bin_95pct.pdf',
            facecolor=SURFACE, bbox_inches='tight')
print('Saved -> results/figures/informativeness_by_region_and_bin_95pct.png, '
      'results/figures/informativeness_by_region_and_bin_95pct.pdf')
print('(Supplementary figure, not yet referenced in main.tex.)')
