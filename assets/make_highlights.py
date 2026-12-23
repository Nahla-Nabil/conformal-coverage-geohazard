"""README highlights panel: the five findings as numbered cards.

Run from the repository root:  python assets/make_highlights.py  ->  assets/highlights.png
Numbers are taken from the paper's abstract and results (see the README's Key results table for their sources).
The coloured edge of each card names the region(s) the finding is about, in the paper's palette
(scripts/fig_style.py): Italy blue, Indonesia orange, Washington green.
"""
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ITALY, INDONESIA, WASHINGTON = '#2a78d6', '#eb6834', '#1a9e72'
BG, CARD, EDGE, INK, SUB = '#0e1a2b', '#15243a', '#26394f', '#ffffff', '#b9c4d3'

CARDS = [
    ([ITALY, INDONESIA, WASHINGTON], INK, 'The standard check looks fine',
     'Pooled coverage on the target regions, mean over 21 training splits, every region and harmonization scheme.',
     '0.6–3.3', 'points below nominal'),
    ([INDONESIA], INDONESIA, 'A hidden stratum fails',
     'Slope-stratified (Mondrian) evaluation: low-slope landslides covered in Indonesia at 95% nominal, '
     'against 0.92 in distribution.',
     '4 of 40', 'landslides covered'),
    ([WASHINGTON], WASHINGTON, 'Harmonization decides which region fails',
     'Under source-unit scaling Indonesia passes and Washington’s low-slope stratum fails instead, '
     'a failure carried by depositional fans.',
     '0.909', 'Washington low-slope stratum'),
    ([INDONESIA, WASHINGTON], INK, 'The failure is visible without labels',
     'An excess of single-label sets over the source flags the failing strata; covariate- and label-shift '
     'weighting do not repair them.',
     'ρ = 0.77', 'Spearman, 504 conditions'),
    ([INDONESIA, WASHINGTON], INK, 'A few local labels repair the stratum',
     'Calibration on labelled low-slope target points restores stratum coverage to 0.953–0.977, mainly through '
     'two-class sets; landslide coverage stays below nominal (0.81–0.91).',
     '20–100', 'target labels'),
]

W, DPI = 1600, 200
MX, TOP, CH, GAP, BOTTOM = 40, 78, 112, 16, 28
H = TOP + len(CARDS) * CH + (len(CARDS) - 1) * GAP + BOTTOM

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)  # y grows downwards, like the page
ax.axis('off')
fig.patch.set_facecolor(BG)
renderer = fig.canvas.get_renderer()


def width(t):
    """Width of a text artist in pixels (1 data unit = 1 pixel)."""
    return t.get_window_extent(renderer=renderer).width


def wrapped(x, y, text, max_w, **kw):
    """Place text at (x, y), wrapped to the fewest lines that fit max_w pixels."""
    for chars in range(len(text), 10, -2):
        t = ax.text(x, y, '\n'.join(textwrap.wrap(text, chars)), **kw)
        if width(t) <= max_w:
            return t
        t.remove()
    raise ValueError(text)


head = ax.text(MX, 42, 'HIGHLIGHTS', color=SUB, fontsize=8, fontweight='bold', va='center')
ax.plot([MX + width(head) + 18, W - MX], [42, 42], color=EDGE, lw=1)

TEXT_X, NUM_RIGHT = MX + 150, W - MX - 34
for i, (stripe, num_col, title, caption, number, unit) in enumerate(CARDS):
    y = TOP + i * (CH + GAP)
    ax.add_patch(Rectangle((MX, y), W - 2 * MX, CH, facecolor=CARD, edgecolor=EDGE, linewidth=1, zorder=1))
    seg = CH / len(stripe)  # region edge: one segment per region the finding concerns
    for k, col in enumerate(stripe):
        ax.add_patch(Rectangle((MX, y + k * seg), 9, seg, facecolor=col, edgecolor='none', zorder=2))
    ax.text(MX + 44, y + CH / 2, f'{i + 1:02d}', color=SUB, fontsize=17, va='center', zorder=3)
    ax.text(TEXT_X, y + 30, title, color=INK, fontsize=9.5, fontweight='bold', va='center', zorder=3)
    n = ax.text(NUM_RIGHT, y + 46, number, color=num_col, fontsize=17, fontweight='bold',
                ha='right', va='center', zorder=3)
    u = ax.text(NUM_RIGHT, y + 86, unit, color=SUB, fontsize=7, ha='right', va='center', zorder=3)
    left_of_number = NUM_RIGHT - max(width(n), width(u)) - 40
    wrapped(TEXT_X, y + 52, caption, left_of_number - TEXT_X, color=SUB, fontsize=7.2, va='top',
            linespacing=1.35, zorder=3)

fig.savefig('assets/highlights.png', dpi=DPI, facecolor=BG)
print(f'assets/highlights.png written ({W}x{H})')
