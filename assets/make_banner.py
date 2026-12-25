"""README banner: title over a synthetic topographic contour map.

Run from the repository root:  python assets/make_banner.py  ->  assets/banner.png
Region colours are the paper's palette (scripts/fig_style.py): Italy blue, Indonesia orange, Washington green.
The contours are decorative (a random smooth surface), not data.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ITALY, INDONESIA, WASHINGTON = '#2a78d6', '#eb6834', '#1a9e72'
BG, INK, SUB = '#0e1a2b', '#ffffff', '#b9c4d3'

W, H, DPI = 1600, 400, 200
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
fig.patch.set_facecolor(BG)

# decorative terrain: a sum of smooth bumps, strongest on the right so the title stays readable
rng = np.random.default_rng(42)
x, y = np.meshgrid(np.linspace(0, W, 400), np.linspace(0, H, 100))
z = np.zeros_like(x)
for _ in range(14):
    cx, cy = rng.uniform(W * 0.45, W * 1.05), rng.uniform(-60, H + 60)
    s = rng.uniform(70, 220)
    z += rng.uniform(0.6, 1.4) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))
z += 0.15 * np.sin(x / 90) * np.cos(y / 70)
fade = np.clip((x - W * 0.25) / (W * 0.5), 0, 1)  # contours fade out towards the title
zz = z * fade
ax.contour(x, y, zz, levels=np.linspace(zz.max() * 0.12, zz.max() * 0.97, 18),
           colors='#5d7fa6', linewidths=0.7, alpha=0.45)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
renderer = fig.canvas.get_renderer()


def width(t):
    """Width of a text artist in data units (axes span the whole figure, so 1 px = 1 unit)."""
    return t.get_window_extent(renderer=renderer).width


X0, XMAX = 80, W - 80
ax.text(X0, 335, 'GEODATA AND AI  ·  ELSEVIER  ·  PUBLISHED 2026  ·  OPEN ACCESS', color=SUB,
        fontsize=7.5, fontweight='bold', va='center')
size = 19
while True:  # largest title size whose longest line fits the banner
    t1 = ax.text(X0, 272, 'Cross-Regional Coverage Behavior in Conformal Prediction', color=INK,
                 fontsize=size, fontweight='bold', va='center')
    if X0 + width(t1) <= XMAX or size <= 10:
        break
    t1.remove()
    size -= 0.5
ax.text(X0, 272 - 2.9 * size, 'for Landslide Susceptibility', color=INK, fontsize=size, fontweight='bold', va='center')
ax.text(X0, 272 - 5.4 * size, 'Evidence from Two Domain Shifts', color=SUB, fontsize=size * 0.62,
        style='italic', va='center')

# region chips sized to their labels: source -> two targets
chips = [('Italy · source', ITALY), ('Indonesia · target', INDONESIA), ('Washington · target', WASHINGTON)]
cx, cy, ch = X0, 70, 44
for i, (label, col) in enumerate(chips):
    t = ax.text(cx + 40, cy, label, color=INK, fontsize=8.5, va='center')
    w = 40 + width(t) + 20
    ax.add_patch(FancyBboxPatch((cx, cy - ch / 2), w, ch, boxstyle='round,pad=0,rounding_size=22',
                                facecolor=col + '33', edgecolor=col, linewidth=1.4, zorder=1))
    ax.add_patch(plt.Circle((cx + 22, cy), 7, color=col, zorder=2))
    cx += w + 14
    if i == 0:
        ax.annotate('', xy=(cx + 26, cy), xytext=(cx, cy), arrowprops=dict(arrowstyle='->', color=SUB, lw=1.4))
        cx += 40

fig.savefig('assets/banner.png', dpi=DPI, facecolor=BG)
print('assets/banner.png written')
