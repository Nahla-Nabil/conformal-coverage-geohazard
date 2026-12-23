"""README section numbers: small navy rectangles (01, 02, ...) placed before each section heading.

Run from the repository root:  python assets/make_section_numbers.py  ->  assets/sections/NN.svg
Navy is the banner's background; the thin border keeps the rectangles visible on GitHub's dark theme.
Region colours are left to the regions, so every number uses the same neutral navy.
"""
from pathlib import Path

N_SECTIONS = 12
NAVY, BORDER, INK = '#0e1a2b', '#5d7fa6', '#ffffff'
SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="24" viewBox="0 0 40 24">'
    '<rect x="0.5" y="0.5" width="39" height="23" rx="3" fill="{navy}" stroke="{border}" stroke-width="1"/>'
    '<text x="20" y="16.5" text-anchor="middle" fill="{ink}" '
    'font-family="Segoe UI, -apple-system, Helvetica, Arial, sans-serif" font-size="13" font-weight="700" '
    'letter-spacing="0.5">{num}</text></svg>\n'
)

out = Path('assets/sections')
out.mkdir(parents=True, exist_ok=True)
for i in range(1, N_SECTIONS + 1):
    (out / f'{i:02d}.svg').write_text(SVG.format(navy=NAVY, border=BORDER, ink=INK, num=f'{i:02d}'), encoding='utf-8')
print(f'{N_SECTIONS} section numbers written to {out}/')
