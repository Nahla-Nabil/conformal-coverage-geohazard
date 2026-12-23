"""
Shared figure style for revision-1 (R1 minor comment 3: figure fonts too small).

The manuscript text width (elsarticle, review option) is 345 pt = 4.79 in. A figure drawn W inches wide and
included at fraction f of \\textwidth is printed at scale s = 4.79 f / W, so a font of size p prints at p * s.
finalize() rescales every text artist so that the smallest printed font is at least MIN_PRINT_PT, then saves.

Palette tokens are the existing ones from scripts/render_shap_figure.py (do not invent new ones).
"""
import matplotlib.pyplot as plt
from matplotlib.text import Text

TEXTWIDTH_IN = 345.0 / 72.27
MIN_PRINT_PT = 8.0

INK_PRIMARY = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRIDLINE = '#e1e0d9'
BASELINE = '#c3c2b7'
SURFACE = '#fcfcfb'
BLUE = '#2a78d6'     # categorical slot 1
ORANGE = '#eb6834'   # categorical slot 2
AQUA = '#1a9e72'     # Washington accent used in render_region_comparison_figure.py

# ---- Semantic colour roles (figure redesign, 2026-10-13): one meaning per colour across the whole paper.
# Validated with the dataviz validator (light surface #fcfcfb): regions pass all-pairs (CVD dE >= 8.6, normal >= 21.4);
# regions + LANDSLIDE pass all-pairs (normal >= 21.1); LANDSLIDE vs NO_LANDSLIDE pass separation and contrast
# (NO_LANDSLIDE is a deliberate neutral, so only the chroma floor flags it).
ITALY = BLUE             # region: source
INDONESIA = ORANGE       # region: target 1
WASHINGTON = AQUA        # region: target 2
REGION_COLOR = {'Italy': ITALY, 'Italy test': ITALY, 'Indonesia': INDONESIA, 'Washington': WASHINGTON}
LANDSLIDE = '#8b4513'    # class: landslide (earth brown); never a region colour
NO_LANDSLIDE = '#898781' # class: no landslide / pseudo-absence (neutral)
# Harmonization schemes are encoded by marker shape, never by colour.
SCHEME_MARKER = {'per_region': 'o', 'hybrid': 's', 'italy': 'D'}
SCHEME_LABEL = {'per_region': 'Per-region scaling', 'hybrid': 'Source-unit scaling', 'italy': 'Italian scaler (pre-registered)'}
# Ordered slope strata: one hue, light to dark (low, mid, high).
STRATUM_RAMP = {'low': '#9fb8d6', 'mid': '#5b84b8', 'high': '#2a4f80'}
NOMINAL_BAND = '#ecebe6' # light band marking the nominal level


def apply_style():
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
    plt.rcParams['axes.edgecolor'] = BASELINE
    plt.rcParams['axes.labelcolor'] = INK_SECONDARY
    plt.rcParams['xtick.color'] = INK_MUTED
    plt.rcParams['ytick.color'] = INK_MUTED
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.color'] = GRIDLINE
    plt.rcParams['figure.facecolor'] = SURFACE
    plt.rcParams['axes.facecolor'] = SURFACE


def print_scale(fig, width_frac=1.0):
    return TEXTWIDTH_IN * width_frac / fig.get_figwidth()


def finalize(fig, path, width_frac=1.0, dpi=300, min_print_pt=MIN_PRINT_PT, extra_paths=()):
    """Scale all text so the smallest printed size >= min_print_pt; save; return the factor used."""
    texts = [t for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()]
    s = print_scale(fig, width_frac)
    smallest = min(t.get_fontsize() for t in texts) * s
    factor = max(1.0, min_print_pt / smallest)
    if factor > 1.0:
        for t in texts:
            t.set_fontsize(t.get_fontsize() * factor)
    for p in (path, *extra_paths):
        fig.savefig(p, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
    printed = [t.get_fontsize() * s for t in texts]
    print(f'[fig_style] {path}: text scaled x{factor:.2f}; printed font range '
          f'{min(printed):.1f}-{max(printed):.1f} pt at {width_frac:.2f} textwidth')
    return factor


def finalize_resize(fig, path, width_frac=1.0, height_scale=1.0, tight_rect=None, dpi=300,
                    min_print_pt=MIN_PRINT_PT, max_print_pt=10.0, extra_paths=()):
    """For existing figures drawn wider than the page: set the canvas to its printed width (fonts keep
    their absolute size), clamp every font to [min_print_pt, max_print_pt], re-run tight_layout, save."""
    w0, h0 = fig.get_size_inches()
    w1 = TEXTWIDTH_IN * width_frac
    fig.set_size_inches(w1, h0 * (w1 / w0) * height_scale)
    texts = [t for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()]
    for t in texts:
        t.set_fontsize(min(max(t.get_fontsize(), min_print_pt), max_print_pt))
    if tight_rect is not None:
        fig.tight_layout(rect=tight_rect)
    for p in (path, *extra_paths):
        fig.savefig(p, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
    sizes = [t.get_fontsize() for t in texts]
    print(f'[fig_style] {path}: canvas {w0:.1f}x{h0:.1f} -> {w1:.2f}x{h0 * (w1 / w0) * height_scale:.2f} in; '
          f'printed fonts {min(sizes):.1f}-{max(sizes):.1f} pt at {width_frac:.2f} textwidth')
