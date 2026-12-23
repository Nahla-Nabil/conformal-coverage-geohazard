"""
Renders figures/fig0_workflow.png, the study-workflow figure (Figure~\\ref{fig:workflow}).

Revision 1, self-review round 4 (17 Oct 2026): redrawn so that the figure follows the actual pipeline.
  - Every analysis branch starts from the prediction sets (the earlier version drew the pooled and stratified
    branches from the classifier box).
  - The Italian split is shown with its roles: training (classifier) and calibration (pooled and per-slope-tercile
    LAC thresholds); the Italian test split and the two target regions are the evaluated sets.
  - The harmonization schemes carry the marker shapes used in every results figure (fig_style.SCHEME_MARKER):
    circle per-region, square source-unit, diamond Italian scaler (pre-registered).
  - Each branch names the research question it answers (Introduction, Q1-Q4) and the Results section.
  - All text is at least 8 pt at print width (the response to R1 minor 3 states 8 pt as the smallest size).
Colours follow the semantic roles in scripts/fig_style.py: region colours only on the three data boxes; neutrals for
process boxes.
"""
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, 'scripts')
from fig_style import ITALY, INDONESIA, WASHINGTON, SCHEME_MARKER, TEXTWIDTH_IN, MIN_PRINT_PT

DATA = '#6b6963'        # data processing (neutral)
MODEL = '#45433f'       # model and calibration (dark neutral)
SETS = '#5f5d57'        # prediction sets (neutral)
BRANCH = '#e4e1d8'      # analysis branches (light neutral, dark text)
SUMMARY = '#3e3e3e'
ARROW = '#404040'
WHITE, DARK, MUTED = 'white', '#1a1a1a', '#55534d'
FS = max(8.0, MIN_PRINT_PT)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']

fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 5.75), dpi=300, facecolor='white')
ax.set_xlim(0, 20)
ax.set_ylim(0, 23.6)
ax.axis('off')


def box(x0, y0, x1, y1, color, text='', fc_text=WHITE, fs=FS, bold=True, ty=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.3',
                                linewidth=0, facecolor=color, zorder=2))
    if text:
        ax.text((x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2, text, ha='center', va='center', fontsize=fs,
                fontweight='bold' if bold else 'normal', color=fc_text, zorder=3, linespacing=1.2)
    return x0, y0, x1, y1


def arrow(p, q, lw=0.7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=ARROW, linewidth=lw, zorder=1,
                                 shrinkA=0, shrinkB=0))


cx = lambda b: (b[0] + b[2]) / 2

# 1. Data
it = box(0.2, 21.0, 6.4, 23.4, ITALY, 'Italy (source)\n7,360 slope units')
idn = box(6.9, 21.0, 13.1, 23.4, INDONESIA, 'Indonesia\n1,486 points')
wa = box(13.6, 21.0, 19.8, 23.4, WASHINGTON, 'Washington\n24,380 points')

# 2. Harmonization: four shared features, three ways of putting target features on the source scale
hb = box(0.2, 16.2, 19.8, 20.1, DATA, 'Four shared features (slope, curvature, northness, eastness)', ty=19.35)
ax.text(10, 18.35, 'target features placed on the source scale in three ways', ha='center', va='center',
        fontsize=FS, color=WHITE, zorder=3)
for b in (it, idn, wa):
    arrow((cx(b), b[1]), (cx(b), hb[3]))
for key, label, x in [('per_region', 'Per-region scaling', 1.4), ('hybrid', 'Source-unit scaling', 7.6),
                      ('italy', 'Italian scaler\n(pre-registered)', 13.8)]:
    ax.plot([x], [17.2], marker=SCHEME_MARKER[key], markersize=7, markerfacecolor='white', markeredgecolor='white',
            markeredgewidth=1.4, zorder=4, linestyle='none')
    ax.text(x + 0.55, 17.2, label, ha='left', va='center', fontsize=FS, color=WHITE, zorder=4, linespacing=1.1)

# 3. Italian training and calibration splits; evaluated sets
tr = box(0.2, 11.2, 6.4, 15.0, MODEL, 'Train (Italy 70%)\nrandom forest\n(+ logistic regression,\ntuned boosting)',
         bold=False)
ca = box(6.9, 11.2, 13.1, 15.0, MODEL, 'Calibrate (Italy 15%)\nLAC thresholds:\npooled and per slope\ntercile (Mondrian)',
         bold=False)
ev = box(13.6, 11.2, 19.8, 15.0, MODEL, 'Evaluate\nItaly test (15%),\nIndonesia,\nWashington', bold=False)
for b in (tr, ca, ev):
    arrow((cx(b), hb[1]), (cx(b), b[3]))
arrow((tr[2], 13.1), (ca[0], 13.1))

# 4. Prediction sets
ps = box(0.2, 8.1, 19.8, 10.1, SETS, 'Prediction sets at 90% and 95% nominal: Italy test, Indonesia, Washington')
arrow((cx(ca), ca[1]), (cx(ca), ps[3]))
arrow((cx(ev), ev[1]), (cx(ev), ps[3]))

# 5. Branches: research question, analysis, section
xs = [(0.2, 3.9), (4.15, 7.85), (8.1, 11.8), (12.05, 15.75), (16.0, 19.8)]
qs = ['Q1 Does the\nguarantee\nhold?', 'Q2 Where, and\nfor which\nclass?', 'Q3 Geology or\ndata pipeline?',
      'Q4 Can it be\nrepaired?', 'Why, and can\nit be seen\nwithout labels?']
an = ['Pooled\ncoverage\n§4.1', 'Strata and\nclasses\n§4.2–4.5', 'Factor\ndecomposition\n§4.6',
      'Recalibration,\n3 arms\n§4.8', 'Shift type,\nwarning\n§4.9']
for (x0, x1), q, a in zip(xs, qs, an):
    b = box(x0, 3.1, x1, 7.3, BRANCH)
    ax.text((x0 + x1) / 2, 6.95, q, ha='center', va='top', fontsize=FS, fontweight='bold', color=DARK,
            linespacing=1.1, zorder=3)
    ax.text((x0 + x1) / 2, 3.4, a, ha='center', va='bottom', fontsize=FS, color=MUTED, linespacing=1.1, zorder=3)
    arrow(((x0 + x1) / 2, ps[1]), ((x0 + x1) / 2, b[3]), lw=0.6)

# 6. What the branches show
box(0.2, 0.0, 19.8, 2.7, SUMMARY,
    'Pooled coverage falls a few points short; landslides on gentle slopes\n'
    'are mostly missed, in confident single-label sets. Harmonization decides\n'
    "which region fails; 20–100 target labels restore the stratum's coverage.", bold=False)

plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
plt.savefig('figures/fig0_workflow.png', dpi=300, facecolor='white')
plt.savefig('figures/fig0_workflow.pdf', facecolor='white')  # vector copy for submission (Guide for Authors)
print('Saved -> figures/fig0_workflow.png')
