"""Supplementary Table S17 (pre-registration deviation 11) from results/rev1_wp11_fans_footprint.csv.
Writes revision/drafts/08_tableS17.tex; the block is pasted before \\end{document} in supplementary.tex."""
import numpy as np
import pandas as pd

R = pd.read_csv('results/rev1_wp11_fans_footprint.csv')
NAMES = {'full': 'All points (main analysis)', 'a1_no_fans': 'Without fans',
         'a2_no_fans_balanced': 'Without fans, 1:1 kept', 'b1_absences_within_1km': 'Pseudo-absences within 1 km',
         'b2_absences_within_2km': 'Pseudo-absences within 2 km'}
th = lambda n: f'{int(n):,}'.replace(',', '{,}')
SCH = {'per_region': 'Per-region', 'hybrid': 'Source-unit'}
out = [r"""\begin{table}[htbp]\centering
\caption{Washington low-slope stratum without depositional fans, and with pseudo-absences restricted to the neighbourhood of the mapped inventory (pre-registration deviation 11; evaluation only: model, Italian calibration set, cutpoints and scalers of the main analysis). Without fans: landslide points with USGS \texttt{LS\_Type} `fan' removed; 1:1 kept: as many pseudo-absences also removed at random. Within 1 or 2~km: only pseudo-absences whose nearest mapped landslide point is that close. $n$: points in the low-slope stratum ($n_{\mathrm{L}}$ landslides). Cov.: stratum coverage with 95\% spatial block-bootstrap interval (12~km, 31 blocks); L / NL: landslide- and non-landslide-class coverage. 95\% nominal (90\% in parentheses).}
\label{tab:S17}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrccc}\toprule
Scheme & Points & $n$ & $n_{\mathrm{L}}$ & Cov. & L & NL \\ \midrule"""]
for sch in ('per_region', 'hybrid'):
    for v in NAMES:
        a = R[(R.scheme == sch) & (R.variant == v) & np.isclose(R.nominal, 0.95)].iloc[0]
        b = R[(R.scheme == sch) & (R.variant == v) & np.isclose(R.nominal, 0.90)].iloc[0]
        out.append(f"{SCH[sch]} & {NAMES[v]} & {th(a.n_low)} & {th(a.n_low_landslides)} & "
                   f"{a.low_coverage:.3f} $[{a.low_block_lo:.3f}, {a.low_block_hi:.3f}]$ ({b.low_coverage:.3f}) & "
                   f"{a.low_landslide_cov:.3f} ({b.low_landslide_cov:.3f}) & {a.low_nonlandslide_cov:.3f} ({b.low_nonlandslide_cov:.3f}) \\\\"
                   )
    if sch == 'per_region':
        out.append(r'\midrule')
out.append(r'\bottomrule\end{tabular}}\end{table}')
open('revision/drafts/08_tableS17.tex', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out))
