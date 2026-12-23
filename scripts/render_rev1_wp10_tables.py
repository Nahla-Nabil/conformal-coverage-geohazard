"""Render the WP9 (deviation 10) supplementary tables as LaTeX from the committed result CSVs.

Inputs : results/rev1_wp10_small_cluster.csv, rev1_wp10_label_shift.csv, rev1_wp10_warning_decomposition_summary.csv
Output : revision/drafts/06_tables.tex (pasted into supplementary.tex after author approval)
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SCH = {'per_region': 'Per-region', 'hybrid': 'Source-unit'}
GRP = {'tercile low': 'Low slope', 'pooled': 'Pooled', 'band 15-20': '15--20\\textdegree'}
f3 = lambda v: f'{v:.3f}'
out = []

# ---------------------------------------------------------------- S6 (extended)
R = pd.read_csv('results/rev1_wp10_small_cluster.csv')
tq = student_t.ppf(0.975, R.n_blocks - 1)
R['cr1_lo2'] = R.coverage - tq * R.cr1_se
assert np.allclose(R.coverage + tq * R.cr1_se, R.cr1_upper2)
R['grp_order'] = R.group.map({'tercile low': 0, 'pooled': 1, 'band 15-20': 2})
R = R.sort_values(['grp_order', 'scheme', 'region', 'nominal', 'block_km'], ascending=[True, False, True, True, True])
lines = [r'\begin{table}[p]\centering\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.78}',
         r'\caption{Spatial dependence with few blocks: coverage of the failing low-slope strata, the corresponding pooled '
         r'coverage and the fixed 15--20\textdegree{} stratum at three block sizes. Percentile: spatial block bootstrap '
         r'(10{,}000 resamples), 95\% interval. CR1-$t$: ratio estimator with cluster-robust variance and Student $t$ '
         r'with $G-1$ degrees of freedom ($G$: occupied blocks), 95\% interval. WCR $p$: one-sided $p$-value of a wild '
         r'cluster restricted bootstrap test of $H_0$: coverage $\ge$ nominal (Rademacher weights; all $2^G$ sign '
         r'vectors for $G\le13$, otherwise 9{,}999 draws). Bold: all three exclude nominal at the two-sided 95\% level '
         r'(WCR $p<0.025$). Indonesia low slope and pooled under per-region scaling, Washington under source-unit scaling.}',
         r'\label{tab:S6}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{llllrrccc}\toprule',
         r'Group & Scheme & Region & Nominal & Block (km) & $G$ & Coverage & Percentile & CR1-$t$ \;/\; WCR $p$ \\ \midrule']
prev = None
for _, r in R.iterrows():
    if prev is not None and r.group != prev:
        lines.append(r'\midrule')
    prev = r.group
    cov = f3(r.coverage)
    if r.all_three_2:
        cov = r'\textbf{' + cov + '}'
    wp = '$<$0.001' if r.wcr_p < 0.001 else f3(r.wcr_p)
    lines.append(f'{GRP[r.group]} & {SCH[r.scheme]} & {r.region} & {int(round(r.nominal * 100))}\\% & {r.block_km} & '
                 f'{r.n_blocks} & {cov} & [{f3(r.pct_lower2)}, {f3(r.pct_upper2)}] & '
                 f'[{f3(r.cr1_lo2)}, {f3(r.cr1_upper2)}] \\; {wp} \\\\')
lines += [r'\bottomrule\end{tabular}}\end{table}', '']
out += lines

# ---------------------------------------------------------------- S15 label shift
L = pd.read_csv('results/rev1_wp10_label_shift.csv')
W = {'unweighted': 'None', 'oracle': 'Oracle', 'bbse': 'BBSE'}
lines = [r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}',
         r'\caption{Label-shift weighted conformal prediction in the low-slope stratum (Podkopaev and Ramdas, 2021): Italian '
         r'low-slope calibration scores weighted by the ratio of target to source class proportions, with a separate '
         r'threshold for each candidate label. Oracle: observed target landslide share (requires target labels); BBSE: '
         r'share estimated without target labels by black-box shift estimation (Lipton et al., 2018) from the Italian '
         r'calibration confusion matrix. Share: landslide share used for the target (None: the Italian low-slope '
         r'calibration share, ' + f3(L.pi_s_landslide.iloc[0]) + r'; true target share ' + f3(L[L.region == "Indonesia"].pi_t_landslide.iloc[0])
         + r' in Indonesia and ' + f3(L[L.region == "Washington"].pi_t_landslide.iloc[0]) + r' in Washington). '
         r'Brackets: 95\% spatial block-bootstrap interval (12~km). '
         r'Single: share of single-label sets. Seed 42.}',
         r'\label{tab:S15}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lllllccccc}\toprule',
         r'Scheme & Region & Cell & Nominal & Weights & Share & Coverage & Landslides & Non-landslides & Single \\ \midrule']
prev = None
for _, r in L.iterrows():
    key = (r.scheme, r.region)
    if prev is not None and key != prev:
        lines.append(r'\addlinespace')
    prev = key
    share = {'unweighted': f3(r.pi_s_landslide), 'oracle': f3(r.pi_t_landslide),
             'bbse': f3(r.pi_t_landslide_est)}[r.weights]
    lines.append(f'{SCH[r.scheme]} & {r.region} & {r.status} & {int(round(r.nominal * 100))}\\% & {W[r.weights]} & '
                 f'{share} & {f3(r.coverage)} [{f3(r.block_ci_lo)}, {f3(r.block_ci_hi)}] & {f3(r.landslide_cov)} & '
                 f'{f3(r.nonlandslide_cov)} & {f3(r.singleton)} \\\\')
lines += [r'\bottomrule\end{tabular}}\end{table}', '']
out += lines

# ---------------------------------------------------------------- S16 warning decomposition
S = pd.read_csv('results/rev1_wp10_warning_decomposition_summary.csv')
lines = [r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
         r'\caption{Decomposition of the coverage drop behind the label-free warning signal, for the conditions with a '
         r'shortfall of more than 3 points (of 504 tercile $\times$ region $\times$ scheme $\times$ level $\times$ split '
         r'conditions). In binary prediction only single-label sets can miss, so coverage $=1-s\,e$ ($s$: share of '
         r'single-label sets; $e$: share of those that miss). The drop relative to the same Italian tercile splits '
         r'exactly into a confidence part $(s_t-s_{\mathrm{IT}})\,e_{\mathrm{IT}}$ and an error-rate part '
         r'$s_t\,(e_t-e_{\mathrm{IT}})$. Error $>$0: share of conditions with a positive error-rate part. Means over '
         r'conditions; Confidence share: confidence part as a share of the summed drop (above 1 when the error-rate '
         r'part is negative).}',
         r'\label{tab:S16}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lllrccccccc}\toprule',
         r'Scheme & Region & Tercile & $n$ & Drop & Confidence & Error rate & Error $>$0 & Confidence share & $e_t$ & $e_{\mathrm{IT}}$ \\ \midrule']
rows = S[S.group != 'all failing'].copy()
rows[['scheme', 'region', 'tercile']] = rows.group.str.split(' ', expand=True)
rows['o'] = rows.tercile.map({'low': 0, 'mid': 1, 'high': 2})
for _, r in rows.sort_values(['scheme', 'region', 'o'], ascending=[False, True, True]).iterrows():
    lines.append(f'{SCH[r.scheme]} & {r.region} & {r.tercile} & {int(r.n)} & {f3(r.mean_drop)} & '
                 f'{f3(r.mean_confidence_part)} & {f3(r.mean_error_rate_part)} & {f3(r.error_rate_part_positive)} & '
                 f'{f3(r.confidence_share_of_drop)} & {f3(r.mean_e_t)} & {f3(r.mean_e_it)} \\\\')
a = S[S.group == 'all failing'].iloc[0]
lines.append(r'\midrule')
lines.append(f'All & & & {int(a.n)} & {f3(a.mean_drop)} & {f3(a.mean_confidence_part)} & {f3(a.mean_error_rate_part)} & '
             f'{f3(a.error_rate_part_positive)} & {f3(a.confidence_share_of_drop)} & & \\\\')
lines += [r'\bottomrule\end{tabular}}\end{table}', '']
out += lines

open('revision/drafts/06_tables.tex', 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out))
