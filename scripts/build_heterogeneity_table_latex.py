"""
Development-plan item C: renders results/cross_regional_heterogeneity_table.csv
(already built and verified by build_heterogeneity_table.py) as a
booktabs-style LaTeX table fragment, matching main.tex's existing table
conventions (\\toprule/\\midrule/\\bottomrule, p{} wrapped columns like
Table tab:features already uses for its Note column).

Writes to heterogeneity_table_draft.tex at the repo root -- same convention
as references_new_bibitems.tex: a drop-in fragment, NOT inserted into
main.tex, staged for the writing stage. Do not compile this file standalone
-- it is a \\begin{table}...\\end{table} block only.

Escaping: minimal LaTeX special-character escaping (%, &, #, _) applied to
every cell -- the source CSV's text was written as plain prose, not
LaTeX-escaped, so this must happen before the text is usable in a .tex file.
"""

import pandas as pd

df = pd.read_csv('results/cross_regional_heterogeneity_table.csv')


def escape(s):
    s = str(s)
    for ch, esc in [('\\', r'\textbackslash{}'), ('%', r'\%'), ('&', r'\&'),
                     ('#', r'\#'), ('_', r'\_'), ('~', r'\textasciitilde{}')]:
        s = s.replace(ch, esc)
    return s


lines = []
lines.append(r'% Draft LaTeX table for the cross-regional heterogeneity comparison')
lines.append(r'% (Italy vs. Indonesia vs. Washington: spatial support, presence-geometry')
lines.append(r'% availability, temporal dating precision, pseudo-absence method, curvature')
lines.append(r'% statistic/scale, sample size, data source/license). Every cell states what')
lines.append(r'% was actually verified and where -- see build_heterogeneity_table.py.')
lines.append(r'%')
lines.append(r'% NOT YET INSERTED into main.tex -- staged here for the writing stage, same')
lines.append(r'% convention as references_new_bibitems.tex. Do not compile this file')
lines.append(r'% standalone.')
lines.append(r'\begin{table}[h]')
lines.append(r'\centering')
lines.append(r'\caption{PLACEHOLDER CAPTION -- cross-regional heterogeneity: Italy, Indonesia, and Washington compared on spatial support, presence-geometry availability, temporal dating precision, pseudo-absence method, curvature statistic and scale, sample size, and data source/license.}')
lines.append(r'\label{tab:heterogeneity}')
lines.append(r'\small')
lines.append(r'\begin{tabular}{p{2.6cm}p{4cm}p{4cm}p{4cm}}')
lines.append(r'\toprule')
lines.append(r'Attribute & Italy & Indonesia & Washington \\')
lines.append(r'\midrule')
for _, row in df.iterrows():
    cells = [escape(row['attribute']), escape(row['Italy']), escape(row['Indonesia']), escape(row['Washington'])]
    lines.append(' & '.join(cells) + r' \\')
    lines.append(r'\addlinespace')
lines.append(r'\bottomrule')
lines.append(r'\end{tabular}')
lines.append(r'\end{table}')

out_path = 'heterogeneity_table_draft.tex'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')

print(f'Saved -> {out_path} ({len(df)} rows, not yet inserted into main.tex)')
