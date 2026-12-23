"""
Follow-up to shap_diagnostic.py's cross-region low-slope-bin SHAP comparison.

That comparison found slope's mean signed SHAP far more negative for
Indonesia (-0.392) than Washington (-0.169) within the shared 0-7.079 deg
bin, but also found the two regions' SLOPE SUB-DISTRIBUTIONS within that bin
are not matched (Washington skews notably flatter: mean 2.90 deg vs
Indonesia's 4.44 deg, Cohen's d=-0.74). The "opposite direction" argument
against a mechanical composition effect (flatter slope should, if anything,
push SHAP MORE negative, not less, if the effect were purely mechanical)
rests on an unverified monotonicity assumption. This script tests that
assumption directly: restrict BOTH regions to a shared slope sub-range that
both actually populate (3.5-7.079 deg, per instruction) and re-run the exact
same cross-region SHAP comparison on this slope-matched subset only.

If slope's divergence persists at similar magnitude here, that is a clean,
direct confirmation of genuine model-behavior divergence -- the composition
confound is no longer available as an alternative explanation, because the
two groups now share closely-matched slope values, not just matched
curvature/northness/eastness. If the divergence shrinks substantially, the
"mix of both" framing needs to be revised toward the composition side.
"""

import numpy as np
import pandas as pd
import joblib
import shap
from scipy.stats import mannwhitneyu

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
std_cols = [f'{f}_std' for f in FEATURES]
C1 = 7.079
SUBRANGE_LOW = 3.5
SUBRANGE_HIGH = C1
SHAP_SUBSAMPLE_N = 2500

model = joblib.load('results/model_rf.joblib')
explainer = shap.TreeExplainer(model)

indo_full = pd.read_csv('results/indonesia_eval.csv')
wa_full = pd.read_csv('results/thirdregion_eval.csv')

# ---------------------------------------------------------------------------
# 1. Restrict both regions to the shared slope sub-range; verify the
#    sub-distributions are now actually matched (not just the outer bounds).
# ---------------------------------------------------------------------------
indo_sub = indo_full[(indo_full['slope'] >= SUBRANGE_LOW) & (indo_full['slope'] <= SUBRANGE_HIGH)].reset_index(drop=True)
wa_sub_full = wa_full[(wa_full['slope'] >= SUBRANGE_LOW) & (wa_full['slope'] <= SUBRANGE_HIGH)].reset_index(drop=True)

print(f'=== SHARED SLOPE SUB-RANGE [{SUBRANGE_LOW}, {SUBRANGE_HIGH}] deg ===')
print(f'Indonesia: n={len(indo_sub)}   Washington: n={len(wa_sub_full)}')
print()

isl, wsl = indo_sub['slope'], wa_sub_full['slope']
u, p = mannwhitneyu(isl, wsl, alternative='two-sided')
pooled_std = np.sqrt(((len(isl)-1)*isl.std(ddof=1)**2 + (len(wsl)-1)*wsl.std(ddof=1)**2) / (len(isl)+len(wsl)-2))
d = (wsl.mean() - isl.mean()) / pooled_std
print('Slope sub-distribution WITHIN the shared sub-range (verifying the match actually worked):')
print(f'  Indonesia:  mean={isl.mean():.3f}  median={isl.median():.3f}  std={isl.std():.3f}')
print(f'  Washington: mean={wsl.mean():.3f}  median={wsl.median():.3f}  std={wsl.std():.3f}')
print(f'  Mann-Whitney p={p:.3e}, Cohens d (WA-Indo)={d:+.3f} '
      f'(compare to the UNRESTRICTED low bin\'s d=-0.740 -- this should be much smaller if the match worked)')
print()

# ---------------------------------------------------------------------------
# 2. SHAP on this shared sub-range for both regions (Washington subsampled
#    only if still too large for exact computation; disclosed either way).
# ---------------------------------------------------------------------------
if len(wa_sub_full) > SHAP_SUBSAMPLE_N:
    wa_sub = wa_sub_full.sample(n=SHAP_SUBSAMPLE_N, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f'Washington sub-range subsampled for SHAP: n={len(wa_sub)} of {len(wa_sub_full)} '
          f'(RANDOM_STATE={RANDOM_STATE}) -- full sub-range set was still too large for exact TreeExplainer.')
else:
    wa_sub = wa_sub_full
    print(f'Washington sub-range small enough for exact SHAP: n={len(wa_sub)} (no subsampling needed).')
print()

def get_shap_class1(X):
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        return raw[1]
    elif raw.ndim == 3:
        return raw[:, :, 1]
    return raw

shap_indo_sub = pd.DataFrame(get_shap_class1(indo_sub[std_cols].values), columns=FEATURES)
shap_wa_sub = pd.DataFrame(get_shap_class1(wa_sub[std_cols].values), columns=FEATURES)

# ---------------------------------------------------------------------------
# 3. Same cross-region comparison table as shap_diagnostic.py's original check
# ---------------------------------------------------------------------------
rows = []
for feat in FEATURES:
    a = shap_indo_sub[feat].values
    b = shap_wa_sub[feat].values
    u_stat, p_val = mannwhitneyu(a, b, alternative='two-sided')
    pooled_std_f = np.sqrt(((len(a)-1)*a.std(ddof=1)**2 + (len(b)-1)*b.std(ddof=1)**2) / (len(a)+len(b)-2))
    d_f = (b.mean() - a.mean()) / pooled_std_f if pooled_std_f > 0 else np.nan
    rows.append({
        'feature': feat,
        'indo_mean_signed_shap': a.mean(), 'indo_mean_abs_shap': np.abs(a).mean(),
        'wa_mean_signed_shap': b.mean(), 'wa_mean_abs_shap': np.abs(b).mean(),
        'mannwhitney_p': p_val, 'cohens_d_wa_minus_indo': d_f,
    })
summary = pd.DataFrame(rows)
print(f'=== CROSS-REGION SHAP COMPARISON, SLOPE-MATCHED SUB-RANGE [{SUBRANGE_LOW}, {SUBRANGE_HIGH}] deg ===')
print(summary.to_string(index=False))
print()
for _, r in summary.iterrows():
    dd = abs(r['cohens_d_wa_minus_indo'])
    tier = 'negligible' if dd < 0.2 else ('small' if dd < 0.5 else ('medium' if dd < 0.8 else 'large'))
    print(f"  {r['feature']:10s}: d={r['cohens_d_wa_minus_indo']:+.3f} ({tier}); Mann-Whitney p={r['mannwhitney_p']:.2e}")
print()

# ---------------------------------------------------------------------------
# 4. Direct before/after comparison for slope specifically -- the crux
# ---------------------------------------------------------------------------
slope_row = summary[summary['feature'] == 'slope'].iloc[0]
print('=== BEFORE vs AFTER slope-matching (slope feature only) ===')
print(f'Unrestricted low bin (0-{C1} deg):      Indonesia SHAP(slope) mean=-0.392, Washington mean=-0.169, d=+1.681')
print(f'Slope-matched sub-range ([{SUBRANGE_LOW},{SUBRANGE_HIGH}] deg): Indonesia SHAP(slope) mean={slope_row["indo_mean_signed_shap"]:.3f}, '
      f'Washington mean={slope_row["wa_mean_signed_shap"]:.3f}, d={slope_row["cohens_d_wa_minus_indo"]:+.3f}')
retained_pct = abs(slope_row['cohens_d_wa_minus_indo']) / 1.681 * 100
print(f'Effect size retained on the matched subset: {retained_pct:.1f}% of the original |d|=1.681')
if retained_pct > 70:
    verdict = 'PERSISTS at similar magnitude -> clean confirmation of genuine model-behavior divergence.'
elif retained_pct > 30:
    verdict = 'PARTIALLY shrinks -> a mix of genuine divergence and some composition effect.'
else:
    verdict = 'SHRINKS SUBSTANTIALLY -> the original divergence was largely a composition artifact, not genuine model divergence.'
print(f'--> {verdict}')
print()

summary.to_csv('results/shap_lowbin_slope_matched_comparison.csv', index=False)
print('Saved -> results/shap_lowbin_slope_matched_comparison.csv')
