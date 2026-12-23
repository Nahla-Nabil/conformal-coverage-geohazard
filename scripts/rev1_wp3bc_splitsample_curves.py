"""
Revision-1 WP3b (R3.7) and WP3c (R3.8).

3b Split-sample confirmation of the subgroup finding (discovery and evaluation on disjoint data).
   SHAP values are a property of the fixed trained model and each point, so they are computed once;
   what is split is the DATA used to (i) choose the stratifying feature and (ii) evaluate it.
   Discovery half: feature with the largest mean|SHAP| ratio (95 % coverage failures / covered).
   Confirmation half: Mondrian coverage (Italy-calibration terciles of that feature) — the
   reported quantity is coverage in the selected feature's worst tercile and, when slope is
   selected, in the low-slope tercile.
   Splits: 200 random 50/50 splits + 200 spatial-block splits (12 km blocks assigned to halves).
   Region analysed = the region that fails under each scheme:
     per_region -> Indonesia (SHAP from results/shap_indonesia.csv, same model and row order);
     hybrid     -> Washington (SHAP computed here on a stratified random subset of 3,000 points).
3c Conditional coverage curves: logistic regression of covered ~ natural cubic spline(slope)
   (5 knots), with 500-resample bootstrap 95 % bands, per region, per class and overall, under the
   pooled LAC threshold and the slope-Mondrian thresholds, both schemes, both nominal levels.
Outputs: results/rev1_wp3b_splitsample.csv, results/rev1_wp3b_splitsample_summary.csv,
         results/rev1_wp3c_conditional_curves.csv
"""
import sys
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, run_scheme, mondrian, conformal_qhat, proba_true,
                         tercile_cutpoints, assign_bin, load_regions, split_italy, FEATURES)
from sklearn.preprocessing import StandardScaler

assert_baseline()
coords = pd.read_csv('data/rev1/point_coordinates.csv')
it, _, _ = load_regions()
_, ita_cal, _ = split_italy(it)

out_rows = []
curve_rows = []
for scheme, region in (('per_region', 'Indonesia'), ('hybrid', 'Washington')):
    run = run_scheme(scheme)
    s = run['sets'][region]
    df = s['df'].reset_index(drop=True)
    q95 = conformal_qhat(run['scores_cal'], 0.05)
    covered95 = proba_true(s['proba'], s['y']) >= 1 - q95
    if region == 'Indonesia':
        sh = pd.read_csv('results/shap_indonesia.csv')
        assert np.allclose(sh['proba_class1'].values, s['proba'][:, 1]), 'SHAP file row order/model mismatch'
        shap_vals = sh[FEATURES].values
        sub = np.arange(len(df))
    else:
        rng = np.random.default_rng(42)
        sub = np.sort(np.r_[rng.choice(np.flatnonzero(s['y'] == 1), 1500, replace=False),
                            rng.choice(np.flatnonzero(s['y'] == 0), 1500, replace=False)])
        # rebuild the standardized design matrix used by run_scheme('hybrid') for Washington
        from rev1_common import hybrid_regions
        _, _, wa_h = hybrid_regions()
        tr, _, _ = split_italy(it)
        sc = StandardScaler().fit(tr[FEATURES])
        Xw = sc.transform(wa_h[FEATURES])[sub]
        assert np.allclose(run['model'].predict_proba(Xw)[:, 1], s['proba'][sub, 1])
        raw = shap.TreeExplainer(run['model']).shap_values(Xw)
        shap_vals = raw[1] if isinstance(raw, list) else raw[:, :, 1]
    cov_s, y_s, df_s = covered95[sub], s['y'][sub], df.iloc[sub].reset_index(drop=True)
    reg_key = 'Indonesia' if region == 'Indonesia' else 'USA-WA'
    xy = coords[coords.region == reg_key].set_index('id').loc[df_s['id'], ['x', 'y']].values
    blocks = np.floor(xy[:, 0] / 12000).astype(int) * 100000 + np.floor(xy[:, 1] / 12000).astype(int)
    ub = np.unique(blocks)

    # tercile cutpoints of every feature from the Italy calibration set (raw units, Mondrian per feature)
    cal_raw = ita_cal[FEATURES].values
    cal_scores = run['scores_cal']
    pt_all = 1 - proba_true(s['proba'], s['y'])  # nonconformity of each target point

    def confirm(feature, idx):
        j = FEATURES.index(feature)
        c1, c2 = np.quantile(cal_raw[:, j], [1 / 3, 2 / 3])
        cb = assign_bin(cal_raw[:, j], c1, c2)
        tb = assign_bin(df_s[feature].values[idx], c1, c2)
        res = {}
        for b in ('low', 'mid', 'high'):
            q = conformal_qhat(cal_scores[cb == b], 0.05)
            m = tb == b
            res[b] = (pt_all[sub][idx][m] <= q).mean() if m.any() else np.nan
        return res

    for kind in ('random', 'spatial-block'):
        for k in range(200):
            rng = np.random.default_rng(5000 + k)
            if kind == 'random':
                half = rng.permutation(len(sub)) < len(sub) // 2
            else:
                chosen = set(rng.choice(ub, size=len(ub) // 2, replace=False))
                half = np.array([b in chosen for b in blocks])
            disc, conf = np.flatnonzero(half), np.flatnonzero(~half)
            fail = ~cov_s[disc]
            if fail.sum() < 3:
                continue
            ratio = np.abs(shap_vals[disc][fail]).mean(0) / np.abs(shap_vals[disc][~fail]).mean(0)
            sel = FEATURES[int(np.argmax(ratio))]
            res = confirm(sel, conf)
            out_rows.append(dict(scheme=scheme, region=region, split=kind, rep=k, selected=sel,
                                 top_ratio=ratio.max(), conf_low=res['low'], conf_mid=res['mid'],
                                 conf_high=res['high'], conf_worst=np.nanmin(list(res.values())),
                                 n_conf=len(conf)))
    print(f'3b {scheme}/{region} done')

    # ------------------------------------------------------------- 3c curves
    slope = s['slope']
    grid = np.linspace(np.percentile(slope, 1), np.percentile(slope, 99), 60)
    mond, cov, bins = mondrian(run, datasets=(region,))
    for alpha in (0.10, 0.05):
        pct = int(round((1 - alpha) * 100))
        q = conformal_qhat(run['scores_cal'], alpha)
        variants = {'pooled LAC': proba_true(s['proba'], s['y']) >= 1 - q,
                    'slope-Mondrian LAC': cov[(region, pct)]}
        for thr_name, c in variants.items():
            for cls_name, m in (('all', np.ones(len(c), bool)), ('landslide', s['y'] == 1),
                                ('non-landslide', s['y'] == 0)):
                xs, ys = slope[m].reshape(-1, 1), c[m].astype(int)
                if ys.min() == ys.max():
                    continue
                mk = lambda: make_pipeline(SplineTransformer(n_knots=5, degree=3),
                                           LogisticRegression(C=1.0, max_iter=2000))
                fit = mk().fit(xs, ys)
                est = fit.predict_proba(grid.reshape(-1, 1))[:, 1]
                rng = np.random.default_rng(7)
                boots = []
                for _ in range(500):
                    bi = rng.integers(0, len(ys), len(ys))
                    if ys[bi].min() == ys[bi].max():
                        continue
                    boots.append(mk().fit(xs[bi], ys[bi]).predict_proba(grid.reshape(-1, 1))[:, 1])
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                for g, e, l, h in zip(grid, est, lo, hi):
                    curve_rows.append(dict(scheme=scheme, region=region, nominal=1 - alpha,
                                           threshold=thr_name, cls=cls_name, slope=g,
                                           coverage=e, ci_lo=l, ci_hi=h))
    print(f'3c {scheme}/{region} done')

S = pd.DataFrame(out_rows)
S.to_csv('results/rev1_wp3b_splitsample.csv', index=False)
summ = S.groupby(['scheme', 'region', 'split']).agg(
    n_splits=('rep', 'size'), pct_slope_selected=('selected', lambda v: (v == 'slope').mean() * 100),
    conf_low_mean=('conf_low', 'mean'), conf_low_p2_5=('conf_low', lambda v: np.nanpercentile(v, 2.5)),
    conf_low_p97_5=('conf_low', lambda v: np.nanpercentile(v, 97.5)),
    pct_conf_low_below_nominal=('conf_low', lambda v: (v < 0.95).mean() * 100)).reset_index()
summ.to_csv('results/rev1_wp3b_splitsample_summary.csv', index=False)
pd.DataFrame(curve_rows).to_csv('results/rev1_wp3c_conditional_curves.csv', index=False)
pd.set_option('display.width', 220)
print(summ.round(3).to_string(index=False))
print(S.groupby(['scheme', 'split'])['selected'].value_counts().to_string())
