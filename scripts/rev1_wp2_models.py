"""
Revision-1 WP2 (R1.2, R1.4, R1.5, R3.13): model strength and feature sufficiency.

2a/2b  Classifiers trained on Italy train (4 common features), conformalized identically:
       logistic regression (baseline), RF (paper), and a tuned HistGradientBoostingClassifier
       (randomized search, 60 configs, 5-fold stratified CV on Italy train only, selection by Brier
       score). Italy test / Indonesia / Washington evaluated once per model, both harmonization
       schemes; pooled + Mondrian low-bin coverage (overall and landslide class) + AUC.
2c     In-domain feature ceiling (spatially blocked 5-fold CV AUC, 12 km blocks, RF and HGB):
       Italy 4 vs 19 features; Indonesia 4 vs 11 published layers (geology/land use one-hot);
       Washington 4 features.
Outputs: results/rev1_wp2_classifiers.csv, results/rev1_wp2_feature_ceiling.csv,
         results/rev1_wp2_hgb_search.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from rev1_common import (assert_baseline, load_regions, split_italy, run_scheme, mondrian,
                         pooled_coverage, bootstrap_ci, FEATURES, RANDOM_STATE)

assert_baseline()
it, ind0, wa0 = load_regions()
tr, _, _ = split_italy(it)
X_tr = StandardScaler().fit_transform(tr[FEATURES])
y_tr = tr['target'].values

# ------------------------------------------------------------------ 2b tuning
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    {'learning_rate': loguniform(0.01, 0.3), 'max_iter': randint(100, 800),
     'max_leaf_nodes': randint(8, 64), 'min_samples_leaf': randint(10, 200),
     'l2_regularization': loguniform(1e-4, 10), 'max_features': uniform(0.5, 0.5)},
    n_iter=60, scoring='neg_brier_score',
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE, n_jobs=-1)
search.fit(X_tr, y_tr)
pd.DataFrame(search.cv_results_).sort_values('rank_test_score').to_csv('results/rev1_wp2_hgb_search.csv', index=False)
best = search.best_params_
print(f'HGB best CV Brier {-search.best_score_:.4f}  params {best}')

cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
MODELS = {
    'logistic_regression': lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'random_forest_paper': lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    'hgb_tuned': lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE, **best),
}
rows = []
for mname, mk in MODELS.items():
    p = cross_val_predict(mk(), X_tr, y_tr, cv=cv, method='predict_proba')[:, 1]
    cv_brier = np.mean((p - y_tr) ** 2)
    cv_auc = roc_auc_score(y_tr, p)
    for scheme in ('per_region', 'hybrid'):
        run = run_scheme(scheme, model=mk())
        pooled = pooled_coverage(run)
        mond, cov, bins = mondrian(run)
        auc = {ds: roc_auc_score(s['y'], s['proba'][:, 1]) for ds, s in run['sets'].items()}
        for pct in (90, 95):
            nom = pct / 100
            rec = dict(model=mname, scheme=scheme, nominal=nom, italy_train_cv_brier=cv_brier,
                       italy_train_cv_auc=cv_auc, auc_italy_test=auc['Italy test'],
                       auc_indonesia=auc['Indonesia'], auc_washington=auc['Washington'])
            for ds in ('Italy test', 'Indonesia', 'Washington'):
                rec[f'pooled_{ds.split()[0].lower()}'] = pooled[(pooled.dataset == ds) &
                                                                np.isclose(pooled.nominal, nom)]['coverage'].iloc[0]
            for ds in ('Indonesia', 'Washington'):
                key = ds.lower()[:3]
                m = bins[ds] == 'low'
                y = run['sets'][ds]['y'][m]
                c = cov[(ds, pct)][m]
                lo, hi = bootstrap_ci(c)
                rec.update({f'{key}_low_cov': c.mean(), f'{key}_low_ci_lo': lo, f'{key}_low_ci_hi': hi,
                            f'{key}_low_cov_landslide': c[y == 1].mean()})
            rows.append(rec)
        print(f'{mname} / {scheme} done')
cls = pd.DataFrame(rows)
cls.to_csv('results/rev1_wp2_classifiers.csv', index=False)

# ------------------------------------------------------------- 2c feature ceiling
def blocked_auc(X, y, xy, model_fn, block_m=12000):
    groups = np.floor(xy[:, 0] / block_m).astype(int) * 100000 + np.floor(xy[:, 1] / block_m).astype(int)
    p = np.zeros(len(y))
    for trn, tst in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[trn])
        m = model_fn().fit(sc.transform(X[trn]), y[trn])
        p[tst] = m.predict_proba(sc.transform(X[tst]))[:, 1]
    return roc_auc_score(y, p), len(np.unique(groups))


rf = lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
hgb = lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE)
ceil_rows = []

# Italy
su = gpd.read_file('data/italy/gpkg/input_data_gpkg/su_benchmark_final.gpkg')
pred19 = [c for c in su.columns if c not in ('id', 'presence1', 'presence2', 'geometry')]
assert len(pred19) == 19, pred19
su_xy = np.column_stack([su.geometry.centroid.x, su.geometry.centroid.y])
m = it.set_index('id').loc[su['id']]
assert (m['target'].values == su['presence1'].values).all(), 'Italy target != presence1'
assert np.allclose(m['slope'].values, su['slope_aver'].values)
for label, cols in (('4 common', ['slope_aver', 'tcurv_aver', 'nthns_aver', 'easns_aver']), ('all 19', pred19)):
    for mn, mf in (('RF', rf), ('HGB', hgb)):
        a, nb = blocked_auc(su[cols].values, su['presence1'].values, su_xy, mf)
        ceil_rows.append(dict(region='Italy', feature_set=label, n_features=len(cols), model=mn,
                              blocked_cv_auc=a, n_blocks=nb, n=len(su)))

# Indonesia: 11 published layers
coords = pd.read_csv('data/rev1/point_coordinates.csv')
ci = coords[coords.region == 'Indonesia']
pts = list(zip(ci.x, ci.y))
R = 'data/indonesia/rasters/'
lay = {}
for k in ('slope', 'aspect', 'profc', 'planc', 'elev', 'twi', 'spi', 'distriv', 'distroad', 'geologi', 'landuse'):
    with rasterio.open(R + f'map_{k}.tif') as s:
        lay[k] = np.array([v[0] for v in sample_gen(s, pts)], float)
idf = pd.DataFrame(lay)
idf['northness'], idf['eastness'] = np.cos(np.radians(idf.aspect)), np.sin(np.radians(idf.aspect))
idf['geologi'] = idf['geologi'].where(idf['geologi'] >= 0, -1).astype(int)  # 1 nodata point -> own category
cat = pd.get_dummies(idf[['geologi', 'landuse']].astype(int).astype(str), prefix=['geo', 'lu'])
cont = ['slope', 'profc', 'northness', 'eastness', 'planc', 'elev', 'twi', 'spi', 'distriv', 'distroad']
y_i = ci['target'].values
for label, X in (('4 common', idf[['slope', 'profc', 'northness', 'eastness']].values),
                 ('all 11 layers', pd.concat([idf[cont], cat], axis=1).values.astype(float))):
    for mn, mf in (('RF', rf), ('HGB', hgb)):
        a, nb = blocked_auc(X, y_i, ci[['x', 'y']].values, mf)
        ceil_rows.append(dict(region='Indonesia', feature_set=label, n_features=X.shape[1], model=mn,
                              blocked_cv_auc=a, n_blocks=nb, n=len(y_i)))

# Washington
cw = coords[coords.region == 'USA-WA']
for mn, mf in (('RF', rf), ('HGB', hgb)):
    a, nb = blocked_auc(wa0[FEATURES].values, wa0['target'].values, cw[['x', 'y']].values, mf)
    ceil_rows.append(dict(region='Washington', feature_set='4 common', n_features=4, model=mn,
                          blocked_cv_auc=a, n_blocks=nb, n=len(wa0)))

ceil = pd.DataFrame(ceil_rows)
ceil.to_csv('results/rev1_wp2_feature_ceiling.csv', index=False)
pd.set_option('display.width', 250)
print(cls[['model', 'scheme', 'nominal', 'italy_train_cv_brier', 'auc_italy_test', 'auc_indonesia', 'auc_washington',
           'pooled_indonesia', 'pooled_washington', 'ind_low_cov', 'ind_low_ci_hi', 'ind_low_cov_landslide',
           'was_low_cov', 'was_low_ci_hi', 'was_low_cov_landslide']].round(3).to_string(index=False))
print(ceil.round(3).to_string(index=False))
