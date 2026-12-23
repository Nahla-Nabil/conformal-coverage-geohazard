"""
Revision-1 round 3 (pre-registration deviation 7e): predictive contribution of the aspect terms (northness, eastness).
Within each region, spatially blocked 5-fold cross-validated AUC (12 km blocks, random forest of the paper), for the four
common features and for the same set without the aspect terms; also slope alone. Same blocked-CV helper as
scripts/rev1_wp2_models.py (copied verbatim). Gate: the four-feature RF AUC equals results/rev1_wp2_feature_ceiling.csv.
Output: results/rev1_wp7_aspect_auc.csv
"""
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from rev1_common import assert_baseline, load_regions, RANDOM_STATE

assert_baseline()


def blocked_auc(X, y, xy, model_fn, block_m=12000):
    groups = np.floor(xy[:, 0] / block_m).astype(int) * 100000 + np.floor(xy[:, 1] / block_m).astype(int)
    p = np.zeros(len(y))
    for trn, tst in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[trn])
        m = model_fn().fit(sc.transform(X[trn]), y[trn])
        p[tst] = m.predict_proba(sc.transform(X[tst]))[:, 1]
    return roc_auc_score(y, p), len(np.unique(groups))


rf = lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
it, ind, wa = load_regions()
su = gpd.read_file('data/italy/gpkg/input_data_gpkg/su_benchmark_final.gpkg')
it = it.set_index('id').loc[su['id']].reset_index()
xy = {'Italy': np.column_stack([su.geometry.centroid.x, su.geometry.centroid.y])}
coords = pd.read_csv('data/rev1/point_coordinates.csv')
for name, key, d in (('Indonesia', 'Indonesia', ind), ('Washington', 'USA-WA', wa)):
    c = coords[coords.region == key]
    assert (c['id'].values == d['id'].values).all()
    xy[name] = c[['x', 'y']].values
# Indonesia: features sampled from the published rasters exactly as in rev1_wp2_models.py (feature-ceiling block)
import rasterio
from rasterio.sample import sample_gen
pts = list(zip(*xy['Indonesia'].T))
lay = {}
for k in ('slope', 'aspect', 'profc'):
    with rasterio.open(f'data/indonesia/rasters/map_{k}.tif') as s:
        lay[k] = np.array([v[0] for v in sample_gen(s, pts)], float)
ind_r = pd.DataFrame({'slope': lay['slope'], 'curvature': lay['profc'],
                      'northness': np.cos(np.radians(lay['aspect'])), 'eastness': np.sin(np.radians(lay['aspect'])),
                      'target': coords[coords.region == 'Indonesia']['target'].values})
data = {'Italy': it, 'Indonesia': ind_r, 'Washington': wa}
SETS = {'4 common': ['slope', 'curvature', 'northness', 'eastness'], 'without aspect': ['slope', 'curvature'],
        'slope only': ['slope']}
ref = pd.read_csv('results/rev1_wp2_feature_ceiling.csv')
rows = []
for reg, d in data.items():
    for label, cols in SETS.items():
        a, nb = blocked_auc(d[cols].values, d['target'].values, xy[reg], rf)
        if label == '4 common':
            r0 = ref[(ref.region == reg) & (ref.feature_set == '4 common') & (ref.model == 'RF')].blocked_cv_auc.iloc[0]
            assert abs(a - r0) < 1e-9, (reg, a, r0)
        rows.append(dict(region=reg, feature_set=label, blocked_cv_auc=a, n_blocks=nb))
    print(f'{reg} done')
out = pd.DataFrame(rows)
out.to_csv('results/rev1_wp7_aspect_auc.csv', index=False)
print(out.round(3).to_string(index=False))
