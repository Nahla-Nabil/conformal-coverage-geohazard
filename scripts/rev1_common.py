"""
Shared helpers for revision-1 analyses (GEOAI-D-26-00151 major revision).

Reproduces the seed-42 baseline pipeline exactly (scripts/pipeline_core.py +
scripts/mondrian_slope_stratified.py) and exposes it as functions, so every
rev1_* script can run a variant (different features, scaler mode, classifier,
or target-region data) through the identical split / LAC / Mondrian procedure.

Every rev1_* script must call assert_baseline() before reporting any variant:
it re-runs the default configuration and checks it against the committed
results/coverage_results.csv and results/mondrian_slope_stratified.csv to
within 1e-9 (see revision/preregistration.md).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
ALPHAS = [0.10, 0.05]  # -> 90%, 95% nominal coverage
DATA_PATH = 'data/combined_common4_predictors_3region.csv'
BIN_LABELS = ['low', 'mid', 'high']


# ---------------------------------------------------------------------------
# Data and split
# ---------------------------------------------------------------------------
def load_regions(path=DATA_PATH):
    df = pd.read_csv(path)
    italy = df[df['region'] == 'Italy'].reset_index(drop=True)
    indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)
    washington = df[df['region'] == 'USA-WA'].reset_index(drop=True)
    return italy, indonesia, washington


def split_italy(italy, random_state=RANDOM_STATE):
    # Copied verbatim from scripts/pipeline_core.py (section 2).
    ita_train, ita_rem = train_test_split(
        italy, test_size=0.30, stratify=italy[TARGET], random_state=random_state
    )
    ita_cal, ita_test = train_test_split(
        ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=random_state
    )
    return ita_train, ita_cal, ita_test


def default_model(random_state=RANDOM_STATE):
    return RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)


# ---------------------------------------------------------------------------
# Conformal (copied from scripts/pipeline_core.py)
# ---------------------------------------------------------------------------
def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return np.quantile(scores, q_level, method='higher')


def proba_true(proba, y):
    return proba[np.arange(len(y)), np.asarray(y).astype(int)]


def covered_mask(proba, y, q_hat):
    return proba_true(proba, y) >= (1 - q_hat)


def set_sizes(proba, q_hat):
    return (proba >= (1 - q_hat)).sum(axis=1)


# ---------------------------------------------------------------------------
# Mondrian slope terciles (logic from scripts/mondrian_slope_stratified.py)
# ---------------------------------------------------------------------------
def csv_roundtrip(values):
    """Pass values through pandas CSV write/read, as the committed pipeline did."""
    import io
    return pd.read_csv(io.StringIO(pd.DataFrame({'v': values}).to_csv(index=False)))['v'].values


def tercile_cutpoints(cal_slope):
    c1, c2 = np.quantile(cal_slope, [1 / 3, 2 / 3])
    return c1, c2


def assign_bin(slope_vals, c1, c2):
    return np.where(slope_vals <= c1, 'low', np.where(slope_vals <= c2, 'mid', 'high'))


def assign_bins_general(slope_vals, cutpoints):
    """Bins (-inf,c1], (c1,c2], ..., (ck,inf); labels 'b0'..'bk'."""
    idx = np.searchsorted(np.asarray(cutpoints), slope_vals, side='left')
    return np.array([f'b{i}' for i in idx])


def hybrid_regions(italy=None, indonesia=None, washington=None, split_seed=RANDOM_STATE):
    """Exploratory 'hybrid' harmonization (deviation #3): OOD curvature standardized within
    its own region and mapped onto Italy-train curvature scale; all other features left raw so
    that run_pipeline(scaler_mode='italy') puts slope/aspect on the same physical scale."""
    if italy is None:
        italy, i2, w2 = load_regions()
        indonesia = i2 if indonesia is None else indonesia
        washington = w2 if washington is None else washington
    tr, _, _ = split_italy(italy, split_seed)
    mu, sd = tr['curvature'].mean(), tr['curvature'].std(ddof=0)
    out = []
    for d in (indonesia, washington):
        d = d.copy()
        z = (d['curvature'] - d['curvature'].mean()) / d['curvature'].std(ddof=0)
        d['curvature'] = z * sd + mu
        out.append(d)
    return italy, out[0], out[1]


def run_scheme(scheme, features=FEATURES, model=None, split_seed=RANDOM_STATE):
    """scheme in {'per_region', 'italy', 'hybrid'}."""
    if scheme == 'hybrid':
        it, ind, wa = hybrid_regions(split_seed=split_seed)
        return run_pipeline(features=features, scaler_mode='italy', model=model,
                            italy=it, indonesia=ind, washington=wa, split_seed=split_seed)
    return run_pipeline(features=features, scaler_mode=scheme, model=model, split_seed=split_seed)


# ---------------------------------------------------------------------------
# Full pipeline run
# ---------------------------------------------------------------------------
def run_pipeline(features=FEATURES, scaler_mode='per_region', model=None,
                 italy=None, indonesia=None, washington=None, split_seed=RANDOM_STATE,
                 slope_col='slope'):
    """Train on Italy, LAC-calibrate on Italy cal, predict all evaluation sets.

    scaler_mode: 'per_region' (paper default: Italy scaler fit on Italy train,
                 each OOD region standardized with its own scaler) or
                 'italy' (Italy-train scaler applied to every region; R3.2).
    Returns a dict with probabilities, labels, raw slope, calibration scores.
    """
    if italy is None or indonesia is None or washington is None:
        i0, n0, w0 = load_regions()
        italy = i0 if italy is None else italy
        indonesia = n0 if indonesia is None else indonesia
        washington = w0 if washington is None else washington
    features = list(features)
    ita_train, ita_cal, ita_test = split_italy(italy, split_seed)

    italy_scaler = StandardScaler().fit(ita_train[features])
    X_train = italy_scaler.transform(ita_train[features])
    X_cal = italy_scaler.transform(ita_cal[features])
    X_test = italy_scaler.transform(ita_test[features])
    if scaler_mode == 'per_region':
        X_indo = StandardScaler().fit(indonesia[features]).transform(indonesia[features])
        X_wa = StandardScaler().fit(washington[features]).transform(washington[features])
    elif scaler_mode == 'italy':
        X_indo = italy_scaler.transform(indonesia[features])
        X_wa = italy_scaler.transform(washington[features])
    else:
        raise ValueError(scaler_mode)

    if model is None:
        model = default_model()
    model.fit(X_train, ita_train[TARGET].values)
    assert list(model.classes_) == [0, 1]

    y_cal = ita_cal[TARGET].values
    proba_cal = model.predict_proba(X_cal)
    return {
        'model': model,
        'features': features,
        'scores_cal': 1 - proba_true(proba_cal, y_cal),
        'proba_cal': proba_cal,
        'cal_slope': ita_cal[slope_col].values,
        'cal_y': y_cal,
        'sets': {
            'Italy test': dict(proba=model.predict_proba(X_test), y=ita_test[TARGET].values,
                               slope=ita_test[slope_col].values, df=ita_test),
            'Indonesia': dict(proba=model.predict_proba(X_indo), y=indonesia[TARGET].values,
                              slope=indonesia[slope_col].values, df=indonesia),
            'Washington': dict(proba=model.predict_proba(X_wa), y=washington[TARGET].values,
                               slope=washington[slope_col].values, df=washington),
        },
    }


def pooled_coverage(run):
    rows = []
    for alpha in ALPHAS:
        q = conformal_qhat(run['scores_cal'], alpha)
        for name, s in run['sets'].items():
            cov = covered_mask(s['proba'], s['y'], q)
            sz = set_sizes(s['proba'], q)
            rows.append(dict(nominal=1 - alpha, dataset=name, q_hat=q, n=len(cov),
                             n_covered=int(cov.sum()), coverage=cov.mean(),
                             mean_set_size=sz.mean(), singleton_rate=(sz == 1).mean()))
    return pd.DataFrame(rows)


def mondrian(run, cutpoints=None, bin_fn=None, datasets=('Indonesia', 'Washington'), in_memory=False):
    """Per-bin q_hat from Italy cal points in that bin, applied to each dataset.

    Returns (summary DataFrame, per-point covered dict {(dataset, nominal_pct): bool array},
    per-point bin dict {dataset: labels}).
    """
    if cutpoints is None:
        cutpoints = tercile_cutpoints(run['cal_slope'])
    if bin_fn is None:
        if len(cutpoints) == 2:
            bin_fn = lambda v: assign_bin(v, *cutpoints)
        else:
            bin_fn = lambda v: assign_bins_general(v, cutpoints)
    cal_bin = bin_fn(run['cal_slope'])
    labels = [b for b in (BIN_LABELS if len(cutpoints) == 2 else
                          [f'b{i}' for i in range(len(cutpoints) + 1)])]
    rows, covered, bins = [], {}, {}
    for name in datasets:
        s = run['sets'][name]
        b = bin_fn(s['slope'])
        bins[name] = b
        # Paper convention for Mondrian (scripts/mondrian_slope_stratified.py): class-0
        # probability taken as 1 - p1, not predict_proba[:, 0]. RF probabilities lie on a
        # 1/300 grid, so the two differ in the last float bit exactly at q_hat ties.
        # The committed Mondrian numbers also read p1 back from CSV, which moves some values by
        # 1 ulp; at RF tie points this flips coverage of a few Washington high-bin points
        # (0.9463 vs 0.9472 at 95%). csv_roundtrip() reproduces the committed numbers exactly.
        if in_memory:  # convention of scripts/split_seed_sensitivity.py (predict_proba columns, no round-trip)
            pt = proba_true(s['proba'], s['y'])
        else:
            p1 = csv_roundtrip(s['proba'][:, 1])
            pt = np.where(s['y'] == 1, p1, 1 - p1)
        for alpha in ALPHAS:
            pct = int(round((1 - alpha) * 100))
            cov_all = np.zeros(len(b), dtype=bool)
            sz_all = np.zeros(len(b), dtype=int)
            for lab in labels:
                cm = cal_bin == lab
                m = b == lab
                if cm.sum() == 0:
                    q = np.nan
                    cov = np.zeros(m.sum(), dtype=bool)
                else:
                    q = conformal_qhat(run['scores_cal'][cm], alpha)
                    cov = pt[m] >= (1 - q)
                    sz_all[m] = set_sizes(s['proba'][m], q)
                cov_all[m] = cov
                rows.append(dict(dataset=name, bin=lab, nominal=1 - alpha, n_cal=int(cm.sum()),
                                 n=int(m.sum()), q_hat=q,
                                 coverage=cov.mean() if m.sum() else np.nan,
                                 singleton_rate=(sz_all[m] == 1).mean() if m.sum() else np.nan))
            covered[(name, pct)] = cov_all
    return pd.DataFrame(rows), covered, bins


def bootstrap_ci(covered_bool, n_boot=10000, random_state=RANDOM_STATE):
    """Percentile bootstrap identical to scripts/mondrian_slope_stratified.py."""
    rng = np.random.default_rng(random_state)
    n = len(covered_bool)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        boot[i] = rng.choice(covered_bool, size=n, replace=True).mean()
    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def bootstrap_diff_ci(a, b, n_boot=10000, random_state=RANDOM_STATE):
    """CI for mean(a) - mean(b), resampling each group independently."""
    rng = np.random.default_rng(random_state)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        boot[i] = rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


# ---------------------------------------------------------------------------
# Baseline regression gate
# ---------------------------------------------------------------------------
def assert_baseline(tol=1e-9, verbose=True):
    run = run_pipeline()
    pooled = pooled_coverage(run)
    ref = pd.read_csv('results/coverage_results.csv')
    name_map = {'Italy test (in-distribution)': 'Italy test',
                'Indonesia (out-of-distribution)': 'Indonesia',
                'Washington (out-of-distribution)': 'Washington'}
    ref['dataset'] = ref['dataset'].map(name_map)
    m = ref.merge(pooled, left_on=['nominal_coverage', 'dataset'], right_on=['nominal', 'dataset'])
    assert len(m) == 6, f'pooled baseline rows matched: {len(m)}'
    d1 = (m['empirical_coverage'] - m['coverage']).abs().max()
    d2 = (m['q_hat_x'] - m['q_hat_y']).abs().max()

    mond, _, _ = mondrian(run)
    mref = pd.read_csv('results/mondrian_slope_stratified.csv')
    mref = mref[mref['bin'].isin(BIN_LABELS)]
    worst = 0.0
    for _, r in mref.iterrows():
        for ds, col in (('Indonesia', 'empirical_coverage'), ('Washington', 'wa_empirical_coverage')):
            v = mond[(mond.dataset == ds) & (mond.bin == r['bin']) &
                     np.isclose(mond.nominal, r['nominal_coverage'])]['coverage'].iloc[0]
            worst = max(worst, abs(v - r[col]))
    maxdiff = max(d1, d2, worst)
    if verbose:
        print(f'[assert_baseline] pooled max diff {max(d1, d2):.2e}; Mondrian max diff {worst:.2e}')
    if maxdiff > tol:
        raise SystemExit(f'BASELINE REGRESSION FAILED (max diff {maxdiff:.2e}) -- do not trust variants.')
    if verbose:
        print('[assert_baseline] PASSED -- seed-42 pooled and Mondrian results reproduced.')
    return run


if __name__ == '__main__':
    assert_baseline()
