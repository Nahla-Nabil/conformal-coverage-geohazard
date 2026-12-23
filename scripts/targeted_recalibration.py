import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ['slope', 'curvature', 'northness', 'eastness']
TARGET = 'target'
LOW_SLOPE_CUTOFF = 7.079  # from Mondrian bin cutpoint (Italy calibration terciles)

df = pd.read_csv('data/combined_common4_predictors.csv')
italy = df[df['region'] == 'Italy'].reset_index(drop=True)
indonesia = df[df['region'] == 'Indonesia'].reset_index(drop=True)

ita_train, ita_rem = train_test_split(italy, test_size=0.30, stratify=italy[TARGET], random_state=RANDOM_STATE)
ita_cal, ita_test = train_test_split(ita_rem, test_size=0.50, stratify=ita_rem[TARGET], random_state=RANDOM_STATE)

italy_scaler = StandardScaler().fit(ita_train[FEATURES])
X_train = italy_scaler.transform(ita_train[FEATURES])
X_cal = italy_scaler.transform(ita_cal[FEATURES])

indonesia_scaler = StandardScaler().fit(indonesia[FEATURES])

rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, ita_train[TARGET].values)

def conformal_qhat(scores, alpha):
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, q_level, method='higher')

ita_cal_low = ita_cal[ita_cal['slope'] < LOW_SLOPE_CUTOFF].reset_index(drop=True)
X_cal_low = italy_scaler.transform(ita_cal_low[FEATURES])
proba_cal_low = rf.predict_proba(X_cal_low)
y_cal_low = ita_cal_low[TARGET].values
scores_cal_low = 1 - proba_cal_low[np.arange(len(y_cal_low)), y_cal_low.astype(int)]
print(f'Italy low-slope calibration pool: n={len(ita_cal_low)}')

indo_low = indonesia[indonesia['slope'] < LOW_SLOPE_CUTOFF].reset_index(drop=True)
print(f'Indonesia low-slope stratum: n={len(indo_low)}')

X_indo_low_full = indonesia_scaler.transform(indo_low[FEATURES])
proba_indo_low_full = rf.predict_proba(X_indo_low_full)
y_indo_low_full = indo_low[TARGET].values

TEST_FRAC = 0.4
ADD_SIZES = [0, 10, 20, 40, 60, 80]
N_TEST_SEEDS = 30
N_CAL_REPEATS = 20

results = []

for alpha, tag in [(0.10, '90'), (0.05, '95')]:
    nominal = 1 - alpha
    for add_n in ADD_SIZES:
        coverages = []
        for test_seed in range(N_TEST_SEEDS):
            rs = 1000 + test_seed
            donor_idx, test_idx = train_test_split(np.arange(len(indo_low)), test_size=TEST_FRAC, random_state=rs)
            if add_n > len(donor_idx):
                continue
            for cal_repeat in range(N_CAL_REPEATS):
                rs2 = 5000 + test_seed * 100 + cal_repeat
                rng = np.random.RandomState(rs2)
                add_idx = rng.choice(donor_idx, size=add_n, replace=False) if add_n > 0 else np.array([], dtype=int)

                if add_n > 0:
                    added_scores = 1 - proba_indo_low_full[add_idx, y_indo_low_full[add_idx].astype(int)]
                    combined_scores = np.concatenate([scores_cal_low, added_scores])
                else:
                    combined_scores = scores_cal_low

                q_hat = conformal_qhat(combined_scores, alpha)

                proba_test_pts = proba_indo_low_full[test_idx]
                y_test_pts = y_indo_low_full[test_idx]
                covered = (proba_test_pts >= (1 - q_hat))[np.arange(len(y_test_pts)), y_test_pts.astype(int)]
                coverages.append(covered.mean())

        coverages = np.array(coverages)
        results.append({
            'nominal_coverage': nominal,
            'targeted_added_n': add_n,
            'mean_empirical_coverage': coverages.mean(),
            'std_empirical_coverage': coverages.std(),
            'n_evaluations': len(coverages),
            'coverage_gap': coverages.mean() - nominal,
        })

res_df = pd.DataFrame(results)
res_df.to_csv('results/targeted_recalibration_low_slope.csv', index=False)
print()
print(res_df.to_string(index=False))
print()
print('Saved -> results/targeted_recalibration_low_slope.csv')
