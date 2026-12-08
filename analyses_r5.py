"""Revision-5 cross-city checks: (1) the full set of candidate climate descriptors, compared on the same footing
(per-SD slope, CI, Holm-adjusted P, share of between-city variance explained); (2) robustness of the AET/PET slope to
the uneven climate-zone sample (zone fixed effects, leave-one-zone-out, zone-balanced weights)."""
import json, numpy as np, pandas as pd, statsmodels.api as sm
import suhi63_stats as S
d = pd.read_csv('analysis_table.csv'); nz = d[d.zone != 'Polar'].copy()
nz['log_ai'] = np.log(nz.ai.clip(0.01))
tau0 = S.dersimonian_laird(nz.total, nz.se)['tau2']


def mreg(df, cols, extra_w=None):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / (df.se ** 2 + tau2)
    if extra_w is not None: w = w * extra_w
    return sm.WLS(df.total, sm.add_constant(df[cols].astype(float)), weights=w).fit(cov_type='HC1')


def tau2_resid(df, cols):
    # method-of-moments residual tau2 of a meta-regression (share of between-city variance explained)
    X = sm.add_constant(df[cols].astype(float)).values; y = df.total.values; v = df.se.values ** 2; W = np.diag(1 / v)
    b = np.linalg.solve(X.T @ W @ X, X.T @ W @ y); Q = float((y - X @ b) @ W @ (y - X @ b))
    P = W - W @ X @ np.linalg.solve(X.T @ W @ X, X.T @ W); k = X.shape[1]
    return max(0.0, (Q - (len(y) - k)) / np.trace(P))


DESC = {'tmax_ws': 'warm-season maximum temperature', 'vpd_ws': 'warm-season vapour pressure deficit', 'log_ai': 'log aridity index (P/PET, annual)',
        'soil_ws': 'warm-season soil moisture', 'aet_ws': 'warm-season actual evapotranspiration', 'ef_ws': 'warm-season AET/PET'}
rows = []
for k, lab in DESC.items():
    f = mreg(nz, [k]); sd = nz[k].std()
    rows.append(dict(desc=k, label=lab, per_sd=f.params[k] * sd, lo=f.conf_int().loc[k][0] * sd, hi=f.conf_int().loc[k][1] * sd, p=f.pvalues[k],
                     r2=1 - tau2_resid(nz, [k]) / tau0))
T = pd.DataFrame(rows).sort_values('p')
m = len(T); T['p_holm'] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * T.p.values))
R = {'descriptors': T.to_dict('records'), 'tau2_0': tau0}
# AET/PET with each other descriptor
for k in DESC:
    if k == 'ef_ws': continue
    f = mreg(nz, ['ef_ws', k]); R[f'ef_with_{k}'] = [f.params['ef_ws'], *f.conf_int().loc['ef_ws'], f.params[k], *f.conf_int().loc[k], f.pvalues[k]]
# zone robustness
dz = pd.get_dummies(nz.zone, drop_first=True).astype(float); nz2 = pd.concat([nz, dz], axis=1)
f = mreg(nz2, ['ef_ws'] + list(dz.columns)); R['ef_zoneFE'] = [f.params['ef_ws'], *f.conf_int().loc['ef_ws']]
R['ef_loo_zone'] = {z: (lambda g: [g.params['ef_ws'], *g.conf_int().loc['ef_ws'], int((nz.zone != z).sum())])(mreg(nz[nz.zone != z], ['ef_ws'])) for z in sorted(nz.zone.unique())}
cnt = nz.zone.value_counts(); bw = nz.zone.map(lambda z: len(nz) / (len(cnt) * cnt[z])).values
f = mreg(nz, ['ef_ws'], bw); R['ef_zone_balanced'] = [f.params['ef_ws'], *f.conf_int().loc['ef_ws']]
R['ef_within_zone_slopes'] = {z: (lambda g: [g.params['ef_ws'], *g.conf_int().loc['ef_ws'], int((nz.zone == z).sum())])(mreg(nz[nz.zone == z], ['ef_ws']))
                              for z in sorted(nz.zone.unique()) if (nz.zone == z).sum() >= 15}
R['tmax_signed'] = {'space_tmax': json.load(open('results_new.json'))['space_tmax']}
json.dump(R, open('results_r5.json', 'w'), indent=1, default=float)
print(T[['desc', 'per_sd', 'lo', 'hi', 'p_holm', 'r2']].round(3).to_string()); print({k: np.round(v, 3).tolist() if isinstance(v, list) else v for k, v in R.items() if k.startswith('ef_')})
