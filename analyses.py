import json, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
import meta_stats as S
rng = np.random.default_rng(20240601)
d = pd.read_csv('cities_geo.csv').merge(pd.read_csv('climate_desc.csv'), on='city')
d = d[d.zone != 'Polar'].copy() if False else d
R = {}
z = lambda p: stats.norm.ppf((1 + p) / 2)
# ---------------------------------------------------------- 1. coverage-calibrated intervals
for lab, cov in (('k82', 0.82), ('k71', 0.71)):   # implied inflation factors for reference; 1.53 is used below
    k = 1.96 / z(cov); R[f'infl_{lab}'] = k
    for zone in ['All', 'Tropical', 'Arid', 'Temperate', 'Continental']:
        g = d if zone == 'All' else d[d.zone == zone]
        r0 = S.dersimonian_laird(g.total, g.se); r1 = S.dersimonian_laird(g.total, g.se * k)
        pi = lambda r: (r['mean'] - 1.96 * np.sqrt(r['tau2'] + r['se'] ** 2), r['mean'] + 1.96 * np.sqrt(r['tau2'] + r['se'] ** 2))
        R[f'pool_{lab}_{zone}'] = dict(nominal=(r0['mean'], r0['lo'], r0['hi']), calibrated=(r1['mean'], r1['lo'], r1['hi']),
                                     pi_nom=pi(r0), pi_cal=pi(r1), I2=r1['I2'], k=r1['k'])
    sig0 = ((d.lo > 0) | (d.hi < 0)).sum(); lo1, hi1 = d.total - 1.96 * d.se * k, d.total + 1.96 * d.se * k
    R[f'sig_{lab}'] = dict(nominal=int(sig0), calibrated=int(((lo1 > 0) | (hi1 < 0)).sum()),
                           pos_nom=int((d.lo > 0).sum()), pos_cal=int((lo1 > 0).sum()))
# ---------------------------------------------------------- 2. population weighting
def wmean(g): return np.sum(g.total * g['pop']) / g['pop'].sum()
for zone in ['All', 'Tropical', 'Arid', 'Temperate', 'Continental']:
    g = d if zone == 'All' else d[d.zone == zone]
    b = [wmean(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(4000)]
    R[f'popw_{zone}'] = (wmean(g), np.percentile(b, 2.5), np.percentile(b, 97.5), float(g['pop'].sum()))
R['pop_total'] = float(d['pop'].sum())
# ---------------------------------------------------------- 3. climate in space (between cities)
nz = d[d.zone != 'Polar'].copy()
def mreg(df, cols, se_mult=1.0):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / ((df.se * se_mult) ** 2 + tau2)
    X = sm.add_constant(df[cols].astype(float)); f = sm.WLS(df.total, X, weights=w).fit(cov_type='HC1')
    return f
f1 = mreg(nz, ['tmax_ws']); R['space_tmax'] = (f1.params['tmax_ws'], *f1.conf_int().loc['tmax_ws'], f1.pvalues['tmax_ws'])
nz['log_ai'] = np.log(nz.ai.clip(0.01)); f2 = mreg(nz, ['tmax_ws', 'log_ai'])
R['space_tmax_ai'] = (f2.params['tmax_ws'], *f2.conf_int().loc['tmax_ws'], f2.pvalues['tmax_ws'], f2.params['log_ai'], *f2.conf_int().loc['log_ai'], f2.pvalues['log_ai'])
dz = pd.get_dummies(nz.zone, drop_first=True, dtype=float); nz2 = pd.concat([nz, dz], axis=1)
f3 = mreg(nz2, ['tmax_ws'] + list(dz.columns)); R['space_tmax_zoneFE'] = (f3.params['tmax_ws'], *f3.conf_int().loc['tmax_ws'], f3.pvalues['tmax_ws'])
f4 = mreg(nz, ['ef_ws']); R['space_ef'] = (f4.params['ef_ws'], *f4.conf_int().loc['ef_ws'], f4.pvalues['ef_ws'])
f5 = mreg(nz, ['ef_ws', 'tmax_ws']); R['space_ef_tmax'] = (f5.params['ef_ws'], *f5.conf_int().loc['ef_ws'], f5.pvalues['ef_ws'], f5.params['tmax_ws'], *f5.conf_int().loc['tmax_ws'], f5.pvalues['tmax_ws'])
nonarid = nz[nz.zone != 'Arid']; f6 = mreg(nonarid, ['tmax_ws']); R['space_tmax_nonarid'] = (f6.params['tmax_ws'], *f6.conf_int().loc['tmax_ws'], f6.pvalues['tmax_ws'])
# ---------------------------------------------------------- 4. observed within-city warming (support of the time test)
R['dT_E4_E1'] = (nz.dT_E4_E1.median(), nz.dT_E4_E1.quantile(.25), nz.dT_E4_E1.quantile(.75), nz.dT_E4_E1.quantile(.9), nz.dT_E4_E1.max())
R['dT_E3_E1'] = (nz.dT_E3_E1.median(), nz.dT_E3_E1.quantile(.25), nz.dT_E3_E1.quantile(.75))
R['trend_dec'] = (nz.trend_tmax_dec.median(), nz.trend_tmax_dec.quantile(.25), nz.trend_tmax_dec.quantile(.75))
proj = {'SSP2-4.5 2041-2070': 1.5, 'SSP2-4.5 2071-2100': 2.2, 'SSP5-8.5 2041-2070': 2.0, 'SSP5-8.5 2071-2100': 3.9}
R['frac_cities_obs_ge'] = {k: float((nz.dT_E4_E1 >= v).mean()) for k, v in proj.items()}
R['between_city_tmax_range'] = (nz.tmax_ws.quantile(.05), nz.tmax_ws.quantile(.95), nz.tmax_ws.min(), nz.tmax_ws.max())
# ---------------------------------------------------------- 5. bounded amplification from the within-city slope
b, lo, hi = -0.02, -0.04, 0.00            # within-city slope reported in the manuscript (city fixed effects, four epochs)
se = (hi - lo) / (2 * 1.96); k = 1.53      # simulation calibration factor (Supplementary Table 11)
R['slope_time_nom'] = (b, lo, hi); R['slope_time_k153'] = (b, b - 1.96 * se * k, b + 1.96 * se * k)
for sc, dT in proj.items():
    R[f'amp_k153_{sc}'] = (b * dT, (b - 1.96 * se * k) * dT, (b + 1.96 * se * k) * dT)
# ---------------------------------------------------------- 6. moisture sensitivity within observed range
slope_ef = R['space_ef'][0]
rng_ef = (nz.ef_p90 - nz.ef_p10)
R['ef_range'] = (rng_ef.median(), rng_ef.quantile(.25), rng_ef.quantile(.75))
R['moist_sens'] = (slope_ef * rng_ef.median(), R['space_ef'][1] * rng_ef.median(), R['space_ef'][2] * rng_ef.median())
# ---------------------------------------------------------- 7. warming equivalence
pos = nz[(nz.total > 0) & (nz.trend_tmax_dec > 0.05)].copy()
pos['years_eq'] = pos.total / (pos.trend_tmax_dec / 10)
R['years_eq'] = (pos.years_eq.median(), pos.years_eq.quantile(.25), pos.years_eq.quantile(.75), len(pos))
R['years_eq_zone'] = pos.groupby('zone').years_eq.median().round(0).to_dict()
R['years_eq_neigh'] = 0.61 / (nz.trend_tmax_dec.median() / 10)
R['years_eq_europe'] = float(pos[pos.region == 'Europe'].years_eq.median())
R['share_of_proj'] = {k: 0.38 / v for k, v in proj.items()}
# ---------------------------------------------------------- 8. arid
ar = nz[nz.zone == 'Arid'].copy(); ar['log_ai'] = np.log(ar.ai.clip(0.01))
fa = mreg(ar, ['log_ai']); R['arid_ai'] = (fa.params['log_ai'], *fa.conf_int().loc['log_ai'], fa.pvalues['log_ai'], len(ar))
fa2 = mreg(ar, ['ef_ws']); R['arid_ef'] = (fa2.params['ef_ws'], *fa2.conf_int().loc['ef_ws'], fa2.pvalues['ef_ws'])
R['arid_neg_share'] = float((ar.total < 0).mean()); R['arid_direct_med'] = float(ar.direct.median())
json.dump(R, open('results_new.json', 'w'), indent=1, default=float)
nz.to_csv('analysis_table.csv', index=False)
for k, v in R.items(): print(k, np.round(v, 3) if not isinstance(v, dict) else {a: np.round(b, 3) for a, b in v.items()})
