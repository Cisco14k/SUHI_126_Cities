import glob, json, numpy as np, pandas as pd, statsmodels.api as sm
import meta_stats as S
fs = sorted(glob.glob('lag/*.parquet')); df = pd.concat([pd.read_parquet(f) for f in fs])
g = df.groupby('city')
c = pd.DataFrame({'n_parcels': g.size(), 'd24': g.d24.median(), 'd48': g.d48.median(), 'q_arr': g.q_arr.mean(),
                  'q_attr': g.q_attr.mean(), 'h_attr': g.h_attr.mean()})
for v in ('q', 'h'):
    for p in ('local', 'regional', 'remote', 'land'):
        c[f'{v}_{p}'] = g[f'{v}_{p}'].mean()
    c[f'{v}_landfrac'] = c[f'{v}_land'] / c[f'{v}_attr']
    c[f'{v}_localfrac'] = c[f'{v}_local'] / c[f'{v}_attr']
    c[f'{v}_age'] = g[f'{v}_age'].mean()
c = c.reset_index(); c.to_csv('lag_city.csv', index=False)
d = pd.read_csv('analysis_table.csv').merge(c, on='city'); nz = d[d.zone != 'Polar'].copy()
def mreg(df, cols):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / (df.se ** 2 + tau2)
    return sm.WLS(df.total, sm.add_constant(df[cols].astype(float)), weights=w).fit(cov_type='HC1')
# standardized per 1 SD of the descriptor for comparability
desc = {'q_landfrac': 'land share of attributed arriving moisture', 'h_localfrac': 'local (≤50 km) share of attributed heat',
        'd24': '24-h upwind fetch (km)', 'q_arr': 'arriving specific humidity (g kg-1)', 'q_localfrac': 'local share of attributed moisture'}
reg, reg_ef, reg_sd = {}, {}, {}
for k in desc:
    ok = nz.dropna(subset=[k, 'ef_ws'])
    f = mreg(ok, [k]); reg[k] = [f.params[k], *f.conf_int().loc[k], f.pvalues[k], len(ok)]
    f2 = mreg(ok, [k, 'ef_ws']); reg_ef[k] = [f2.params[k], *f2.conf_int().loc[k], f2.pvalues[k], f2.params['ef_ws'], *f2.conf_int().loc['ef_ws']]
    sd = ok[k].std(); reg_sd[k] = [f.params[k] * sd, f.conf_int().loc[k][0] * sd, f.conf_int().loc[k][1] * sd, sd]
zb = {}
for z, gz in nz.groupby('zone'):
    zb[z] = {col: float(gz[col].median()) for col in ['d24', 'q_arr', 'q_local', 'q_regional', 'q_remote', 'q_landfrac', 'h_local', 'h_regional', 'h_remote', 'h_landfrac', 'q_attr', 'h_attr', 'h_localfrac', 'q_localfrac']}
    zb[z]['n'] = int(len(gz))
allm = {col: float(nz[col].median()) for col in ['d24', 'q_arr', 'q_attr', 'h_attr', 'q_landfrac', 'h_localfrac', 'q_localfrac', 'n_parcels', 'q_age', 'h_age']}
# does the Lagrangian descriptor relate to evaporative fraction (mechanistic link)?
rho = {k: float(nz[[k, 'ef_ws']].corr(method='spearman').iloc[0, 1]) for k in desc}
out = dict(n_cities=int(len(c)), main_x='q_landfrac', main_xlabel='Land share of attributed arriving moisture',
           desc=desc, reg=reg, reg_ef=reg_ef, reg_sd=reg_sd, zone_budget=zb, all=allm, rho_ef=rho, n_parcels_total=int(len(df)))
json.dump(out, open('lag_results.json', 'w'), indent=1, default=float)
print(len(c), 'cities', len(df), 'parcels')
for k in desc: print(k, np.round(reg[k], 3), '| +EF', np.round(reg_ef[k], 3), '| per SD', np.round(reg_sd[k], 3), 'rho_ef', round(rho[k], 2))
print(json.dumps(allm, indent=0)[:400])
