"""Revision 5: does the cross-city AET/PET association reflect how much vegetation sealing replaces?
Vegetation of unsealed land per city-region, from the rebuilt cell tables (cells with WorldCover built share < 5%):
mean 2021-2025 Landsat NDVI, WorldCover tree share and vegetated (tree + grass/crop/shrub) share.
Each is added to the random-effects meta-regression of the city total effects on warm-season AET/PET."""
import glob, json, numpy as np, pandas as pd, statsmodels.api as sm
import suhi63_stats as S
rows = []
for f in glob.glob('/home/claude/w126/data/cells/*.parquet'):
    d = pd.read_parquet(f, columns=['city', 'wc_built', 'wc_tree', 'wc_grass', 'ndvi3'])
    u = d[d.wc_built < 0.05]
    rows.append(dict(city=d.city.iloc[0], ndvi_unsealed=float(u.ndvi3.mean()), tree_unsealed=float(u.wc_tree.mean()),
                     veg_unsealed=float((u.wc_tree + u.wc_grass).mean()), n_unsealed=len(u)))
V = pd.DataFrame(rows)
d = pd.read_csv('analysis_table.csv').merge(V, on='city'); nz = d[d.zone != 'Polar'].copy()


def mreg(df, cols):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / (df.se ** 2 + tau2)
    return sm.WLS(df.total, sm.add_constant(df[cols].astype(float)), weights=w).fit(cov_type='HC1')


out = {'n': int(len(nz))}
for v in ('ndvi_unsealed', 'tree_unsealed', 'veg_unsealed'):
    sd = nz[v].std(); f1 = mreg(nz, [v]); f2 = mreg(nz, ['ef_ws', v])
    out[v] = dict(alone_per_sd=[f1.params[v] * sd, *(f1.conf_int().loc[v] * sd)], rho_ef=float(nz[[v, 'ef_ws']].corr(method='spearman').iloc[0, 1]),
                  ef_with=[f2.params['ef_ws'], *f2.conf_int().loc['ef_ws']], veg_with_ef_per_sd=[f2.params[v] * sd, *(f2.conf_int().loc[v] * sd)], p_veg=float(f2.pvalues[v]))
V.to_csv('veg_unsealed.csv', index=False)
R = json.load(open('results_r5.json'))
k = 'ndvi_unsealed'; o = out[k]
R['veg'] = dict(all=out, label='mean NDVI of unsealed cells', ef_with_veg=o['ef_with'] + o['veg_with_ef_per_sd'])
json.dump(R, open('results_r5.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
