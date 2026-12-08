"""Revision-4 robustness: (1) box size of the TerraClimate climate descriptors; (2) Lagrangian replication for the 2018 warm season."""
import glob, json, os, pickle, numpy as np, pandas as pd, statsmodels.api as sm
import suhi63_stats as S
ws = json.load(open('warm_months.json'))
d = pd.read_csv('analysis_table.csv'); nz0 = d[d.zone != 'Polar'].copy()


def mreg(df, cols):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / (df.se ** 2 + tau2)
    return sm.WLS(df.total, sm.add_constant(df[cols].astype(float)), weights=w).fit(cov_type='HC1')


def desc_from(tc):
    rows = []
    for c, dd in tc.items():
        m = ws[c]; df = pd.DataFrame({k: v for k, v in dd.items()}); df.index = pd.to_datetime(df.index)
        w = df[df.index.month.isin(m)]; sy = w.index.year - ((w.index.month <= 6) & (12 in m) & (1 in m)).astype(int)
        wy = w.groupby(sy).mean().loc[1991:2020]; ann = df.groupby(df.index.year).sum().loc[1991:2020]
        rows.append(dict(city=c, ef_b=(wy.aet / wy.pet).mean(), tmax_b=wy.tmax.mean(), ai_b=ann.ppt.mean() / ann.pet.mean()))
    return pd.DataFrame(rows)


out = {'box': {}, 'box_tmax_ai': {}, 'box_rho_ef': {}}
for f in ('0.5', '2.0'):
    pth = f'tc_box_{f}.pkl'
    if not os.path.exists(pth):
        continue
    b = desc_from(pickle.load(open(pth, 'rb'))); nz = nz0.merge(b, on='city'); nz['log_ai_b'] = np.log(nz.ai_b.clip(0.01))
    r = mreg(nz, ['ef_b']); out['box'][f] = [r.params['ef_b'], *r.conf_int().loc['ef_b'], len(nz)]
    r2 = mreg(nz, ['tmax_b', 'log_ai_b'])
    out['box_tmax_ai'][f] = [r2.params['tmax_b'], *r2.conf_int().loc['tmax_b'], r2.params['log_ai_b'], *r2.conf_int().loc['log_ai_b']]
    out['box_rho_ef'][f] = float(nz[['ef_b', 'ef_ws']].corr(method='spearman').iloc[0, 1])

fs = sorted(glob.glob('lag2018/*.parquet'))
if fs:
    def city_desc(files):
        df = pd.concat([pd.read_parquet(x) for x in files]); g = df.groupby('city')
        c = pd.DataFrame({'q_arr': g.q_arr.mean(), 'd24': g.d24.median()})
        for v in ('q', 'h'):
            c[f'{v}_landfrac'] = g[f'{v}_land'].mean() / g[f'{v}_attr'].mean()
            c[f'{v}_localfrac'] = g[f'{v}_local'].mean() / g[f'{v}_attr'].mean()
        return c.reset_index(), len(df)
    c18, n18 = city_desc(fs)
    c19 = pd.read_csv('lag_city.csv')
    sub = nz0.merge(c18, on='city')
    sub19 = nz0.merge(c19[['city', 'q_landfrac', 'h_localfrac', 'd24', 'q_arr', 'q_localfrac']], on='city'); sub19 = sub19[sub19.city.isin(sub.city)]
    res = {'n_cities': int(len(sub)), 'n_parcels': int(n18)}
    for k in ('q_landfrac', 'h_localfrac', 'd24', 'q_arr', 'q_localfrac'):
        sd = sub[k].std(); f = mreg(sub.dropna(subset=[k]), [k]); f2 = mreg(sub.dropna(subset=[k]), [k, 'ef_ws'])
        g19 = mreg(sub19.dropna(subset=[k]), [k]); sd19 = sub19[k].std()
        res[f'{k}_sd'] = [f.params[k] * sd, f.conf_int().loc[k][0] * sd, f.conf_int().loc[k][1] * sd, f.pvalues[k]]
        res[f'{k}_sd_ef_p'] = float(f2.pvalues[k])
        res[f'{k}_sd_2019_same_cities'] = [g19.params[k] * sd19, g19.conf_int().loc[k][0] * sd19, g19.conf_int().loc[k][1] * sd19]
        m = sub[['city', k]].merge(c19[['city', k]], on='city', suffixes=('_18', '_19'))
        res[f'{k}_rho_18_19'] = float(m[[f'{k}_18', f'{k}_19']].corr(method='spearman').iloc[0, 1])
    res['zones'] = sub.zone.value_counts().to_dict()
    out['lag2018'] = res
json.dump(out, open('results_r4b.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
