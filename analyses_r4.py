"""Revision-4 analyses: epoch-level moisture within cities, power of the within-city tests,
Lagrangian minimum detectable effects, study-area counts."""
import pickle, json, numpy as np, pandas as pd
tc = pickle.load(open('tc_city.pkl', 'rb')); ws = json.load(open('warm_months.json'))
d = pd.read_csv('cities_geo.csv').merge(pd.read_csv('climate_desc.csv'), on='city')
R0 = json.load(open('results_new.json')); L = json.load(open('lag_results.json'))
EP = {'E1': (1985, 1989), 'E2': (1998, 2002), 'E3': (2012, 2016), 'E4': (2017, 2021)}
rows = []
for c, dd in tc.items():
    m = ws[c]; df = pd.DataFrame({k: v for k, v in dd.items()}); df.index = pd.to_datetime(df.index)
    w = df[df.index.month.isin(m)]
    sy = w.index.year - ((w.index.month <= 6) & (12 in m) & (1 in m)).astype(int)
    wy = w.groupby(sy).mean(); wy['ef'] = wy.aet / wy.pet
    r = dict(city=c)
    for k, (a, b) in EP.items():
        r[f'ef_{k}'] = wy.loc[a:b, 'ef'].mean(); r[f'T_{k}'] = wy.loc[a:b, 'tmax'].mean()
    rows.append(r)
e = pd.DataFrame(rows).merge(d[['city', 'zone']], on='city'); e = e[e.zone != 'Polar']
efc = e[[f'ef_{k}' for k in EP]].values; Tc = e[[f'T_{k}' for k in EP]].values
e['dEF'] = e.ef_E4 - e.ef_E1; e['dT'] = e.T_E4 - e.T_E1
efw = efc - efc.mean(1, keepdims=True); Tw = Tc - Tc.mean(1, keepdims=True)       # within-city deviations
sdEF, sdT = efw.std(), Tw.std()
R = {}
R['epoch_dEF'] = (e.dEF.median(), e.dEF.quantile(.25), e.dEF.quantile(.75), float((e.dEF.abs()).median()))
R['epoch_within_sd'] = dict(ef=float(sdEF), tmax=float(sdT))
R['corr_within_ef_T'] = float(np.corrcoef(efw.ravel(), Tw.ravel())[0, 1])
slope_ef = R0['space_ef'][0]
R['implied_dcost_epochs'] = float(slope_ef * e.dEF.abs().median())        # if the cross-city slope held within cities
se_T = (0.000 - (-0.042)) / (2 * 1.96) * 1.53                              # calibrated SE of the within-city temperature slope
se_EF = se_T * sdT / sdEF                                                   # same design, regressor rescaled
R['within_ef_mde'] = dict(se_T_cal=se_T, se_EF_approx=se_EF, mde80=2.8 * se_EF, cross_city_slope=slope_ef)
# Lagrangian minimum detectable effects per SD (80% power, alpha 0.05)
mde = {}
for k, v in L['reg_sd'].items():
    se = (v[2] - v[1]) / 3.92; mde[k] = 2.8 * se
R['lag_mde_sd'] = mde
R['ef_per_sd'] = float(slope_ef * d[d.zone != 'Polar'].ef_ws.std())
R['q_arr_with_ef'] = dict(per_gkg=L['reg_ef']['q_arr'][:4], per_sd=L['reg_ef']['q_arr'][0] * L['reg_sd']['q_arr'][3])
R['zones'] = d.zone.value_counts().to_dict(); R['regions'] = d.region.value_counts().to_dict()
json.dump(R, open('results_r4.json', 'w'), indent=1, default=float)
e.to_csv('epoch_moisture.csv', index=False)
print(json.dumps(R, indent=1, default=float))
