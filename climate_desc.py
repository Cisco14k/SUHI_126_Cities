import pickle, json, numpy as np, pandas as pd
from scipy import stats
tc = pickle.load(open('tc_city.pkl', 'rb')); ws = json.load(open('warm_months.json'))
EP = {'E1': ('1985', '1989'), 'E2': ('1998', '2002'), 'E3': ('2012', '2016'), 'E4': ('2017', '2021')}
rows = []
for c, d in tc.items():
    m = ws[c]; df = pd.DataFrame({k: v for k, v in d.items()})
    df.index = pd.to_datetime(df.index); w = df[df.index.month.isin(m)]
    # season-year: for wrapped seasons assign Jan-Feb to previous year's season
    sy = w.index.year - ((w.index.month <= 6) & (12 in m) & (1 in m)).astype(int)
    wy = w.groupby(sy).mean(); wy = wy.loc[1985:2021]
    ann = df.groupby(df.index.year).sum(); ann = ann.loc[1991:2020]
    r = dict(city=c, months=','.join(map(str, m)))
    clim = wy.loc[1991:2020]
    r['tmax_ws'] = clim['tmax'].mean(); r['vpd_ws'] = clim['vpd'].mean(); r['soil_ws'] = clim['soil'].mean()
    r['aet_ws'] = clim['aet'].mean(); r['ef_ws'] = (clim['aet'] / clim['pet']).mean()
    r['ai'] = ann['ppt'].mean() / ann['pet'].mean()
    for k, (a, b) in EP.items():
        r[f'tmax_{k}'] = wy.loc[int(a):int(b), 'tmax'].mean()
    ok = wy['tmax'].notna()
    sl = stats.theilslopes(wy['tmax'][ok].values, wy.index[ok].values)
    r['trend_tmax_dec'] = 10 * sl[0]
    efy = (wy['aet'] / wy['pet'])
    r['ef_p10'], r['ef_p90'] = np.nanpercentile(efy, 10), np.nanpercentile(efy, 90)
    r['ef_sd'] = efy.std()
    rows.append(r)
cd = pd.DataFrame(rows)
cd['dT_E4_E1'] = cd.tmax_E4 - cd.tmax_E1; cd['dT_E3_E1'] = cd.tmax_E3 - cd.tmax_E1
cd.to_csv('climate_desc.csv', index=False)
print(cd.describe().T[['mean', '50%', 'min', 'max']].round(3).to_string())
