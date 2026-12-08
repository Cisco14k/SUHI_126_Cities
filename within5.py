"""Revision 5: within-city tests of warming and moisture on the rebuilt city x epoch estimates.
Epoch effects bc{k}_theta/se come from city_epoch.py (same estimator as city_dml.py). Epoch climate is the warm-season
mean of TerraClimate tmax and AET/PET over each epoch (2021 only for 2021-2025, the end of the record), as in summarize2.py.
Models (inverse-variance weights 1/se^2):
  M1 tmax, city fixed effects (replicates the published specification);
  M2 AET/PET, city fixed effects;  M3 AET/PET + tmax, city fixed effects;  M4 = M3 + common epoch effects.
Uncertainty: 2,000 city-cluster bootstrap replicates; in each, every epoch estimate is also redrawn from
N(theta, (1.53 se)^2), the simulation-calibrated error, so that estimation error in the epoch effects is propagated."""
import sys, os, glob, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/w126/scripts'); from common import *
tc = pickle.load(open('tc_city.pkl', 'rb')); ws = json.load(open('warm_months.json'))
pub = pd.read_csv('t1.csv').set_index('city')
rows, own = [], []
for f in glob.glob(f'{RES}/city_epoch/*.json'):
    r = json.load(open(f)); c = r['city']; own.append(dict(city=c, cs3=r.get('cs3_theta'), cs3_se=r.get('cs3_se')))
    df = pd.DataFrame(tc[c]); df.index = pd.to_datetime(df.index); df = df[df.index.month.isin(ws[c])]
    for k, (y0, y1) in enumerate(EPOCHS):
        th, se = r.get(f'bc{k}_theta'), r.get(f'bc{k}_se')
        v = df.loc[str(y0):str(min(y1, 2021))]
        if th is None or se is None or not np.isfinite(th) or not len(v): continue
        rows.append(dict(city=c, k=k, th=th, se=se, tmax=float(v.tmax.mean()), ef=float((v.aet / v.pet).mean())))
Q = pd.DataFrame(rows); O = pd.DataFrame(own).set_index('city')
zone = pub.zone.to_dict(); Q = Q[Q.city.map(zone) != 'Polar']
Q = Q[Q.groupby('city').k.transform('count') >= 2].reset_index(drop=True)


def fit(q, cols, epoch_fe=False, th='th'):
    X = pd.DataFrame({c: q[c] for c in cols})
    if epoch_fe:
        for k in (1, 2, 3): X[f'e{k}'] = (q.k == k).astype(float)
    # within-city (city fixed effects) by weighted demeaning of y and X within city
    w = 1 / q.se.values ** 2; g = q.city.values
    def dm(a):
        s = pd.Series(a * w).groupby(g).transform('sum').values / pd.Series(w).groupby(g).transform('sum').values
        return a - s
    Xd = np.column_stack([dm(X[c].values.astype(float)) for c in X]); yd = dm(q[th].values)
    b = np.linalg.lstsq(Xd * np.sqrt(w)[:, None], yd * np.sqrt(w), rcond=None)[0]
    return b[:len(cols)]


def published_style(q):           # summarize2.py: unweighted demeaning, weighted slope
    tm = q.tmax - q.groupby('city').tmax.transform('mean'); ty = q.th - q.groupby('city').th.transform('mean'); w = 1 / q.se ** 2
    return float((w * tm * ty).sum() / (w * tm ** 2).sum())


rng = np.random.default_rng(0); ucs = Q.city.unique(); G = {c: Q[Q.city == c] for c in ucs}
specs = {'M1_tmax': (['tmax'], False), 'M2_ef': (['ef'], False), 'M3_ef_tmax': (['ef', 'tmax'], False), 'M4_ef_tmax_epochFE': (['ef', 'tmax'], True)}
est = {k: fit(Q, c, e) for k, (c, e) in specs.items()}; boot = {k: [] for k in specs}; boot_pub = []
for _ in range(2000):
    q = pd.concat([G[c].assign(city=f'{c}#{i}') for i, c in enumerate(rng.choice(ucs, len(ucs)))], ignore_index=True)
    q['thp'] = q.th + rng.normal(0, 1, len(q)) * 1.53 * q.se
    for k, (c, e) in specs.items(): boot[k].append(fit(q, c, e, th='thp'))
    boot_pub.append(published_style(q))
out = dict(n_cities=int(Q.city.nunique()), n_city_epochs=int(len(Q)),
           within_sd=dict(ef=float((Q.ef - Q.groupby('city').ef.transform('mean')).std()), tmax=float((Q.tmax - Q.groupby('city').tmax.transform('mean')).std())),
           corr_within=float(np.corrcoef(Q.ef - Q.groupby('city').ef.transform('mean'), Q.tmax - Q.groupby('city').tmax.transform('mean'))[0, 1]),
           published_style_tmax=[published_style(Q), float(np.quantile(boot_pub, .025)), float(np.quantile(boot_pub, .975))])
for k, (c, e) in specs.items():
    B = np.array(boot[k])
    out[k] = {cc: [float(est[k][i]), float(np.quantile(B[:, i], .025)), float(np.quantile(B[:, i], .975))] for i, cc in enumerate(c)}
# validation of the rebuild against the published 2021-2025 city effects
m = O.join(pub[['total']], how='inner').dropna()
out['rebuild_vs_published'] = dict(n=int(len(m)), pearson=float(m[['cs3', 'total']].corr().iloc[0, 1]), median_abs_diff=float((m.cs3 - m.total).abs().median()),
                                   median_rebuilt=float(m.cs3.median()), median_published=float(m.total.median()))
json.dump(out, open('within5_raw.json', 'w'), indent=1)
Q.to_csv('within5_city_epochs.csv', index=False)
print(json.dumps(out, indent=1))
