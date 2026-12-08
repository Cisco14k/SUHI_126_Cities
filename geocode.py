import json, unicodedata, numpy as np, pandas as pd
norm = lambda s: unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace('-', ' ').replace("'", '').strip()
ALIAS = {'Copenhagen': 'København', 'Kyiv': 'Kiev', 'Washington DC': 'Washington, D.C.', 'Mount Hagen': 'Mt.  Hagen'}
g = json.load(open('ne_10m_populated_places_simple.geojson'))
pp = pd.DataFrame([f['properties'] for f in g['features']])
pp['n'] = pp['nameascii'].map(norm); pp['nn'] = pp['name'].map(norm)
c = pd.read_csv('t1.csv'); out = []
for _, r in c.iterrows():
    nm = r.city.split(' (')[0]; key = norm(ALIAS.get(nm, nm))
    m = pp[(pp.n == key) | (pp.nn == key)]
    if len(m) > 1:
        mc = m[m.adm0name.map(norm).str.contains(norm(r.country)[:5], regex=False) | m.sov0name.map(norm).str.contains(norm(r.country)[:5], regex=False)]
        m = mc if len(mc) else m
        m = m.sort_values('pop_max', ascending=False)
    if not len(m):
        out.append(dict(city=r.city)); print('MISSING', r.city); continue
    x = m.iloc[0]
    out.append(dict(city=r.city, lat=float(x.latitude), lon=float(x.longitude), pop=float(x.pop_max), ne_country=x.adm0name))
g = pd.DataFrame(out); d = c.merge(g, on='city')
bad = d[d.country.map(norm).str[:4] != d.ne_country.fillna('').map(norm).str[:4]][['city', 'country', 'ne_country', 'lat', 'lon']]
print(bad.to_string()); d.to_csv('cities_geo.csv', index=False); print(d.lat.notna().sum())
