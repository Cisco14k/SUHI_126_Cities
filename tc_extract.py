import pystac_client, planetary_computer as pc, xarray as xr, numpy as np, pandas as pd, pickle, time, dask
dask.config.set(scheduler='threads', num_workers=16)
cs = pd.read_csv('cities_geo.csv')
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
a = cat.get_collection("terraclimate").assets['zarr-abfs']
ds = xr.open_dataset(a.href, **a.extra_fields['xarray:open_kwargs'])
out = {}; t0 = time.time()
for var in ['tmax', 'ppt', 'pet', 'aet', 'vpd', 'soil']:
    sel = [ds[var].sel(lat=slice(c.lat + 0.45, c.lat - 0.45), lon=slice(c.lon - 0.55, c.lon + 0.55), time=slice('1985-01-01', '2021-12-31')).mean(['lat', 'lon']) for _, c in cs.iterrows()]
    res = dask.compute(*sel)
    for (_, c), r in zip(cs.iterrows(), res):
        out.setdefault(c.city, {})[var] = r.to_series()
    print(var, round(time.time() - t0), flush=True)
pickle.dump(out, open('tc_city.pkl', 'wb')); print('done')
