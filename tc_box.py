"""TerraClimate climate descriptors for city boxes scaled by a factor (box-size sensitivity)."""
import sys, pystac_client, planetary_computer as pc, xarray as xr, pandas as pd, pickle, time, dask
dask.config.set(scheduler='threads', num_workers=8)
f = float(sys.argv[1]); cs = pd.read_csv('cities_geo.csv')
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
a = cat.get_collection("terraclimate").assets['zarr-abfs']
ds = xr.open_dataset(a.href, **a.extra_fields['xarray:open_kwargs'])
dla, dlo = 0.45 * f, 0.55 * f; out = {}; t0 = time.time()
for var in ['tmax', 'ppt', 'pet', 'aet']:
    sel = [ds[var].sel(lat=slice(c.lat + dla, c.lat - dla), lon=slice(c.lon - dlo, c.lon + dlo), time=slice('1991-01-01', '2020-12-31')).mean(['lat', 'lon']) for _, c in cs.iterrows()]
    for (_, c), r in zip(cs.iterrows(), dask.compute(*sel)):
        out.setdefault(c.city, {})[var] = r.to_series()
    print(var, round(time.time() - t0), flush=True)
pickle.dump(out, open(f'tc_box_{f}.pkl', 'wb')); print('done')
