"""
Simplified Lagrangian heat-and-moisture source diagnostic for the 126 city-regions.

This is NOT FLEXPART. It is a two-dimensional kinematic back-trajectory model driven by hourly ERA5
100-m winds (a proxy for daytime mixed-layer flow), with moisture (2-m specific humidity from dew point
and surface pressure) and heat (2-m potential temperature) attributed along each trajectory with the
WaterSip scheme of Sodemann et al. (2008): increases are uptakes at the parcel's position; later
decreases discount all earlier uptakes in proportion. Vertical motion, boundary-layer depth and
precipitation are not resolved, so results describe the near-surface advective regime of each city
rather than a full 3-D source attribution.

Per city: parcels are released daily at the hour nearest 10:00 local solar time (the Landsat overpass)
from the centre and eight points 0.2 deg around it, on every day of the city's three warmest months
(TerraClimate 1991-2020) in 2018-2020, and traced back 48 h with an Euler-Heun scheme (dt = 1 h).
"""
import sys, time, pickle, json, os
import numpy as np, pandas as pd, xarray as xr
import pystac_client, planetary_computer as pc

R = 6371e3
OFF = [(0, 0)] + [(dy, dx) for dy in (-0.2, 0, 0.2) for dx in (-0.2, 0, 0.2) if (dy, dx) != (0, 0)]
BACK_H = 48
BOX_LAT, BOX_LON = 11.0, 16.0
VARS = ["eastward_wind_at_100_metres", "northward_wind_at_100_metres", "air_temperature_at_2_metres",
        "dew_point_temperature_at_2_metres", "surface_air_pressure"]

_cat = None
def catalog():
    global _cat
    if _cat is None:
        _cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    return _cat


def read_box(asset, lat0, lon0):
    """Hourly field for one month in a box around (lat0, lon0 in 0-360), wrapping across 0/360."""
    ds = xr.open_dataset(asset.href, **asset.extra_fields["xarray:open_kwargs"])
    v = ds[list(ds.data_vars)[0]]
    la = v.sel(lat=slice(min(89.75, lat0 + BOX_LAT), max(-89.75, lat0 - BOX_LAT)))
    lo1, lo2 = lon0 - BOX_LON, lon0 + BOX_LON
    if lo1 < 0:
        a = la.sel(lon=slice(lo1 + 360, 359.75)); a = a.assign_coords(lon=a.lon - 360)
        out = xr.concat([a, la.sel(lon=slice(0, lo2))], "lon")
    elif lo2 >= 360:
        b = la.sel(lon=slice(0, lo2 - 360)); b = b.assign_coords(lon=b.lon + 360)
        out = xr.concat([la.sel(lon=slice(lo1, 359.75)), b], "lon")
    else:
        out = la.sel(lon=slice(lo1, lo2))
    return out.load()


def month_fields(year, month, lat0, lon0):
    it = next(catalog().search(collections=["era5-pds"], datetime=f"{year}-{month:02d}", query={"era5:kind": {"eq": "an"}}).items())
    F = {k: read_box(it.assets[k], lat0, lon0).astype("float32") for k in VARS}
    return F, it


def bilinear(field, lats, lons, la, lo):
    """field[lat, lon] on descending lats, ascending lons; vectorized bilinear; NaN outside."""
    fi = (lats[0] - la) / (lats[0] - lats[1]); fj = (lo - lons[0]) / (lons[1] - lons[0])
    i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int)
    ok = (i0 >= 0) & (j0 >= 0) & (i0 < len(lats) - 1) & (j0 < len(lons) - 1)
    i0c, j0c = np.clip(i0, 0, len(lats) - 2), np.clip(j0, 0, len(lons) - 2)
    di, dj = fi - i0c, fj - j0c
    f = (field[i0c, j0c] * (1 - di) * (1 - dj) + field[i0c + 1, j0c] * di * (1 - dj)
         + field[i0c, j0c + 1] * (1 - di) * dj + field[i0c + 1, j0c + 1] * di * dj)
    return np.where(ok, f, np.nan)


def spec_hum(td, p):
    tdc = td - 273.15; e = 6.112 * np.exp(17.67 * tdc / (tdc + 243.5)); ph = p / 100.0
    return 0.622 * e / (ph - 0.378 * e)


def watersip(series, x, thresh):
    """series: values from oldest (index 0) to arrival (index -1). Returns list of (step, fraction of arrival value)."""
    up = []   # [step, amount]
    for k in range(1, len(series)):
        d = series[k] - series[k - 1]
        if not np.isfinite(d):
            continue
        if d > thresh:
            up.append([k, d])
        elif d < 0 and series[k - 1] > 0 and up:
            f = series[k] / series[k - 1]
            for u in up:
                u[1] *= f
    fin = series[-1]
    return [(k, a / fin) for k, a in up] if fin and np.isfinite(fin) and fin > 0 else []


def gc_dist(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2); dl = np.radians(lo2 - lo1)
    return R * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


def run_city(name, lat0, lon0, months, years=(2019,)):
    lon0 = lon0 % 360
    utc_hour = int(round((10.0 - lon0 / 15.0) % 24)) if lon0 <= 180 else int(round((10.0 - (lon0 - 360) / 15.0) % 24))
    rec = []
    mlist = sorted(int(m) for m in months)
    wrap = (12 in mlist and 1 in mlist)
    for y in years:
        season = sorted([(y if (not wrap or m >= 7) else y + 1, m) for m in mlist])
        fy, fm = season[0]
        prev = (fy if fm > 1 else fy - 1, fm - 1 if fm > 1 else 12)
        need = [prev] + season
        arrs = {k: [] for k in VARS}; tl = []
        for (yy, mm) in need:
            f, it_last = month_fields(yy, mm, lat0, lon0)
            for k in VARS:
                arrs[k].append(f[k].values.astype("float32"))
            tl.append(f[VARS[0]].time.values); lats = f[VARS[0]].lat.values; lons = f[VARS[0]].lon.values
            del f
        times = np.concatenate(tl)
        U, V, T, TD, P = (np.concatenate(arrs[k]) for k in VARS)
        del arrs
        tindex = {pd.Timestamp(t): i for i, t in enumerate(times)}
        days = [d for (yy, mm) in season for d in pd.date_range(f"{yy}-{mm:02d}-01", periods=pd.Period(f"{yy}-{mm:02d}").days_in_month, freq="D")]
        if "land" not in dir():
            sst = xr.open_dataset(it_last.assets["sea_surface_temperature"].href, **it_last.assets["sea_surface_temperature"].extra_fields["xarray:open_kwargs"])
            sv = sst[list(sst.data_vars)[0]].isel(time=0)
            sv = sv.assign_coords(lon=sv.lon)
            land_da = xr.concat([sv.assign_coords(lon=sv.lon - 360), sv, sv.assign_coords(lon=sv.lon + 360)], "lon").sel(lat=lats, lon=lons)
            land = ~np.isfinite(land_da.values)
        tindex = {pd.Timestamp(t): i for i, t in enumerate(times)}
        days = [d for (yy, mm) in season for d in pd.date_range(f"{yy}-{mm:02d}-01", periods=pd.Period(f"{yy}-{mm:02d}").days_in_month, freq="D")]
        for d in days:
            t_rel = pd.Timestamp(d) + pd.Timedelta(hours=utc_hour)
            if t_rel not in tindex or tindex[t_rel] < BACK_H:
                continue
            n0 = tindex[t_rel]
            la = np.array([lat0 + o[0] for o in OFF]); lo = np.array([lon0 + o[1] for o in OFF])
            path_la, path_lo = [la.copy()], [lo.copy()]
            for h in range(BACK_H):
                n = n0 - h
                u1 = bilinear(U[n], lats, lons, la, lo); v1 = bilinear(V[n], lats, lons, la, lo)
                la_p = la - v1 * 3600 / 111320.0; lo_p = lo - u1 * 3600 / (111320.0 * np.cos(np.radians(la)))
                u2 = bilinear(U[n - 1], lats, lons, la_p, lo_p); v2 = bilinear(V[n - 1], lats, lons, la_p, lo_p)
                la = la - 0.5 * (v1 + v2) * 3600 / 111320.0
                lo = lo - 0.5 * (u1 + u2) * 3600 / (111320.0 * np.cos(np.radians(la)))
                path_la.append(la.copy()); path_lo.append(lo.copy())
            PL, PO = np.array(path_la)[::-1], np.array(path_lo)[::-1]          # oldest first
            idx = [n0 - BACK_H + k for k in range(BACK_H + 1)]
            q = np.array([bilinear(spec_hum(TD[i], P[i]), lats, lons, PL[k], PO[k]) for k, i in enumerate(idx)])
            th = np.array([bilinear(T[i] * (100000.0 / P[i]) ** 0.2857, lats, lons, PL[k], PO[k]) for k, i in enumerate(idx)])
            lnd = np.array([bilinear(land.astype(float), lats, lons, PL[k], PO[k]) for k in range(BACK_H + 1)]) > 0.5
            dist = gc_dist(lat0, lon0, PL, PO) / 1000.0
            for j in range(len(OFF)):
                if not np.all(np.isfinite(q[:, j])):
                    continue
                r = dict(city=name, t=t_rel, j=j, q_arr=q[-1, j] * 1000, th_arr=th[-1, j], d24=dist[BACK_H - 24, j], d48=dist[0, j])
                for lab, ser, thr in (("q", q[:, j], 2.5e-5), ("h", th[:, j] - 250.0, 0.05)):
                    ups = watersip(ser, None, thr)
                    tot = sum(f for _, f in ups)
                    r[f"{lab}_attr"] = tot
                    r[f"{lab}_land"] = sum(f for k, f in ups if lnd[k, j])
                    r[f"{lab}_local"] = sum(f for k, f in ups if dist[k, j] <= 50)
                    r[f"{lab}_regional"] = sum(f for k, f in ups if 50 < dist[k, j] <= 500)
                    r[f"{lab}_remote"] = sum(f for k, f in ups if dist[k, j] > 500)
                    r[f"{lab}_age"] = (sum(f * (BACK_H - k) for k, f in ups) / tot) if tot > 0 else np.nan
                rec.append(r)
        del U, V, T, TD, P
    return pd.DataFrame(rec)


if __name__ == "__main__":
    cs = pd.read_csv("cities_geo.csv").set_index("city")
    ws = json.load(open("warm_months.json"))
    names = sys.argv[1:]
    for nm in names:
        YEAR = int(os.environ.get("LAG_YEAR", "2019")); ODIR = os.environ.get("LAG_DIR", "lag")
        out = f"{ODIR}/{nm.replace(' ', '_').replace('/', '_')}.parquet"
        if os.path.exists(out):
            continue
        t0 = time.time()
        try:
            df = run_city(nm, cs.loc[nm, "lat"], cs.loc[nm, "lon"], ws[nm], years=(YEAR,))
            df.to_parquet(out); print(nm, len(df), round(time.time() - t0), flush=True)
        except Exception as e:
            print("FAIL", nm, repr(e)[:200], flush=True)
