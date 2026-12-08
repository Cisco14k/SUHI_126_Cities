# Revision analyses: climate controls and Lagrangian sources of the heat cost of sealing

These scripts add the analyses of the Nature Climate Change revision (Fig. 5, Extended Data Fig. 10,
Supplementary Notes 4–5 and Supplementary Tables 18–20) to https://github.com/Cisco14k/SUHI_126_Cities.
They start from the city-level total effects of Supplementary Table 1 and use only public data.

| Order | Script | Does | Output |
|---|---|---|---|
| 1 | `parse_t1.py` | reads the 126 city effects and 95% CIs from Supplementary Table 1 (text export of the SI) | `t1.csv` |
| 2 | `geocode.py` | matches city-regions to Natural Earth populated places (coordinates, POP_MAX) | `cities_geo.csv` |
| 3 | `tc_extract.py` | TerraClimate monthly tmax, ppt, pet, aet, vpd, soil 1985–2021 per city box (Planetary Computer) | `tc_city.pkl` |
| 4 | `climate_desc.py` | warm season, evaporative fraction, aridity index, epoch warming, trends, interannual EF range | `climate_desc.csv` |
| 5 | `analyses.py` | calibrated pooling, population weighting, climate in space and time, bounds, moisture sensitivity, warming equivalence, arid tests | `results_new.json`, `analysis_table.csv` |
| 6 | `lagrangian.py CITY ...` | 2-D ERA5 back-trajectories (100-m winds, 48 h, 2019 warm season) with WaterSip heat and moisture attribution | `lag/<city>.parquet` |
| 7 | `lag_aggregate.py` | city Lagrangian descriptors and their meta-regression on the heat cost | `lag_city.csv`, `lag_results.json` |
| 8 | `analyses_r4.py` | revision 4: epoch-mean AET/PET within cities, approximate power of a within-city moisture test, Lagrangian minimum detectable effects | `results_r4.json`, `epoch_moisture.csv` |
| 9 | `tc_box.py 0.5`, `tc_box.py 2.0`; `LAG_YEAR=2018 LAG_DIR=lag2018 python lagrangian.py ...`; `analyses_r4b.py` | revision 4: climate-box sensitivity and the 2018 Lagrangian replication | `results_r4b.json` |
| 10 | repository pipeline (`static126.py`, `landsat126.py`, `cells.py`, `backcast.py`) then `city_epoch.py` | revision 5: rebuild of the city × epoch effects from public data (GlobPOP omitted; unused by any estimand) | `rebuilt_city_epoch_effects.csv` |
| 11 | `within5.py` | revision 5: within-city models of the epoch effects on AET/PET and temperature, city-cluster bootstrap with calibrated redraws; rebuild validation | `within5_raw.json`, `results_r5w.json` |
| 12 | `analyses_r5.py`, `veg5.py` | revision 5: all candidate descriptors (Holm), zone robustness, vegetation of unsealed land | `results_r5.json`, `veg_unsealed.csv` |
| 13 | `fig5_climate.py`, `edfig10.py` | Fig. 5 and Extended Data Fig. 10 (NPG palette, `figstyle.py`) | `figures/` |

Requirements: Python ≥3.10, numpy, pandas, scipy, statsmodels, xarray, zarr, adlfs, dask, pystac-client,
planetary-computer, matplotlib, pyarrow. The ERA5 (`era5-pds`) and TerraClimate collections of the Microsoft Planetary
Computer are read anonymously; ERA5 there ends in December 2020.

The Lagrangian model is a simplified, two-dimensional diagnostic (no vertical motion, boundary-layer depth or
precipitation). The land share of attributed moisture was specified in advance as its primary descriptor.
Run it with about 1.5 GB memory per worker; one city-season takes 1–3 minutes.
