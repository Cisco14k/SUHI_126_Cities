"""Revision 5: lean within-city run (2021-2025 main effect and the four epoch cross-sections only), for the within-city moisture test.
Epoch index k: 0 = 1985-1989, 1 = 1998-2002, 2 = 2012-2016, 3 = 2021-2025. Effects per ten percentage points of
impervious cover (ISA) on heat-island intensity HI (degC)."""
import sys, os, json, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/w126/scripts'); from common import *
import est as E
W0 = E.TERRAIN; WL = E.TERRAIN + E.LOC; NMAX = 15000
OUT = f'{RES}/city_epoch'; os.makedirs(OUT, exist_ok=True); os.makedirs(f'{DATA}/hi', exist_ok=True)


def keep(o, pre):
    return {f'{pre}_{k}': float(v) for k, v in o.items() if np.isscalar(v)}


def run(c):
    s = slug(c); fo = f'{OUT}/{s}.json'
    if os.path.exists(fo): return 'skip'
    t0 = time.time()
    df = pd.read_parquet(f'{DATA}/cells2/{s}.parquet')
    if len(df) > NMAX: df = df.sample(NMAX, random_state=0).sort_values('cell').reset_index(drop=True)
    for k in range(4):
        for v in ['lst', 'ndvi', 'albedo', 'isa', 'tree', 'ndvi20', 'ndvi80', 'mndwi', 'ndbi']:
            if f'{v}{k}' not in df: df[f'{v}{k}'] = np.nan
    R = dict(city=c, n_cells=len(df), epochs_available=int(sum(df[f'lst{k}'].notna().mean() > 0.5 for k in range(4))))
    df['isa_wc'] = df['wc_built']
    for k in range(4):
        if f'lst{k}' not in df or df[f'lst{k}'].isna().mean() > 0.5: df[f'hi{k}'] = np.nan; continue
        col = 'isa_wc' if k == 3 else f'isa{k}'
        df[f'hi{k}'], R[f'lapse{k}'], R[f'nrural{k}'] = E.heat_island(df, k, col)
        R[f'uhi_core{k}'] = float(np.nanmedian(df.loc[df.nb1k_isa >= 0.5, f'hi{k}'])) if (df.nb1k_isa >= 0.5).sum() > 50 else np.nan
    for k in range(4):
        df[f'D{k}'] = df[f'isa{k}'] * 10
    df['Dwc'] = df['isa_wc'] * 10
    folds = E.folds_by_block(df['blk2'].values)
    R['urban_share'] = float((df.nb1k_isa >= 0.5).mean()); R['fringe_share'] = float(((df.nb1k_isa >= 0.1) & (df.nb1k_isa < 0.5)).mean())

    # 1. main cross-section 2021-2025, WorldCover ISA, mediators NDVI, albedo (Landsat) and tree cover (WorldCover)
    m = df[['hi3', 'Dwc', 'ndvi3', 'albedo3', 'wc_tree'] + WL].notna().all(1)
    d = df[m].reset_index(drop=True); fd = folds[m.values]
    o = E.dml(d, 'hi3', 'Dwc', WL, cat=['bin5'], mediators=('ndvi3', 'albedo3', 'wc_tree'), folds=fd)
    R.update(keep(o, 'cs3')); R['cs3_sd_D'] = float(d.Dwc.std())
    # 3. cross-sections of all epochs with back-cast ISA (consistent product)
    for k in range(4):
        mk = df[[f'hi{k}', f'D{k}', f'ndvi{k}', f'albedo{k}', f'tree{k}'] + WL].notna().all(1)
        if mk.sum() < 3000: continue
        dk = df[mk].reset_index(drop=True)
        oo = E.dml(dk, f'hi{k}', f'D{k}', WL, cat=['bin5'], mediators=(f'ndvi{k}', f'albedo{k}'), folds=folds[mk.values])
        R.update({f'bc{k}_theta': oo['theta'], f'bc{k}_se': oo['se'], f'bc{k}_direct': oo['direct'], f'bc{k}_direct_se': oo['direct_se'],
                  f'bc{k}_r2_DW': oo['r2_DW']})

    R['runtime_s'] = round(time.time() - t0, 1)
    json.dump({k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in R.items()}, open(fo, 'w'))
    return R['runtime_s']


if __name__ == '__main__':
    sel = (open(sys.argv[1][1:]).read().split('\n') if sys.argv[1:] and sys.argv[1].startswith('@') else sys.argv[1:]) or list(cities().city)
    for c in sel:
        if not c: continue
        try: print(c, run(c), flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print('FAILED', c, flush=True)
