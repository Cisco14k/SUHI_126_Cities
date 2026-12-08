import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, statsmodels.api as sm, os
import suhi63_stats as S
from figstyle import *
setup()
R = json.load(open('results_new.json'))
L = json.load(open('lag_results.json')) if os.path.exists('lag_results.json') else None
d = pd.read_csv('analysis_table.csv'); nz = d[d.zone != 'Polar'].copy()
if os.path.exists('lag_city.csv'):
    nz = nz.merge(pd.read_csv('lag_city.csv'), on='city', how='left')

def wls_line(df, x, xs):
    tau2 = S.dersimonian_laird(df.total, df.se)['tau2']; w = 1 / (df.se ** 2 + tau2)
    f = sm.WLS(df.total, sm.add_constant(df[x]), weights=w).fit(cov_type='HC1')
    pr = f.get_prediction(sm.add_constant(pd.DataFrame({x: xs}), has_constant='add')).summary_frame(alpha=0.05)
    return f, pr

fig = plt.figure(figsize=(W2, 128 * MM))
gs = fig.add_gridspec(2, 3, left=0.145, right=0.985, top=0.95, bottom=0.095, wspace=0.5, hspace=0.62)
# ---------------- a: temperature slopes in space and time
ax = fig.add_subplot(gs[0, 0])
rows = [('Across cities', R['space_tmax'][:3], NPG['navy']),
        ('Across cities | aridity', R['space_tmax_ai'][:3], NPG['navy']),
        ('Across cities | zone', R['space_tmax_zoneFE'][:3], NPG['navy']),
        ('Within cities, 4 epochs', R['slope_time_nom'], NPG['red']),
        ('  calibrated errors', R['slope_time_k153'], NPG['red'])]
for i, (lab, (e, lo, hi), c) in enumerate(rows):
    y = -i
    ax.plot([lo, hi], [y, y], color=c, lw=1.4); ax.plot(e, y, 'o', color=c, ms=4, mfc='white' if 'calibrated' in lab else c)
ax.set_yticks([-i for i in range(len(rows))]); ax.set_yticklabels([r[0] for r in rows])
ax.axvline(0, color=INK2, lw=0.5); ax.set_xlim(-0.06, 0.03); ax.set_ylim(-len(rows) + 0.4, 0.6)
ax.set_xlabel('Change of heat cost per °C of\nwarm-season maximum temperature (°C)')
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_title('Temperature: space and time', fontsize=7, loc='left', pad=3); fig.text(0.005, 0.965, 'a', fontsize=8, fontweight='bold')
# ---------------- b: warm-season AET/PET
ax = fig.add_subplot(gs[0, 1])
for z in ['Tropical', 'Arid', 'Temperate', 'Continental']:
    g = nz[nz.zone == z]
    ax.scatter(g.ef_ws, g.total, s=9, marker=ZONE_MK[z], facecolor=ZONE_COL[z], edgecolor='white', lw=0.3, label=z, zorder=3)
xs = np.linspace(0, 1, 50); f, pr = wls_line(nz, 'ef_ws', xs)
ax.fill_between(xs, pr['mean_ci_lower'], pr['mean_ci_upper'], color=INK, alpha=0.12, lw=0); ax.plot(xs, pr['mean'], color=INK, lw=1)
zero(ax); ax.set_xlim(-0.02, 1.02)
ax.set_xlabel('Warm-season AET/PET ratio'); ax.set_ylabel('Heat cost (°C per 10 pp)')
ax.text(0.03, 0.96, f"slope {R['space_ef'][0]:.2f} °C ({R['space_ef'][1]:.2f}–{R['space_ef'][2]:.2f}) per unit", transform=ax.transAxes, fontsize=6.3, va='top')
ax.legend(loc='lower right', fontsize=6, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25, markerscale=1.2)
ax.set_title('Moisture across cities', fontsize=7, loc='left', pad=3); panel(ax, 'b', x=-0.27)
# ---------------- c, d: Lagrangian
gsb = gs[1, :].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.95)
axc = fig.add_subplot(gs[0, 2]); axd = fig.add_subplot(gsb[0, 0])
if L is not None:
    xk = L['main_x']; xl = 'Land share of attributed\narriving moisture'
    for z in ['Tropical', 'Arid', 'Temperate', 'Continental']:
        g = nz[nz.zone == z]
        axc.scatter(g[xk], g.total, s=9, marker=ZONE_MK[z], facecolor=ZONE_COL[z], edgecolor='white', lw=0.3, zorder=3)
    ok = nz.dropna(subset=[xk]); xs = np.linspace(ok[xk].min(), ok[xk].max(), 50); f, pr = wls_line(ok, xk, xs)
    axc.fill_between(xs, pr['mean_ci_lower'], pr['mean_ci_upper'], color=INK, alpha=0.12, lw=0); axc.plot(xs, pr['mean'], color=INK, lw=1)
    zero(axc); axc.set_xlabel(xl); axc.set_ylabel('Heat cost (°C per 10 pp)')
    b = L['reg'][xk]
    axc.text(0.03, 0.96, (f"per SD {L['reg_sd'][xk][0]:.2f} °C ({L['reg_sd'][xk][1]:.2f} to {L['reg_sd'][xk][2]:.2f})").replace('-', '−'), transform=axc.transAxes, fontsize=6.3, va='top', bbox=dict(fc='white', ec='none', pad=0.5))
    # d: Lagrangian source budget by zone (stacked bars of attributed arrival moisture and heat)
    zs = ['Tropical', 'Arid', 'Temperate', 'Continental']; parts = [('local', '≤50 km', NPG['red']), ('regional', '50–500 km', NPG['salmon']), ('remote', '>500 km', '#BFC8E3')]
    w = 0.36
    for k, (var, lab_v) in enumerate((('q', 'moisture'), ('h', 'heat'))):
        base = np.zeros(4)
        for p, plab, col in parts:
            v = np.array([L['zone_budget'].get(z, {}).get(f'{var}_{p}', 0) for z in zs])
            axd.bar(np.arange(4) + (k - 0.5) * (w + 0.04), v, w, bottom=base, color=col, edgecolor='white', lw=0.4,
                    hatch='///' if var == 'h' else None, label=plab if k == 0 else None)
            base += v
        landv = np.array([L['zone_budget'].get(z, {}).get(f'{var}_landfrac', 0) for z in zs])
        for i in range(4):
            axd.text(i + (k - 0.5) * (w + 0.04), base[i] + 0.012, f"{'q' if var == 'q' else 'θ'}\n{100 * landv[i]:.0f}% land", ha='center', va='bottom', fontsize=5.0, color=INK2)
    axd.set_xticks(range(4)); axd.set_xticklabels([f"{z}\nfetch {L['zone_budget'].get(z, {}).get('d24', 0):.0f} km" for z in zs])
    axd.set_ylabel('Share of arriving moisture (solid)\nand heat (hatched) attributed')
    axd.set_ylim(0, 0.9); axd.legend(loc='upper left', ncol=3, fontsize=6, title='uptake distance from city centre', title_fontsize=6, frameon=False)
axc.set_title('Advected moisture (Lagrangian)', fontsize=7, loc='left', pad=3); panel(axc, 'c', x=-0.3)
axd.set_title('Sources of arriving air, 2019 warm season', fontsize=7, loc='left', pad=3); fig.text(0.005, 0.445, 'd', fontsize=8, fontweight='bold')
# ---------------- e: what could change the heat cost
ax = fig.add_subplot(gsb[0, 1])
W5 = json.load(open('results_r5w.json'))['within']
it = [('Heat cost today\n(pooled)', 0.38, 0.31, 0.44, INK, False),
      ('Warming to 2041–70,\nSSP2-4.5 (extrapolated)', *R['amp_k153_SSP2-4.5 2041-2070'], NPG['red'], False),
      ('Warming to 2071–2100,\nSSP5-8.5 (extrapolated)', *R['amp_k153_SSP5-8.5 2071-2100'], NPG['red'], False),
      ('Moisture range, within-city\nestimate (observed)', *W5['moist_within'], NPG['green'], False),
      ('Moisture range, if as\nbetween cities (rejected)', *R['moist_sens'], NPG['green'], True)]
for i, (lab, e, lo, hi, c, hyp) in enumerate(it):
    y = -i; ax.plot([lo, hi], [y, y], color=c, lw=1.6, ls=(0, (2, 1)) if hyp else '-')
    ax.plot(e, y, 'o', color=c, ms=4, mfc='white' if hyp else c, mew=1.0)
ax.set_yticks([-i for i in range(len(it))]); ax.set_yticklabels([t[0] for t in it], fontsize=6.0)
ax.axvline(0, color=INK2, lw=0.5); ax.set_xlim(-0.25, 0.5); ax.set_ylim(-len(it) + 0.5, 0.5)
ax.set_xlabel('Heat cost or its change (°C per 10 pp)'); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_title('Observed and conditional changes', fontsize=7, loc='left', pad=3); panel(ax, 'e', x=-1.05)
save(fig, 'figures/Fig5_climate.png')
print('saved')
