import json, numpy as np, matplotlib.pyplot as plt
from figstyle import *
setup()
R = json.load(open('results_new.json'))
pw = R['popw_All']
# (group, label, est, lo, hi, n, note)
E = [
 ('Main estimate', 'Main adjustment set (WorldCover 2021–2025)', 0.38, 0.31, 0.44, 126),
 ('Main estimate', 'Standard errors × simulation factor 1.53', 0.38, 0.31, 0.44, 126),
 ('Main estimate', 'Population-weighted (new)', round(pw[0], 2), round(pw[1], 2), round(pw[2], 2), 126),
 ('Adjustment and sample', 'Terrain only (no location bins)', 0.41, 0.33, 0.49, 126),
 ('Adjustment and sample', '2-km location bins', 0.44, 0.36, 0.53, 126),
 ('Adjustment and sample', 'Inner half of radius', 0.36, 0.30, 0.43, 125),
 ('Adjustment and sample', 'Without 11 purposive/replaced cities', 0.37, 0.30, 0.44, 115),
 ('Lagged outcome and bounds', 'Unsealed cells + 1985–1989 heat island', 0.33, 0.25, 0.41, 106),
 ('Lagged outcome and bounds', 'All cells + 1985–1989 heat island', 0.26, 0.20, 0.33, 109),
 ('Lagged outcome and bounds', 'Bias bound (confounder = location bins)', 0.16, 0.10, 0.23, 126),
 ('Change over time', 'First difference 1985–2025', 0.29, 0.21, 0.36, 109),
 ('Change over time', 'First difference 1998–2025', 0.26, 0.20, 0.32, 125),
 ('Change over time', 'Concordant dating, net of pre-period', 0.27, 0.14, 0.39, 73),
 ('Change over time', 'Back-cast dating A, net of pre-period', 0.24, 0.14, 0.34, 103),
 ('Change over time', 'CCI-dosed dating, net (per 10 pp CCI)', 0.13, 0.07, 0.19, 73),
 ('Land stratum', 'Urban cores', 0.22, 0.17, 0.28, 63),
 ('Land stratum', 'Fringes', 0.31, 0.25, 0.36, 104),
 ('Land stratum', 'Rural land', 0.43, 0.35, 0.50, 101),
 ('Neighbourhood', 'Own cell (joint)', 0.24, 0.19, 0.28, 126),
 ('Neighbourhood', '1-km neighbourhood (joint)', 0.37, 0.30, 0.44, 126),
 ('Neighbourhood', 'Own + neighbourhood (sum)', 0.61, None, None, 126),
 ('Europe', 'European total effect', 0.56, 0.46, 0.67, 18),
 ('Europe', 'European + 1985–1989 heat island', 0.38, 0.31, 0.46, 18),
]
GC = {'Main estimate': INK, 'Adjustment and sample': NPG['navy'], 'Lagged outcome and bounds': NPG['red'], 'Change over time': NPG['green'],
      'Land stratum': NPG['brown'], 'Neighbourhood': NPG['purple'], 'Europe': NPG['cyan']}
fig, ax = plt.subplots(figsize=(W2, 118 * MM))
y = 0; ys = []; prev = None; ylab = []
for g, lab, e, lo, hi, n in E:
    if g != prev:
        if prev is not None: y -= 0.6
        ax.text(-0.012, y, g, fontsize=7, fontweight='bold', color=GC[g], va='center', ha='right', transform=ax.get_yaxis_transform())
        y -= 1; prev = g
    c = GC[g]
    if lo is not None: ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle='butt')
    ax.plot(e, y, 'o' if lo is not None else 'D', color=c, ms=4, mfc=c if lo is not None else 'white', mew=1)
    ax.text(1.005, y, f'{e:.2f}' + (f' ({lo:.2f}–{hi:.2f})' if lo is not None else '') + f'   n={n}', transform=ax.get_yaxis_transform(), fontsize=6.3, va='center', color=INK2)
    ys.append(y); ylab.append(lab); y -= 1
ax.set_yticks(ys); ax.set_yticklabels(ylab, fontsize=6.5)
ax.axvspan(0.16, 0.38, color=FILL, zorder=0, lw=0)
ax.axvline(0.38, color=INK2, lw=0.6, ls='--', zorder=0); ax.axvline(0, color=INK2, lw=0.5, zorder=0)
ax.set_xlim(-0.02, 0.72); ax.set_ylim(y + 0.3, 0.7)
ax.set_xlabel('Effect of ten percentage points more impervious cover on daytime heat-island intensity (°C)')
ax.text(0.165, 0.45, 'plausible range of the average effect', ha='left', va='bottom', fontsize=6.3, color=INK2)
for s in ('left',): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.subplots_adjust(left=0.34, right=0.80, top=0.97, bottom=0.08)
save(fig, 'figures/EDFig10_summary.png')
