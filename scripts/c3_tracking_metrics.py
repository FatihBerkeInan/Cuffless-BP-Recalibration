"""C3 (post hoc): standard trending / change-test metrics (ISO 81060-3 Type-T spirit, FDA 2026 draft Static/Stability/Change,
Mukkamala change-vs-change, Critchley four-quadrant + polar). Primary setup: calibration [-15,-1] min, evaluation [+1,+15] min.
Uses C2 cross-fitted predictions (results/c2/post_bins_predictions.parquet). Retrospective, arterial-initialised:
NOT a conformant ISO 81060-3 investigation; acceptance limits shown for comparison only.
"""
import numpy as np, pandas as pd, matplotlib, os
from scipy import stats
matplotlib.use('Agg'); import matplotlib.pyplot as plt

OUT = 'results/c3'; os.makedirs(OUT, exist_ok=True)
P = pd.read_parquet('results/c2/post_bins_predictions.parquet')
P['d_ref'] = P.sbp - P.cal
EST = {'m2': 'M2', 'm1': 'M1', 'm2_slope': 'M2 + event correction', 'ea_curve': 'Event-aware baseline (no PPG)', 'cf': 'Carry-forward'}
GROUPS = [('insufflated', P.group != 'open'), ('open', P.group == 'open'), ('robotic', P.group == 'robotic')]
EZ = 5.0
lines = ['Acceptance for comparison: mean <= +/-5 mmHg and SD < 8 mmHg (ISO 81060-2 criterion 1; FDA 2026 draft change test).']
rows = []
for gname, gsel in GROUPS:
    G = P[gsel]
    sds = G.groupby('caseid').d_ref.apply(lambda s: np.sqrt((s ** 2).mean()))
    lines.append(f'\n=== {gname}: {G.caseid.nunique()} cases; SDS (RMS SBP change from calibration) median {sds.median():.1f} mmHg; '
                 f'cases reaching >= +15 mmHg: {(G.groupby("caseid").d_ref.max() >= 15).mean():.0%}, <= -15: {(G.groupby("caseid").d_ref.min() <= -15).mean():.0%}')
    for k, name in EST.items():
        e = G[k] - G.sbp; dest = G[k] - G.cal; v = e.notna()
        r = dict(group=gname, estimator=name)
        for test, m in [('stability |d|<15', G.d_ref.abs() < 15), ('change d>=+15', G.d_ref >= 15), ('change d<=-15', G.d_ref <= -15)]:
            mm = m & v
            if mm.sum() < 20: continue
            pc = e[mm].groupby(G.caseid[mm]).mean()
            r[f'{test} bins'] = int(mm.sum()); r[f'{test} n_cases'] = len(pc)
            r[f'{test} bin ME+/-SD'] = f'{e[mm].mean():+.1f} +/- {e[mm].std():.1f}'
            r[f'{test} case ME+/-SD'] = f'{pc.mean():+.1f} +/- {pc.std():.1f}'
            r[f'{test} pass'] = bool(abs(e[mm].mean()) <= 5 and e[mm].std() < 8)
        # change vs change (case means and bins)
        cm = pd.DataFrame(dict(dr=G.d_ref, de=dest, c=G.caseid))[v].groupby('c').mean()
        sl = stats.linregress(cm.dr, cm.de)
        r['slope case-means'] = f'{sl.slope:.2f} [{sl.slope-1.96*sl.stderr:.2f},{sl.slope+1.96*sl.stderr:.2f}] r={sl.rvalue:.2f}'
        # four-quadrant concordance & polar (bins, change from calibration)
        q = (G.d_ref.abs() >= EZ) & (dest.abs() >= EZ) & v
        r['concordance %'] = round(100 * (np.sign(G.d_ref[q]) == np.sign(dest[q])).mean(), 1)
        rad = np.hypot(G.d_ref, dest) / np.sqrt(2); ang = np.degrees(np.arctan2(dest, G.d_ref)) - 45
        pm = (rad >= EZ) & v & (G.d_ref + dest > 0) | ((rad >= EZ) & v & (G.d_ref + dest <= 0))
        ang = ang.where(ang > -180, ang + 360).where(ang <= 180, ang - 360)
        ang = np.where(np.abs(ang) > 90, ang - np.sign(ang) * 180, ang)      # fold quadrant 3 onto 1 (Critchley)
        a = pd.Series(ang)[pm.values]
        r['polar angular bias'] = f'{a.mean():+.1f} deg'; r['polar 95% radial LoA'] = f'{a.quantile(.025):+.0f} to {a.quantile(.975):+.0f} deg'
        mae_case = e.abs().groupby(G.caseid).mean(); cf_case = (G.cf - G.sbp).abs().groupby(G.caseid).mean()
        r['MASE vs carry-forward (median)'] = round((mae_case / cf_case).median(), 2)
        rows.append(r)
        lines.append(f'{name:30s} | stability {r.get("stability |d|<15 bin ME+/-SD","-")} | change+ {r.get("change d>=+15 bin ME+/-SD","-")} '
                     f'(cases {r.get("change d>=+15 case ME+/-SD","-")}) | change- {r.get("change d<=-15 bin ME+/-SD","-")} | '
                     f'slope {r["slope case-means"]} | concordance {r["concordance %"]}% | polar {r["polar angular bias"]} ({r["polar 95% radial LoA"]}) | MASE {r["MASE vs carry-forward (median)"]}')
pd.DataFrame(rows).to_csv(f'{OUT}/tracking_metrics.csv', index=False)
txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)

# Figure: change vs change, case means, M2, insufflated vs open
REF, EST_C, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1a1a19', '#6b6a63', '#e4e3dc'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED})
fig, ax = plt.subplots(1, 2, figsize=(6.85, 3.2), sharex=True, sharey=True)
for a, (gname, gsel), col in zip(ax, GROUPS[:2], [REF, EST_C]):
    G = P[gsel]; cm = pd.DataFrame(dict(dr=G.d_ref, de=G.m2 - G.cal, c=G.caseid)).dropna().groupby('c').mean()
    a.scatter(cm.dr, cm.de, s=6, color=col, alpha=.45, lw=0, marker='o' if col == REF else '^')
    lim = [-40, 70]; a.plot(lim, lim, color=MUTED, lw=1, ls='--')
    sl = stats.linregress(cm.dr, cm.de); xx = np.array(lim); a.plot(xx, sl.intercept + sl.slope * xx, color=INK, lw=1.5)
    a.axhline(0, color=GRID, lw=.8, zorder=0); a.axvline(0, color=GRID, lw=.8, zorder=0)
    a.set_xlim(lim); a.set_ylim(lim); a.set_title(f'{gname.capitalize()} (n={len(cm)}): slope {sl.slope:.2f}', fontsize=8, loc='left', color=INK)
    a.set_xlabel('Arterial SBP change from calibration (mmHg)')
ax[0].set_ylabel('M2 SBP change from calibration (mmHg)')
ax[0].text(45, 52, 'identity', fontsize=8, color=MUTED, rotation=38)
plt.tight_layout(); plt.savefig('figures/fig4_change_vs_change.png', dpi=200); plt.savefig('figures/fig4_change_vs_change.pdf')
