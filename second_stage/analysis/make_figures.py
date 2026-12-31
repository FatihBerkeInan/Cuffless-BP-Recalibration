"""All main figures, drawn from the result files with matplotlib. No generated imagery. Usage: make_figures.py [1 2 ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
A = Path(__file__).resolve().parents[1]; R = A / 'results'; S = A.parent / 'results'; F = A / 'figures'
# navy, dark red, ochre, black, grays; every series also has its own marker or line style
BLUE, ORG, TEAL, INK, MUT, LIGHT, GRID = '#1f3f77', '#a3282b', '#a8791c', '#000000', '#555555', '#8a8a8a', 'none'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8.4, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#000000', 'axes.linewidth': .7, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': .7, 'ytick.major.width': .7, 'axes.axisbelow': True, 'mathtext.default': 'regular', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.bf': 'Arial:bold'})
L = plt.Line2D
def save(f, n):
    for e, k in (('png', dict(dpi=300)), ('tif', dict(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})), ('pdf', {}), ('svg', {})): f.savefig(F / f'{n}.{e}', facecolor='white', **k)
    plt.close(f)
def head(a, l, t, **k): a.set_title(rf'$\bf{{{l}}}$  {t}', loc='left', fontsize=9, **k)
MODELS = {'hold': ('Last cuff held', LIGHT, 'D'), 'cuff_age_event': ('No-PPG model', ORG, 's'), 'm2': ('PPG network', BLUE, 'o'), 'm2_gain': ('PPG network × gain', BLUE, 'o'), 'ppg': ('Recalibrated PPG model', BLUE, 'o')}
MIN = '−'

def example_1b(D):
    """Rule for the recording in Fig. 1b: insufflated, exactly two recorded cuffs (one before the event, one 1 to 15 min after it), held-cuff error closest to the cohort mean."""
    I = D[D.grp != 'open']; p = I[I.post]; e = (p.hold - p.art).abs().groupby(p.case).mean(); r = I.groupby('case').rec.unique(); ok = [c for c, v in r.items() if c in e.index and len(v) == 2 and min(v) < 0 and 60 < max(v) < 900]
    return int((e[ok] - e.mean()).abs().idxmin())

def fig1():
    f = plt.figure(figsize=(6.85, 5.5)); a = f.add_axes([0, .47, 1, .53]); a.set_xlim(0, 100); a.set_ylim(0, 53); a.axis('off')
    def box(x, y, w, h, t, s='', c=INK, fc='white'):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc='white', ec=INK, lw=.9))
        a.text(x + w / 2, y + h / 2 + (1.7 if s else 0), t, ha='center', va='center', fontsize=8.5, fontweight='bold'); s and a.text(x + w / 2, y + h / 2 - 1.9, s, ha='center', va='center', fontsize=8.2, color=INK, linespacing=1.25)
    def arr(x0, y0, x1, y1, c=MUT, st='-|>'): a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=st, color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9))
    a.text(1.5, 50, r'$\bf{a}$  Data and analyses', fontsize=9)
    box(2, 21, 17, 13, 'VitalDB', '6,388 operations\nPPG, ECG, cuff,\narterial line,\nventilator')
    a.patches[-1].set_height(13); a.texts[-1].set_position((10.5, 26)); a.texts[-2].set_position((10.5, 32))
    box(27, 38.5, 25, 8.5, 'Development set', '1,393 operations', BLUE, '#eef4fc'); box(27, 23.5, 25, 8.5, 'Insufflated operations', '671 (52 robotic)', ORG, '#fdf1ec'); box(27, 8.5, 25, 8.5, 'Open operations', '989 (pseudo-event)', MUT, '#f5f5f5')
    a.plot([19, 23], [27.7, 27.7], color=MUT, lw=1.1); a.plot([23, 23], [12.7, 42.7], color=MUT, lw=1.1)
    for y in (42.7, 27.7, 12.7): arr(23, y, 27, y)
    box(61, 38.5, 36, 10.5, 'PPG network', 'predicts the SBP change\nbetween two PPG windows'); a.texts[-2].set_position((79, 46.8)); a.texts[-1].set_position((79, 42.3))
    box(61, 20.5, 36, 11.5, 'Main analysis: recorded cuffs', '177 insufflated and 228 open operations\n5 estimators vs. arterial SBP, +1 to +15 min'); a.texts[-2].set_position((79, 29.5)); a.texts[-1].set_position((79, 24.6))
    box(61, 4, 36, 11.5, 'Recalibration timing', '661 insufflated operations, arterial updates\nfixed vs. PPG vs. PPG + ventilator'); a.texts[-2].set_position((79, 13)); a.texts[-1].set_position((79, 8.1))
    arr(52, 42.7, 61, 42.7); arr(52, 27.7, 61, 27.7); a.plot([52, 57, 57], [12.7, 12.7, 24], color=MUT, lw=1.1); arr(57, 24, 61, 24); a.plot([55, 55], [27.7, 7.5], color=MUT, lw=1.1); arr(55, 7.5, 61, 7.5)
    arr(79, 38.5, 79, 32); a.text(80, 35.2, 'frozen weights', fontsize=8.2, color=INK, va='center')
    b = f.add_axes([.065, .09, .40, .30]); D = pd.read_parquet(R / 'oof_predictions.parquet'); case = example_1b(D); X = pd.read_parquet(S / 'full/bins.parquet', columns=['bin', 'sbp', 'caseid'])
    x = X[(X.caseid == case) & X.bin.between(-600, 1020)].sort_values('bin'); t, y = x.bin / 60 + .25, x.sbp; k = D[D.case == case].drop_duplicates('rec').sort_values('rec'); c = list(zip(k.rec / 60, k.cuff)); print('Fig. 1b: case', case, c)
    b.axvspan(1, 15, color='#ececec', lw=0); b.plot(t, y, color=INK, lw=1.4); b.axvline(0, color=TEAL, lw=1.3)
    for (u, v), e in zip(c, (c[1][0], 17)): b.plot([u, e], [v, v], color=MUT, lw=1.3, ls=(0, (4, 2))); b.plot(u, v, 'D', color=ORG, ms=7, mec=ORG, mew=.8, zorder=4)
    e = 11.6; z = np.interp(e, t, y); b.annotate('', (e, z - 1), (e, c[0][1] + 1), arrowprops=dict(arrowstyle='<->', color=INK, lw=.9, shrinkA=0, shrinkB=0)); b.text(e + .5, (z + c[0][1]) / 2, 'error', fontsize=8.2, va='center')
    b.set_xlim(-10, 17); b.set_ylim(75, 160); b.set_yticks([80, 100, 120, 140, 160]); b.set_xticks([-10, -5, 0, 5, 10, 15], [f'{MIN}10', f'{MIN}5', '0', '5', '10', '15']); b.set_xlabel('Minutes from detected insufflation', labelpad=2); b.set_ylabel('SBP, mmHg', labelpad=2); head(b, 'b', 'Estimation between cuff readings', x=-.12, y=1.03)
    b.text(-.35, 152.5, 'CO$_2$\ninsufflation', ha='right', va='center', fontsize=8.2); b.text(8, 155.5, 'scored window', ha='center', va='center', fontsize=8.2)
    b.text(-9.7, 103, 'recorded\ncuff', fontsize=8.2, va='center'); b.text(5.6, 83.5, 'last cuff held', fontsize=8.2, ha='center', va='center'); b.text(6.3, 121, 'arterial SBP\n(reference)', fontsize=8.2, ha='center', va='center')
    m = f.add_axes([.665, .09, .29, .225]); rows = [('Last cuff held', '10000', LIGHT), ('No-PPG model', '11100', ORG), ('PPG network', '10010', BLUE), ('PPG network × gain', '10010', BLUE), ('Recalibrated PPG model', '11011', BLUE)]
    cols = ['Cuff value', 'Cuff age', 'Insufflation time', 'Network change', 'Pulse shape', 'Fitted']; fit = [0, 1, 0, 1, 1]
    for i, (n, q, c) in enumerate(rows):
        if i % 2 == 0: m.add_patch(Rectangle((-.5, i - .5), 6, 1, fc='white', lw=0))
        for j, z in enumerate(q): m.plot(j, i, 'o', ms=7.5, color=c if z == '1' else 'white', mec=(MUT if c == LIGHT else c) if z == '1' else '#cccccc', mew=.9)
        m.text(5, i, 'yes' if fit[i] else 'no', ha='center', va='center', fontsize=8.2)
    m.set_xlim(-.5, 5.5); m.set_ylim(4.5, -.5); m.set_yticks(range(5), [r[0] for r in rows]); m.set_xticks(range(6), cols, fontsize=8.2, rotation=40, ha='left', rotation_mode='anchor'); m.xaxis.tick_top(); m.spines[:].set_visible(False); m.tick_params(length=0); m.tick_params(axis='x', pad=1)
    f.text(.505, .418, r'$\bf{c}$  Inputs of the estimators', fontsize=9, va='center'); save(f, 'Fig1')

def fig2():
    X = pd.read_parquet(S / 'full/bins.parquet', columns=['bin', 'sbp', 'm2', 'caseid', 'group', 't0']); T = pd.read_csv(S / 'full/H3_cases.csv'); X = X[X.caseid.isin(T.caseid)]; cal = X[X.bin.between(-900, -61)].groupby('caseid').sbp.mean()
    for k in ('sbp', 'm2'): X['d_' + k] = X[k] - X.caseid.map(cal)
    V = pd.read_parquet(S / 'online/vent_numerics.parquet'); V['rel'] = V.t - V.caseid.map(T.set_index('caseid').t0); V = V[V.rel.between(-900, 1799)]; V['bin'] = (V.rel // 30 * 30).astype(int); V = V.groupby(['caseid', 'bin'])[['comp', 'pip']].median().reset_index()
    base = V[V.bin.between(-600, -120)].groupby('caseid').comp.median(); V['c'] = 100 * V.comp / V.caseid.map(base); V['group'] = V.caseid.map(T.set_index('caseid').group); V = V[np.isfinite(V.c)]
    f, ax = plt.subplots(2, 3, figsize=(6.85, 3.9), sharex=True, sharey='row', gridspec_kw=dict(left=.1, right=.99, bottom=.115, top=.86, wspace=.1, hspace=.16, height_ratios=[1.5, 1]))
    for j, (g, t) in enumerate((('robotic', 'Robotic'), ('lap', 'Laparoscopic'), ('open', 'Open'))):
        a, q = ax[0, j], X[(X.group == g) & X.bin.between(-900, 1770)]; a.axvspan(-15, -1, color='#ececec', lw=0)
        for k, c, ls in (('d_sbp', INK, '-'), ('d_m2', BLUE, (0, (4, 1.5)))):
            z = q.groupby('bin')[k]; m, e = z.mean(), 1.96 * z.sem(); a.fill_between(m.index / 60 + .25, m - e, m + e, color=c, alpha=.18, lw=0); a.plot(m.index / 60 + .25, m, color=c, lw=1.3, ls=ls)
        head(a, 'abc'[j], f'{t} (n = {(T.group == g).sum()})'); b = ax[1, j]; z = V[V.group == g].groupby('bin').c; b.fill_between(z.median().index / 60 + .25, z.quantile(.25), z.quantile(.75), color=TEAL, alpha=.2, lw=0); b.plot(z.median().index / 60 + .25, z.median(), color=TEAL, lw=1.3)
        for x in (a, b): x.axvline(0, color=MUT, lw=1, ls=(0, (2, 2))); x.grid(axis='y', color=GRID, lw=.6)
        b.set_xticks([-10, 0, 10, 20], [f'{MIN}10', '0', '10', '20']); b.set_xlim(-15, 30)
    ax[0, 0].set_ylabel('SBP change, mmHg'); ax[1, 0].set_ylabel('Compliance,\n% of baseline'); ax[1, 1].set_xlabel('Minutes from detected insufflation (open: pseudo-event)'); f.align_ylabels(ax[:, 0]); ax[0, 0].text(-8, ax[0, 0].get_ylim()[1] * .93, 'calibration', ha='center', va='top', fontsize=8.2, color=MUT); ax[1, 0].set_ylim(35, 112)
    f.legend([L([], [], color=INK, lw=1.3), L([], [], color=BLUE, lw=1.3, ls=(0, (4, 1.5))), L([], [], color=TEAL, lw=1.3)], ['Arterial line', 'PPG network, arterial calibration', 'Respiratory compliance'], ncol=3, loc='upper center', frameon=False, bbox_to_anchor=(.53, 1.01)); save(f, 'Fig2')

def fig3():
    k = pd.read_csv(R / 'cuff_arterial_pairs.csv').dropna(); g = pd.read_csv(R / 'cuff_arterial_agreement.csv').set_index(['cohort', 'measure']).value; f, ax = plt.subplots(1, 3, figsize=(6.85, 2.75), gridspec_kw=dict(left=.075, right=.985, bottom=.2, top=.89, wspace=.36, width_ratios=[1, 1, .95]))
    for a, (c, m, col, l, t) in zip(ax, (('insufflated', k.grp != 'open', INK, 'a', 'Insufflated (265 readings)'), ('open', k.grp == 'open', INK, 'b', 'Open (399 readings)'))):
        q = k[m]; a.scatter((q.cuff + q.art_at_cuff) / 2, q.cuff - q.art_at_cuff, s=11, facecolor='none', edgecolor='#4d4d4d', lw=.6); b, lo, hi = (g[c, z] for z in ('bias', 'loa_lo', 'loa_hi'))
        for v, ls in ((b, '-'), (lo, (0, (4, 2))), (hi, (0, (4, 2)))): a.axhline(v, color=INK, lw=1.1, ls=ls); a.text(201, v + 1.8, f'{v:.0f}'.replace('-', MIN), ha='right', va='bottom', fontsize=8.2)
        a.axhline(0, color='#bdbdbd', lw=.8, zorder=0); a.set_xlim(60, 202); a.set_ylim(-100, 100); a.set_xlabel('Mean of cuff and arterial SBP, mmHg'); a.set_yticks([-80, -40, 0, 40, 80], [f'{MIN}80', f'{MIN}40', '0', '40', '80']); head(a, l, t)
        out = ((q.cuff - q.art_at_cuff).lt(-100) | (q.cuff - q.art_at_cuff).gt(100)).sum(); print(c, 'outside panel', out)
    ax[0].set_ylabel('Cuff − arterial SBP, mmHg', labelpad=1); a = ax[2]; ed = [0, 100, 120, 140, 400]; k['b'] = pd.cut(k.art_at_cuff, ed, labels=False); k['d'] = k.cuff - k.art_at_cuff
    for m, col, mk, dx in ((k.grp != 'open', INK, 's', -.12), (k.grp == 'open', 'white', 'o', .12)):
        for i, q in k[m].groupby('b'):
            r = np.random.default_rng(1); u = [z.d.to_numpy() for _, z in q.groupby('subj')]; B = [np.concatenate([u[h] for h in r.integers(0, len(u), len(u))]).mean() for _ in range(2000)]; lo, hi = np.quantile(B, [.025, .975]); a.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.1, marker='_', ms=6, mew=1.1); a.plot(i + dx, q.d.mean(), mk, color=col, ms=5, mec=INK, mew=1)
    a.axhline(0, color=MUT, lw=.8); a.set_xticks(range(4), ['<100', '100–\n120', '120–\n140', '>140']); a.set_yticks([-20, -10, 0, 10], [f'{MIN}20', f'{MIN}10', '0', '10']); a.set_xlabel('Arterial SBP, mmHg'); a.set_ylabel('Mean difference, mmHg', labelpad=1); a.grid(axis='y', color=GRID, lw=.6); a.set_xlim(-.5, 3.5); head(a, 'c', 'By arterial pressure')
    a.legend([L([], [], color=INK, marker='s', ms=5, lw=0), L([], [], mfc='white', mec=INK, marker='o', ms=5, lw=0)], ['Insufflated', 'Open'], frameon=False, loc='lower left', fontsize=8.2, handlelength=1.4, borderpad=0); save(f, 'Fig3')

def fig4(case=4326):
    D = pd.read_parquet(R / 'oof_predictions.parquet'); d = D[D.case == case].sort_values('t'); t = d.t / 60 + .25; X = pd.read_parquet(S / 'full/bins.parquet', columns=['bin', 'sbp', 'caseid', 't0']); x = X[(X.caseid == case) & X.bin.between(-600, 960)].sort_values('bin'); V = pd.read_parquet(S / 'online/vent_numerics.parquet'); v = V[(V.caseid == case)]; r = (v.t - x.t0.iloc[0]) / 60; w = r.between(-10, 16)
    f, ax = plt.subplots(2, 1, figsize=(6.85, 3.9), sharex=True, gridspec_kw=dict(left=.095, right=.985, bottom=.12, top=.9, hspace=.13, height_ratios=[2.7, 1])); a, b = ax
    for z in ax: z.axvspan(1, 15, color='#ececec', lw=0); z.axvline(0, color=MUT, lw=1, ls=(0, (2, 2))); z.grid(axis='y', color=GRID, lw=.6)
    a.plot(x.bin / 60 + .25, x.sbp, color=INK, lw=1.4); k = d.drop_duplicates('rec')
    for i, (_, h) in enumerate(d.groupby('rec', sort=True)):
        h = h.reset_index(drop=True); tt = h.t / 60 + .25
        for c, col, ls, lw in (('hold', '#7a7a7a', (0, (4, 2)), 1.3), ('cuff_age_event', ORG, '-', 1.7), ('ppg', BLUE, '-', 1.9)): a.plot(tt, h[c], color=col, ls=ls, lw=lw)
    a.plot(k.rec / 60, k.cuff, 'D', color='white', mec=INK, ms=7, mew=1.4, zorder=5); a.set_ylabel('SBP, mmHg'); b.plot(r[w], v.comp[w], color=TEAL, lw=1.3); b.set_ylabel('Compliance,\nmL/cmH$_2$O'); b.set_ylim(0, None); b.set_xlim(-10, 16); b.set_xticks([-10, -5, 0, 5, 10, 15], [f'{MIN}10', f'{MIN}5', '0', '5', '10', '15']); b.set_xlabel('Minutes from detected insufflation'); f.align_ylabels(ax); print(case, k[['rec', 'cuff', 'art_at_cuff']].round(1).values.tolist())
    f.legend([L([], [], color=INK, lw=1.4), L([], [], marker='D', color='white', mec=INK, mew=1.4, ms=6.5, lw=0), L([], [], color='#7a7a7a', ls=(0, (4, 2)), lw=1.3), L([], [], color=ORG, lw=1.3), L([], [], color=BLUE, lw=1.4)], ['Arterial line', 'Recorded cuff', 'Last cuff held', 'No-PPG model', 'Recalibrated PPG model'], ncol=5, loc='upper center', frameon=False, bbox_to_anchor=(.53, 1.0), columnspacing=1.5, handlelength=1.8); save(f, 'Fig4')

def fig5():
    c = pd.read_csv(R / 'mae_ci.csv'); e = pd.read_csv(R / 'error_by_cuff_age.csv'); f = plt.figure(figsize=(6.85, 4.9)); g = f.add_gridspec(2, 2, left=.212, right=.985, bottom=.115, top=.95, hspace=.5, wspace=.1, height_ratios=[1, 1]); a0 = f.add_subplot(g[0, 0]); a1 = f.add_subplot(g[0, 1])
    for x, s, l, t in ((a0, 'INS', 'a', 'Insufflated (n = 177)'), (a1, 'OPEN', 'b', 'Open (n = 228)')):
        for i, (k, (n, col, mk)) in enumerate(MODELS.items()):
            r = c[(c.set == s) & (c.model == k)].iloc[0]; x.plot([r.lo, r.hi], [i, i], color=col, lw=1.1, marker='|', ms=6, mew=1.1); x.plot(r.mae, i, mk, color=col, ms=5.5, mec=col, mew=.8); x.text(r.mae, i - .24, f'{r.mae:.1f}', ha='center', va='bottom', fontsize=8.2)
        x.set_xlim(8, 25.5); x.set_xticks([10, 15, 20, 25]); x.set_ylim(4.5, -.7); x.set_yticks(range(5), [m[0] for m in MODELS.values()] if s == 'INS' else []); x.grid(axis='x', color=GRID, lw=.6); x.set_xlabel('SBP mean absolute error, mmHg'); head(x, l, t)
    h = f.add_gridspec(2, 2, left=.075, right=.985, bottom=.115, top=.95, hspace=.5, wspace=.1); ages = ['0-3', '3-6', '6-10', '10-15', '>15']; prev = None
    for j, (s, l, t) in enumerate((('INS', 'c', 'Insufflated, by age of the cuff reading'), ('OPEN', 'd', 'Open, by age of the cuff reading'))):
        x = f.add_subplot(h[1, j], sharey=prev); prev = prev or x
        for k, dx in (('hold', -.12), ('cuff_age_event', 0), ('ppg', .12)):
            n, col, mk = MODELS[k]; q = e[(e.set == s) & (e.model == k)].set_index('age').loc[ages]; p = np.arange(5) + dx; x.errorbar(p, q.mae, [q.mae - q.lo, q.hi - q.mae], color=col, lw=0, elinewidth=1, capsize=2, capthick=1); x.plot(p, q.mae, color=col, lw=1.1); x.plot(p, q.mae, mk, color=col, ms=5, mec=col, mew=.8)
        N = e[(e.set == s) & (e.model == 'ppg')].set_index('age').loc[ages].n_ops; x.set_xticks(range(5), [f'{u.replace("-", "–")}\n({v})' for u, v in zip(ages, N)]); x.grid(axis='y', color=GRID, lw=.6); x.set_ylim(5, 42); x.set_xlabel('Minutes since the cuff reading (operations)'); head(x, l, t)
        if j == 0: x.set_ylabel('SBP MAE, mmHg'); x.legend([L([], [], color=MODELS[k][1], marker=MODELS[k][2], lw=1.3) for k in ('hold', 'cuff_age_event', 'ppg')], [MODELS[k][0] for k in ('hold', 'cuff_age_event', 'ppg')], frameon=False, loc='upper left', fontsize=8.2, borderpad=0, labelspacing=.25)
        else: plt.setp(x.get_yticklabels(), visible=False)
    save(f, 'Fig5')

def fig6():
    a = pd.read_csv(R / 'cuff_vs_arterial_anchor.csv'); s = pd.read_csv(R / 'cuff_error_simulation.csv'); f = plt.figure(figsize=(6.85, 3.0)); x = f.add_axes([.212, .165, .283, .69])
    for i, (k, (n, col, mk)) in enumerate(MODELS.items()):
        r = a[(a.set == 'INS') & (a.model == k)].iloc[0]; x.plot([r.arterial, r.real], [i, i], color=col, lw=1.1, zorder=1); x.plot(r.arterial, i, mk, mfc='white', mec=col if k != 'hold' else '#7a7a7a', mew=1.6, ms=6.5); x.plot(r.real, i, mk, color=col, ms=5.5, mec=col, mew=.8); x.text(r.real + .7, i, f'+{r.real_minus_art:.1f}', va='center', fontsize=8.2)
    x.set_xlim(8.5, 26); x.set_ylim(4.5, -.6); x.set_yticks(range(5), [m[0] for m in MODELS.values()]); x.grid(axis='x', color=GRID, lw=.6); x.set_xlabel('SBP mean absolute error, mmHg'); head(x, 'a', 'Source of the calibration value', y=1.0)
    f.legend([L([], [], marker='o', mfc='white', mec=INK, mew=1.6, lw=0), L([], [], marker='o', color=INK, lw=0)], ['Arterial', 'Recorded cuff'], frameon=False, ncol=1, loc='lower right', bbox_to_anchor=(.505, .165), fontsize=8.2, handletextpad=.1)
    y = f.add_axes([.575, .165, .30, .69]); q = s[s.set == 'INS']; real = a[a.set == 'INS'].set_index('model').real
    for k in ('cuff_age_event', 'm2', 'ppg'):
        n, col, mk = MODELS[k]; z = q[q.model == k].sort_values('sd'); ls = (0, (4, 1.5)) if k == 'm2' else '-'; y.plot(z.sd, z['mean'], color=col, lw=1.3, ls=ls); y.plot(z.sd, z['mean'], mk, color=col, ms=5.5, mec=col, mew=.8); y.plot(23.5, real[k], mk, color=col, ms=8, mec=INK, mew=1.1, clip_on=False)
    y.axvspan(21.8, 25.2, color='#ececec', lw=0); y.axvline(3.1, color=MUT, lw=.9, ls=(0, (2, 2))); y.text(3.4, 20.6, 'AnesthNet\n(3.1, MAP)', fontsize=8.2, va='top'); y.set_xlim(-.8, 25.2); y.set_ylim(9, 21); y.set_xticks([0, 5, 10, 15, 20, 23.5], ['0', '5', '10', '15', '20', 'cuff']); y.set_xlabel('SD of simulated cuff error, mmHg', labelpad=1, x=.42); y.set_ylabel('SBP MAE, mmHg', labelpad=2); y.grid(axis='y', color=GRID, lw=.6); head(y, 'b', 'Simulated versus recorded cuff error')
    for k, v, t in (('m2', 20.27, 'PPG network'), ('cuff_age_event', 16.18, 'No-PPG model'), ('ppg', 12.75, 'Recalibrated\nPPG model')): y.annotate(t, (25.2, {'m2': 14.0, 'cuff_age_event': 15.6, 'ppg': 12.1}[k]), xytext=(4, 0), textcoords='offset points', fontsize=8.2, va='center', annotation_clip=False)
    save(f, 'Fig6')

def fig7():
    q = pd.read_csv(R / 'timing/performance.csv'); q = q[(q.source == 'arterial') & (q.cohort == 'insufflated')]; p = pd.read_csv(R / 'timing/paired_differences.csv'); p = p[(p.source == 'arterial') & (p.cohort == 'insufflated')]
    f = plt.figure(figsize=(6.85, 3.0)); a = f.add_axes([.075, .155, .235, .62]); P = (('scheduled_carry', 'Last value held, fixed', LIGHT, 'D', '-'), ('best_fixed_scaled', 'PPG network, fixed', ORG, 's', '-'), ('ppg_only_scaled', 'PPG timing', BLUE, 'o', '-'), ('ppg_vent_scaled', 'PPG + ventilator', TEAL, '^', (0, (4, 1.5))))
    for k, n, c, mk, ls in P: v = [q[(q.interval_minutes == m) & (q.policy == k)].iloc[0].post_case_mae for m in (15, 10, 5)]; a.plot(range(3), v, color=c, lw=1.3, ls=ls); a.plot(range(3), v, mk, color=c, ms=5.5, mec=c, mew=.8)
    a.set_xticks(range(3), ['2', '3', '6']); a.set_xlabel('Readings in 30 min'); a.set_ylabel('SBP MAE, mmHg', labelpad=2); a.set_ylim(5, 21); a.set_yticks([5, 10, 15, 20]); a.set_xlim(-.25, 2.25); a.grid(axis='y', color=GRID, lw=.6); head(a, 'a', 'Error by strategy'); prev = None
    for j, (A1, C, l, t) in enumerate((('ppg_only_scaled', 'best_fixed_scaled', 'b', 'PPG − fixed timing'), ('ppg_vent_scaled', 'ppg_only_scaled', 'c', 'Adding the ventilator cue'))):
        x = f.add_axes([.42 + .295 * j, .155, .27, .62], sharey=prev); prev = prev or x
        for i, m in enumerate((15, 10, 5)):
            for w, dy, col, mk in (('post', -.14, INK, 'o'), ('whole', .14, '#7a7a7a', 's')): r = p[(p.interval_minutes == m) & (p.window == w) & (p.candidate == A1) & (p.comparator == C)].iloc[0]; x.plot([r.lower95, r.upper95], [i + dy] * 2, color=col, lw=1.1, marker='|', ms=6, mew=1.1); x.plot(r.difference_mmhg, i + dy, mk, color=col, ms=5, mec=col, mew=.8)
        x.axvline(0, color=MUT, lw=.9); x.set_xlim(-1.2, .7); x.set_xticks([-1, -.5, 0, .5], [f'{MIN}1.0', f'{MIN}0.5', '0', '0.5']); x.set_ylim(2.5, -.5); x.set_yticks(range(3), ['2 readings', '3 readings', '6 readings']); x.grid(axis='x', color=GRID, lw=.6); x.set_xlabel('Difference in MAE, mmHg'); head(x, l, t); plt.setp(x.get_yticklabels(), visible=j == 0)
    f.legend([L([], [], color=c, marker=mk, lw=1.3, ls=ls) for _, _, c, mk, ls in P], [z[1] for z in P], frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(.03, 1.0), fontsize=8.2, columnspacing=1.2, labelspacing=.2, borderpad=.2); f.legend([L([], [], color=INK, marker='o', lw=1.4), L([], [], color='#7a7a7a', marker='s', lw=1.4)], ['+1 to +15 min', 'Whole replay'], frameon=False, ncol=2, loc='upper right', bbox_to_anchor=(.99, .96), fontsize=8.2); save(f, 'Fig7')
for n in sys.argv[1:] or '1234567': globals()[f'fig{n}']()
