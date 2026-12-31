"""Post hoc (2026-12-29): how much simulated calibration noise reproduces the error seen with recorded cuffs?
Same operations, reading times and bins as cuff_vs_arterial_anchor.py. Anchor = arterial SBP at the cuff time + N(0, SD).
One noise draw per reading; five draws per SD; fitted models are refitted for each draw.
Usage: cuff_error_simulation.py prep | sd <SD> | merge"""
import sys
mode = sys.argv[1]; sd = float(sys.argv[2]) if mode == 'sd' else 0; sys.argv = ['x', 'load']
from real_cuff_checks import *
C = OUT / 'simulation'; C.mkdir(exist_ok=True); cache = C / 'examples.parquet'
if mode == 'prep':
    D = load(); ok = D.groupby('case').post.sum(); D[D.case.isin(ok[ok >= 5].index)].reset_index(drop=True).to_parquet(cache)
    D = pd.read_parquet(cache); k = D.drop_duplicates(['case', 'rec'])[['case', 'subj', 'grp', 'rec', 'cuff', 'art_at_cuff']]; k.to_csv(OUT / 'cuff_arterial_pairs.csv', index=False)
    for g, q in k.dropna().groupby(k.grp != 'open'):
        d = q.cuff - q.art_at_cuff; m = (q.cuff + q.art_at_cuff) / 2; within = d - d.groupby(q.case).transform('mean'); n = q.groupby('case').size(); w = np.sqrt((within ** 2).sum() / (len(q) - len(n)))
        print('ins' if g else 'open', 'n', len(q), 'ops', len(n), 'bias %.1f SD %.1f LoA %.1f %.1f' % (d.mean(), d.std(), d.mean() - 1.96 * d.std(), d.mean() + 1.96 * d.std()), 'slope on mean %.2f, on arterial %.2f' % (np.polyfit(m, d, 1)[0], np.polyfit(q.art_at_cuff, d, 1)[0]), 'within-op SD %.1f' % w, '|d|>10: %.0f%% >15: %.0f%% >30: %.0f%%' % tuple(100 * (d.abs() > x).mean() for x in (10, 15, 30)), 'by art tertile', d.groupby(pd.cut(q.art_at_cuff, [0, 100, 120, 140, 300])).agg(['mean', 'size']).round(1).values.tolist())
elif mode == 'sd':
    D = pd.read_parquet(cache); D = D[D.art_at_cuff.notna()].reset_index(drop=True); fm = {s: s % 5 for s in D.subj.unique()}
    key = D.groupby(['case', 'rec']).ngroup().values; S = {k: SETS[k] for k in ('cuff_age_event', 'ppg')}; rows = []
    with threadpool_limits(2):
        for s in range(5 if sd else 1):
            v = D.art_at_cuff.values + np.random.default_rng(100 + s).normal(0, sd, key.max() + 1)[key] if sd else D.art_at_cuff.values
            E = D.copy(); E['cuff'] = v; E['x0'] = v; E['y'] = E.art - v; P = oof(E, fm, S)
            for l, m in (('INS', (D.grp != 'open') & D.post), ('OPEN', (D.grp == 'open') & D.post)):
                M = casemae(D, P, m).mean(); rows += [dict(set=l, sd=sd, draw=s, model=a, mae=b) for a, b in M.items()]
    pd.DataFrame(rows).to_csv(C / f'sd_{sd:g}.csv', index=False)
else:
    R = pd.concat([pd.read_csv(f) for f in C.glob('sd_*.csv')]); T = R.groupby(['set', 'model', 'sd']).mae.agg(['mean', 'std']).reset_index(); T.to_csv(OUT / 'cuff_error_simulation.csv', index=False)
    print(T.pivot_table(index=['set', 'model'], columns='sd', values='mean').round(2).to_string())
    D = pd.read_parquet(OUT / 'oof_predictions.parquet'); q = D[D.post].copy(); q['ageb'] = pd.cut(q.x1, [0, 3, 6, 10, 15, 60], labels=['0-3', '3-6', '6-10', '10-15', '>15'], include_lowest=True); o = []
    for l, m in (('INS', q.grp != 'open'), ('OPEN', q.grp == 'open')):
        for a, z in q[m].groupby('ageb', observed=True):
            M = casemae(z, z[['hold', 'cuff_age_event', 'm2', 'ppg']], z.post); sj = z.groupby('case').subj.first()
            for c in M: lo, hi = boot(M[c], sj, 2000); o.append(dict(set=l, age=a, model=c, n_ops=len(M), bins=len(z), mae=M[c].mean(), lo=lo, hi=hi))
    o = pd.DataFrame(o); o.to_csv(OUT / 'error_by_cuff_age.csv', index=False); print(o.pivot_table(index=['set', 'age', 'n_ops'], columns='model', values='mae', observed=True).round(1).to_string())
