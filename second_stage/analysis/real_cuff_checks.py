"""Added checks (2026-12-29, post hoc) on the recorded-cuff estimation result.
Usage: real_cuff_checks.py main | seeds      (run from anywhere; paths are relative to this file)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
import ppg_delta_adaptation as p
import contextual_recalibration as cr
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parents[1] / 'results'
G = np.array(cr.GAINS)
# columns: 0 cuff, 1 age, 2 dM2, 3-10 dmorph, 11-18 anchor morph, 19 min since vent detection, 20 cuff predates detection
SETS = {'cuff_age': [0, 1], 'cuff_age_event': [0, 1, 19, 20], 'morph': [0, 1, *range(3, 19)],
        'cuff_age_m2': [0, 1, 2], 'ppg': list(range(19)), 'ppg_event': list(range(21))}

def load():
    raw = pd.read_csv(ROOT / 'results/c4/nibp_vs_art.csv').dropna()
    t0 = pd.read_csv(ROOT / 'results/full/H3_cases.csv').set_index('caseid').t0
    rows, info = [], []
    for d in p.build_examples(ROOT)['observed cuff']:
        c, tr, v = d.recording, d.trace, d.valid
        t = c.entry_times[v]; rec = tr.received_at[v]; det = c.vent_ready - 60
        since = np.where(t >= det, (t - det) / 60, np.nan)
        pre = np.where(t >= det, (rec < det).astype(float), np.nan)
        x = np.column_stack((d.features, since, pre))
        n = pd.DataFrame(x, columns=[f'x{i}' for i in range(21)])
        n['y'] = d.target; n['cuff'] = tr.pressure[v]; n['art'] = c.arterial[v]; n['post'] = c.post[v]
        n['t'] = t - 30; n['rec'] = rec; n['case'] = c.case_id; n['subj'] = c.subject_id; n['grp'] = c.group
        r = raw[raw.caseid == c.case_id]; r = pd.Series(r.art.values, (r.t - t0[c.case_id]).round(2))
        n['art_at_cuff'] = r[~r.index.duplicated()].reindex(n.rec.round(2)).values
        # arterial bin containing the cuff time: alignment check
        k = np.searchsorted(c.entry_times, rec); k = np.minimum(k, len(c.entry_times) - 1)
        n['wave_at_cuff'] = np.where(np.abs(c.entry_times[k] - rec) <= 30, c.arterial[k], np.nan)
        rows.append(n)
    return pd.concat(rows, ignore_index=True)

def oof(D, foldmap, sets=SETS):
    ins = (D.grp != 'open').values; f = D.subj.map(foldmap).values
    X = D[[f'x{i}' for i in range(21)]].values; P = {'hold': D.cuff.values.copy(), 'm2': (D.cuff + D.x2).values}
    P.update({k: np.full(len(D), np.nan) for k in [*sets, 'm2_gain']})
    w = 1 / D.groupby('case').case.transform('size').values
    for k in np.unique(f):
        tr, te = ins & (f != k), f == k
        ww = w[tr] / w[tr].mean()
        for name, cols in sets.items():
            m = p.HistGradientBoostingRegressor(loss='absolute_error', max_iter=90, max_leaf_nodes=15, min_samples_leaf=60,
                learning_rate=.08, l2_regularization=1., early_stopping=False, random_state=12971)
            m.fit(X[tr][:, cols], D.y.values[tr], sample_weight=ww)
            P[name][te] = D.cuff.values[te] + m.predict(X[te][:, cols])
        q = tr & D.post.values
        e = np.abs(D.cuff.values[q, None] + D.x2.values[q, None] * G - D.art.values[q, None])
        g = G[pd.DataFrame(e).groupby(D.case.values[q]).mean().mean().values.argmin()]
        P['m2_gain'][te] = (D.cuff + g * D.x2).values[te]
    return pd.DataFrame(P)

def casemae(D, P, mask):
    return P[mask].sub(D.art[mask], axis=0).abs().groupby(D.case[mask]).mean()

def boot(d, subj, n=5000, seed=12971):
    r = np.random.default_rng(seed); a = d.groupby(subj.reindex(d.index)).agg(['sum', 'size']).to_numpy()
    s = a[r.integers(0, len(a), (n, len(a)))].sum(1); return np.quantile(s[:, 0] / s[:, 1], [.025, .975])

PAIRS = [('ppg','hold'),('ppg','cuff_age'),('ppg','cuff_age_event'),('ppg','m2'),('ppg','m2_gain'),('ppg','cuff_age_m2'),
         ('cuff_age_event','cuff_age'),('ppg_event','ppg'),('ppg_event','cuff_age_event'),('m2','cuff_age_event'),('cuff_age_m2','cuff_age_event')]

def main():
    D = load(); subj = D.groupby('case').subj.first(); ok = D.groupby('case').post.sum(); D = D[D.case.isin(ok[ok >= 5].index)].reset_index(drop=True)
    P = oof(D, {s: s % 5 for s in D.subj.unique()})
    D.join(P).drop(columns=[f'x{i}' for i in range(3, 19)]).to_parquet(OUT / 'oof_predictions.parquet')
    ins = D.grp != 'open'; now = (D.t >= -1e9)
    k = D.drop_duplicates(['case', 'rec'])
    print('ALIGNMENT wave-derived vs monitor arterial SBP at cuff: r=%.3f median abs diff %.1f n=%d' % (k.wave_at_cuff.corr(k.art_at_cuff), (k.wave_at_cuff - k.art_at_cuff).abs().median(), k.wave_at_cuff.notna().sum()))
    for g, kk in k.groupby(k.grp != 'open'):
        e = kk.rec - 0; d = kk.cuff - kk.art_at_cuff
        print('ins' if g else 'open', 'cuffs', len(kk), 'per case', kk.groupby('case').size().value_counts().to_dict(), 'cuff-art mean %.1f SD %.1f med %.1f |d|>30: %d' % (d.mean(), d.std(), d.median(), (d.abs() > 30).sum()))
        a = D[(ins == g) & D.post]; print('  age of cuff in scored bins, min: median %.1f IQR %.1f-%.1f max %.1f; bins with cuff before event %.0f%%' % (*a.x1.quantile([.5, .25, .75, 1]), 100 * (a.rec < 0).mean()))
    rows = []
    def add(label, mask):
        M = casemae(D, P, mask)
        for a, b in PAIRS:
            d = M[a] - M[b]; lo, hi = boot(d, subj); rows.append(dict(set=label, a=a, b=b, n=len(d), mae_a=M[a].mean(), mae_b=M[b].mean(), diff=d.mean(), lo=lo, hi=hi, better=(d < 0).mean()))
    post = D.post; bad = (D.cuff - D.art_at_cuff).abs()
    S = {'INS post': ins & post, 'INS whole': ins, 'OPEN post': ~ins & post, 'OPEN whole': ~ins, 'INS lap': (D.grp == 'lap') & post, 'INS robotic': (D.grp == 'robotic') & post,
         'INS |cuff-art|<=30': ins & post & (bad <= 30), 'INS |cuff-art|<=15': ins & post & (bad <= 15), 'INS cuff before event': ins & post & (D.rec < 0), 'INS cuff after event': ins & post & (D.rec >= 0),
         'INS age<=5': ins & post & (D.x1 <= 5), 'INS age 5-10': ins & post & (D.x1 > 5) & (D.x1 <= 10), 'INS age 10-20': ins & post & (D.x1 > 10) & (D.x1 <= 20), 'INS age>20': ins & post & (D.x1 > 20)}
    for l, m in S.items(): add(l, m)
    R = pd.DataFrame(rows); R.to_csv(OUT / 'real_cuff_contrasts.csv', index=False)
    print(R[R.set.isin(['INS post', 'INS whole', 'OPEN post'])].round(2).to_string(index=False)); print(R[(R.b.isin(['cuff_age', 'cuff_age_event', 'hold'])) & (R.a == 'ppg') & ~R.set.isin(['INS post', 'INS whole', 'OPEN post'])].round(2).to_string(index=False))
    perf = []
    for l in ['INS post', 'INS whole', 'OPEN post', 'OPEN whole']:
        M = casemae(D, P, S[l])
        for n in P:
            e = (P[n] - D.art)[S[l]]; perf.append(dict(set=l, model=n, cases=len(M), bins=len(e), mae=M[n].mean(), median_mae=M[n].median(), me=e.mean(), sd=e.std(), over15=(e.abs() > 15).mean(), over30=(e.abs() > 30).mean()))
    perf = pd.DataFrame(perf); perf.to_csv(OUT / 'real_cuff_performance.csv', index=False); print(perf.round(3).to_string(index=False))
    H = pd.read_csv(ROOT / 'results/full/H3_cases.csv'); H = H[H.group != 'open']; H['inc'] = H.caseid.isin(D.case)
    print(H.groupby('inc')[['age', 'bmi', 'base_sbp', 'asa']].median(), H.groupby('inc').size(), H.groupby('inc').asa.apply(lambda s: (s >= 3).mean()), H.groupby('inc').group.value_counts(), [c for c in H.columns])

def seeds():
    D = load(); ok = D.groupby('case').post.sum(); D = D[D.case.isin(ok[ok >= 5].index)].reset_index(drop=True); ins = D.grp != 'open'; out = []
    for s in range(20):
        u = np.sort(D.subj.unique()); r = np.random.default_rng(s).permutation(len(u)) % 5
        P = oof(D, dict(zip(u, r)), {k: SETS[k] for k in ['cuff_age', 'cuff_age_event', 'ppg', 'ppg_event']})
        for l, m in (('INS', ins & D.post), ('OPEN', ~ins & D.post)): out.append(dict(seed=s, set=l, **casemae(D, P, m).mean()))
    O = pd.DataFrame(out); O.to_csv(OUT / 'real_cuff_random_splits.csv', index=False)
    for l, g in O.groupby('set'): print(l); print(g.drop(columns=['seed', 'set']).agg(['mean', 'min', 'max']).round(2)); print('ppg - event-aware', (g.ppg - g.cuff_age_event).agg(['mean', 'min', 'max']).round(2).to_dict())
if __name__ == "__main__":
    with threadpool_limits(limits=4): globals()[sys.argv[1]]()
