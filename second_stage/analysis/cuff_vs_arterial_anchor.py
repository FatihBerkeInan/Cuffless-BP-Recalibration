"""Post hoc: same cases, same reading times, same bins - real cuff value vs the arterial value at that moment vs arterial + N(0,5)."""
import sys; sys.argv = ['x', 'load']
from real_cuff_checks import *
D = load(); ok = D.groupby('case').post.sum(); D = D[D.case.isin(ok[ok >= 5].index) ]
D = D[D.art_at_cuff.notna()].reset_index(drop=True); subj = D.groupby('case').subj.first(); fm = {s: s % 5 for s in D.subj.unique()}
S5 = {k: SETS[k] for k in ['cuff_age_event', 'ppg']}; res = {}
key = D.groupby(['case', 'rec']).ngroup().values
def run(v):
    E = D.copy(); E['cuff'] = v; E['x0'] = v; E['y'] = E.art - v; return oof(E, fm, S5)
res['real'] = run(D.cuff.values); res['art'] = run(D.art_at_cuff.values)
sims = []
for s in range(5): sims.append(run(D.art_at_cuff.values + np.random.default_rng(s).normal(0, 5, key.max() + 1)[key]))
rows = []
for l, m in (('INS', (D.grp != 'open') & D.post), ('OPEN', (D.grp == 'open') & D.post)):
    R, A = casemae(D, res['real'], m), casemae(D, res['art'], m); N = sum(casemae(D, x, m) for x in sims) / 5
    for k in R: 
        d = R[k] - A[k]; lo, hi = boot(d, subj); rows.append(dict(set=l, model=k, n=len(d), real=R[k].mean(), sim5=N[k].mean(), arterial=A[k].mean(), real_minus_art=d.mean(), lo=lo, hi=hi))
R = pd.DataFrame(rows); R.to_csv(OUT / 'cuff_vs_arterial_anchor.csv', index=False); print(R.round(2).to_string(index=False))
