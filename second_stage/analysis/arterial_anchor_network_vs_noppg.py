"""PPG network minus no-PPG model with the simultaneous arterial value as anchor (same bins as cuff_vs_arterial_anchor.py)."""
import sys; sys.argv = ['x', 'load']
from real_cuff_checks import *
D = load(); ok = D.groupby('case').post.sum(); D = D[D.case.isin(ok[ok >= 5].index)]
D = D[D.art_at_cuff.notna()].reset_index(drop=True); subj = D.groupby('case').subj.first(); fm = {s: s % 5 for s in D.subj.unique()}
v = D.art_at_cuff.values; E = D.copy(); E['cuff'] = v; E['x0'] = v; E['y'] = E.art - v
A = oof(E, fm, {'cuff_age_event': SETS['cuff_age_event']}); rows = []
for l, m in (('INS', (D.grp != 'open') & D.post), ('OPEN', (D.grp == 'open') & D.post)):
    M = casemae(D, A, m); d = M['m2'] - M['cuff_age_event']; lo, hi = boot(d, subj); rows.append(dict(set=l, n=len(d), m2=M['m2'].mean(), no_ppg=M['cuff_age_event'].mean(), diff=d.mean(), lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(OUT / 'arterial_anchor_network_vs_noppg.csv', index=False); print(pd.DataFrame(rows).round(2).to_string())
