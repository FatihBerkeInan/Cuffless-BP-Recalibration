"""Empirical cuff error: every distinct Solar8000 NIBP_SBP reading in the analysis cases vs arterial SBP (Solar8000/ART_SBP
median over +/-30 s). Distinct reading = value change in the held numeric (identical consecutive readings are missed)."""
import vitaldb, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
keep = pd.read_csv('results/full/H3_cases.csv').caseid
def one(cid):
    try:
        vf = vitaldb.VitalFile(f'https://api.vitaldb.net/1.0.1/{int(cid)}.vital', ['Solar8000/NIBP_SBP', 'Solar8000/ART_SBP'])
        n = vf.find_track('Solar8000/NIBP_SBP'); a = vf.find_track('Solar8000/ART_SBP')
        if n is None or a is None: return None
        tn = np.array([r['dt'] for r in n.recs]); vn = np.array([r['val'] for r in n.recs], float)
        ta = np.array([r['dt'] for r in a.recs]); va = np.array([r['val'] for r in a.recs], float)
        ch = np.r_[True, np.diff(vn) != 0]; out = []
        for t, v in zip(tn[ch], vn[ch]):
            m = (ta > t - 30) & (ta < t + 30) & (va > 40) & (va < 250)
            if m.sum() >= 5 and 40 < v < 250:
                out.append((cid, t - vf.dtstart, v, np.median(va[m])))
        return out
    except Exception:
        return None
with ThreadPoolExecutor(8) as ex:
    res = [r for rr in ex.map(one, keep) if rr for r in rr]
E = pd.DataFrame(res, columns=['caseid', 't', 'nibp', 'art']); E['d'] = E.nibp - E.art
E.to_csv('results/c4/nibp_vs_art.csv', index=False)
d = E.d[E.d.abs() <= 60]
pc = E[E.d.abs() <= 60].groupby('caseid').d.mean()
print(f'readings {len(E)} in {E.caseid.nunique()} cases; |d|>60 excluded {(E.d.abs()>60).sum()}')
print(f'NIBP - ART SBP: mean {d.mean():+.1f}, SD {d.std():.1f}, median {d.median():+.1f}, IQR {d.quantile(.25):+.1f} to {d.quantile(.75):+.1f}')
print(f'between-subject SD of mean difference {pc.std():.1f}; within-subject SD {E[E.d.abs()<=60].groupby("caseid").d.std().median():.1f}')
