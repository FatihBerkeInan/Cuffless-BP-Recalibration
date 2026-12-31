"""Cuff-arterial agreement with repeated readings (Bland & Altman 2007, true value varies) and the rule-based example operation."""
from pathlib import Path
import numpy as np, pandas as pd
A = Path(__file__).resolve().parents[1]; R = A / 'results'
k = pd.read_csv(R / 'cuff_arterial_pairs.csv').dropna(); rng = np.random.default_rng(12971); out = []
def stats(cuff, art, key):
    d = cuff - art; m = (cuff + art) / 2; g = np.unique(key, return_inverse=True)[1]; n = np.bincount(g); N, K = len(d), len(n)
    mu = np.bincount(g, d) / n; msw = ((d - mu[g]) ** 2).sum() / (N - K); msb = (n * (mu - d.mean()) ** 2).sum() / (K - 1); n0 = (N - (n ** 2).sum() / N) / (K - 1)
    vb = max(0, (msb - msw) / n0); sd = np.sqrt(vb + msw)
    return dict(bias=d.mean(), sd_pooled=d.std(ddof=1), sd_within=np.sqrt(msw), sd_between=np.sqrt(vb), sd_total=sd, loa_lo=d.mean() - 1.96 * sd, loa_hi=d.mean() + 1.96 * sd, slope_mean=np.polyfit(m, d, 1)[0], over10=100 * (abs(d) > 10).mean(), over15=100 * (abs(d) > 15).mean())
for name, q in (('insufflated', k[k.grp != 'open']), ('open', k[k.grp == 'open'])):
    c, a, op = q.cuff.to_numpy(float), q.art_at_cuff.to_numpy(float), q.case.to_numpy(float); s = stats(c, a, op)
    P = list(q.groupby('subj').indices.values()); B = []
    for _ in range(2000):
        pick = [P[z] for z in rng.integers(0, len(P), len(P))]; ix = np.concatenate(pick); rep = np.repeat(np.arange(len(P)), [len(z) for z in pick]); B.append(stats(c[ix], a[ix], op[ix] + 1e5 * rep))
    B = pd.DataFrame(B)
    for c, v in s.items(): out.append(dict(cohort=name, readings=len(q), operations=q.case.nunique(), measure=c, value=v, lo=B[c].quantile(.025), hi=B[c].quantile(.975)))
o = pd.DataFrame(out); o.to_csv(R / 'cuff_arterial_agreement.csv', index=False); print(o.round(2).to_string(index=False))
D = pd.read_parquet(R / 'oof_predictions.parquet'); I = D[D.grp != 'open']; p = I[I.post]
e = pd.DataFrame({c: (p[c] - p.art).abs().groupby(p.case).mean() for c in ('hold', 'cuff_age_event', 'm2', 'ppg')}); e['gain'] = e.cuff_age_event - e.ppg
e['bins'] = p.groupby('case').size(); e['cuffs'] = I.groupby('case').rec.nunique(); e['pre'] = I[I.rec < 0].groupby('case').rec.nunique(); e = e.fillna(0)
c = e[(e.cuffs >= 3) & (e.pre >= 1) & (e.bins >= 25)]; c = c.assign(dist=(c.gain - e.gain.mean()).abs()).sort_values('dist'); print(len(c), 'cohort mean gain %.2f' % e.gain.mean()); print(c.head(6).round(2).to_string())
v = pd.read_parquet(A.parent / 'results/online/vent_numerics.parquet'); print(v.shape, v.columns.tolist(), v.head(2).to_dict('records'))
