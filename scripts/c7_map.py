"""C7: mean arterial pressure (MAP) version of the key analyses.
M2-MAP = same paired-difference architecture/training, labels = window-mean arterial pressure (dev set, results/full/dev_map).
Inference on the analysis cases with calibration [-15,-1) min (primary) and [-20,-10) min (trigger comparison).
Reference MAP = 30-s bin median of beat-mean ABP (bins.parquet 'map').
  python c7_map.py infer | analyse
"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(__file__))

R = 'results/full'; OUT = 'results/c7'; os.makedirs(OUT, exist_ok=True)
H3 = pd.read_csv(f'{R}/H3_cases.csv')
for c in ['age', 'bmi']: H3[c] = pd.to_numeric(H3[c], errors='coerce')


def infer_case(cid, m):
    import torch; from models import prep
    w = np.load(f'{R}/wave/{cid}.npz'); ppg, art = w['ppg'], w['art']
    n = len(ppg) // 1000; W = ppg[:n * 1000].reshape(n, 1000); A = art[:n * 1000].reshape(n, 1000)
    tw = np.arange(n) * 10 - 1200
    good = ~np.isnan(W).any(1) & (np.ptp(np.nan_to_num(W), 1) > 1)
    Ac = np.where((A < 20) | (A > 250), np.nan, A)                      # remove flush / zeroing artefacts
    wmap = np.where((np.isnan(Ac).mean(1) < .1), np.nanmean(Ac, 1), np.nan)
    wmap[(wmap < 30) | (wmap > 180)] = np.nan
    x, hr = prep(np.nan_to_num(W)); x, hr = torch.tensor(x), torch.tensor(hr)
    out = pd.DataFrame(dict(bin=(tw // 30) * 30))
    rng = np.random.default_rng(int(cid))
    with torch.no_grad():
        for suf, (a, b) in {'': (-900, -60), '_c20': (-1200, -600)}.items():
            cal = np.where(good & (tw >= a) & (tw < b) & np.isfinite(wmap))[0]
            p = np.full(n, np.nan)
            if len(cal) >= 10:
                acc = np.zeros(n)
                for ci in rng.choice(cal, 10, replace=False):
                    acc += m(x[[ci] * n], hr[[ci] * n], x, hr).numpy() + wmap[ci]
                p = acc / 10
            out['m2map' + suf] = np.where(good, p, np.nan)
    return out.groupby('bin').median().reset_index().assign(caseid=cid)


if sys.argv[1] == 'infer':
    import torch; from models import prep, M2
    m = M2(); m.load_state_dict(torch.load(f'{R}/m2_map.pt')); m.eval()
    P = pd.concat([infer_case(c, m) for c in H3.caseid])
    B = pd.read_parquet(f'{R}/bins.parquet', columns=['caseid', 'bin', 'map', 'group'])
    B.merge(P, on=['caseid', 'bin'], how='inner').to_parquet(f'{OUT}/bins_map.parquet'); print('done'); sys.exit()

X = pd.read_parquet(f'{OUT}/bins_map.parquet').rename(columns={'map': 'mapr'})
L = []
# ---- primary windows
cal = X[X.bin.between(-900, -61)].groupby('caseid').mapr.mean().rename('cal')
P = X[X.bin.between(60, 899)].join(cal, on='caseid'); P['d'] = P.mapr - P.cal
rng = np.random.default_rng(42); fold = dict(zip(H3.caseid, rng.permutation(np.arange(len(H3)) % 5)))
P['fold'] = P.caseid.map(fold); P['ins'] = P.group != 'open'; P['ea'] = np.nan
for f in range(5):
    for ins in [True, False]:
        tr = P[(P.fold != f) & (P.ins == ins)]; curve = tr.groupby(['caseid', 'bin']).d.mean().groupby('bin').mean()
        idx = (P.fold == f) & (P.ins == ins); P.loc[idx, 'ea'] = P.loc[idx, 'cal'] + P.loc[idx, 'bin'].map(curve)
CM = P.groupby('caseid').apply(lambda c: pd.Series(dict(group=c.group.iloc[0], mae_m2=(c.m2map - c.mapr).abs().mean(),
    mae_cf=(c.cal - c.mapr).abs().mean(), mae_ea=(c.ea - c.mapr).abs().mean(), me_m2=(c.m2map - c.mapr).mean(),
    d_ref=c.d.mean(), d_m2=(c.m2map - c.cal).mean()))).dropna()
CM = CM.join(H3.set_index('caseid')[['age', 'sex', 'bmi', 'asa', 'base_sbp']])
CM['ins'] = (CM.group != 'open').astype(int)
for c in ['mae_m2', 'mae_cf', 'mae_ea', 'me_m2', 'd_ref', 'd_m2', 'age', 'bmi', 'base_sbp']: CM[c] = CM[c].astype(float)
fit = smf.ols('np.log(mae_m2) ~ ins + age + C(sex) + bmi + C(asa) + base_sbp', CM).fit(cov_type='HC3')
fit2 = smf.ols('np.log(mae_m2) ~ ins + abs(d_ref) + age + C(sex) + bmi + C(asa) + base_sbp', CM).fit(cov_type='HC3')
L.append('PRIMARY WINDOWS (calibration [-15,-1], evaluation [+1,+15] min), MAP, median MAE (mmHg)')
for g in ['robotic', 'lap', 'open']:
    s = CM[CM.group == g]; L.append(f'  {g:8s} n={len(s)}: M2-MAP {s.mae_m2.median():.1f} | carry-fwd {s.mae_cf.median():.1f} | event-aware {s.mae_ea.median():.1f} | MAP change {s.d_ref.median():+.1f}')
L.append(f'  adjusted ratio insufflated/open: {np.exp(fit.params.ins):.2f} [{np.exp(fit.conf_int().loc["ins",0]):.2f},{np.exp(fit.conf_int().loc["ins",1]):.2f}]; '
         f'also adjusted for |dMAP|: {np.exp(fit2.params.ins):.2f} [{np.exp(fit2.conf_int().loc["ins",0]):.2f},{np.exp(fit2.conf_int().loc["ins",1]):.2f}] p={fit2.pvalues.ins:.2g}')
for g, s in [('insufflated', CM[CM.ins == 1]), ('open', CM[CM.ins == 0])]:
    sl = stats.linregress(s.d_ref, s.d_m2); w = stats.wilcoxon(s.mae_m2, s.mae_ea).pvalue
    q = P[P.ins == (g == 'insufflated')]; dm = q.m2map - q.cal; z = (q.d.abs() >= 5) & (dm.abs() >= 5)
    conc = (np.sign(q.d[z]) == np.sign(dm[z])).mean()
    up = q.d >= 10; e = (q.m2map - q.mapr)[up]
    L.append(f'  {g}: tracking slope {sl.slope:.2f} [{sl.slope-1.96*sl.stderr:.2f},{sl.slope+1.96*sl.stderr:.2f}]; concordance {conc:.1%}; '
             f'M2 vs event-aware p={w:.2g}; bias on rises >= 10 mmHg {e.mean():+.1f} +/- {e.std():.1f}; individual deviations Spearman {stats.spearmanr(s.d_ref - s.d_ref.mean(), s.d_m2 - s.d_m2.mean())[0]:.2f}')

# ---- trigger comparison (calibration [-20,-10), evaluation window [-10,+30), post [+1,+15])
ON = pd.read_csv('results/online/online_detections.csv').set_index('caseid'); ONT = ((ON['det_0.2_3.0'] - ON.t0) + 60).to_dict()


def run(c, times, rng, sd, ppg=True):
    cl = c[c.bin.between(-1200, -601)].dropna(subset=['mapr', 'm2map_c20']); ev = c[(c.bin >= -600) & (c.bin < 1800)]
    if len(cl) < 5: return np.nan
    b, m, ref = ev.bin.values, ev.m2map_c20.values, ev.mapr.values
    pred = m + (cl.mapr - cl.m2map_c20).mean() if ppg else np.full(len(b), cl.mapr.mean())
    for t in sorted(times):
        j = np.searchsorted(b, (t // 30) * 30)
        for jj in range(j, min(j + 3, len(b))):
            if np.isfinite(ref[jj]) and np.isfinite(m[jj]):
                cu = ref[jj] + rng.normal(0, sd); pred[jj:] = (m[jj:] + cu - m[jj]) if ppg else cu; break
    k = (b >= 60) & (b < 900) & np.isfinite(ref) & np.isfinite(pred)
    return np.abs(pred[k] - ref[k]).mean() if k.sum() >= 5 else np.nan


def ppg_trig(c, th=7.0):
    cl = c[c.bin.between(-1200, -601)]; ev = c[(c.bin >= -600) & (c.bin < 1800)]
    a = cl.m2map_c20.mean(); out, last, hit = [], -1e9, 0
    for b, v, raw in zip(ev.bin, ev.m2map_c20.rolling(2, min_periods=1).median(), ev.m2map_c20):
        if not np.isfinite(v): continue
        hit = hit + 1 if abs(v - a) >= th else 0
        if hit >= 2 and b - last >= 300: out.append(b + 30); last = b + 30; hit = 0; a = raw if np.isfinite(raw) else v
    return out


rows = []
for cid, c in X.groupby('caseid'):
    c = c.sort_values('bin'); ev = [ONT[cid]] if np.isfinite(ONT.get(cid, np.nan)) else []; pp = ppg_trig(c)
    for sd in [5.0, 8.0]:
        r = dict(caseid=cid, group=c.group.iloc[0], sd=sd); R_ = lambda ts, f=True: run(c, ts, np.random.default_rng(int(cid)), sd, f)
        r.update(none=R_([]), event=R_(ev), ppg=R_(pp), ppgev=R_(sorted(set(pp) | set(ev))), none_co=R_([], False))
        rr = np.random.default_rng(int(cid) + 1)
        r['rand1'] = np.nanmean([run(c, list(rr.uniform(-600, 1800, len(ev))), rr, sd) for _ in range(10)]) if ev else r['none']
        for P_, nm in [(600, 'per10'), (300, 'per5')]:
            v, ve, vc = [], [], []
            for _ in range(5):
                ts = list(np.arange(-600 + rr.uniform(0, P_), 1800, P_)); v.append(run(c, ts, rr, sd)); vc.append(run(c, ts, rr, sd, False))
                if nm == 'per10': ve.append(run(c, ts + ev, rr, sd))
            r[nm] = np.nanmean(v); r[nm + '_co'] = np.nanmean(vc)
            if nm == 'per10': r['per10ev'] = np.nanmean(ve)
        r['n_ppg'] = len(pp); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/triggers_map.csv', index=False)
L.append('\nTRIGGER COMPARISON, MAP, insufflated, median MAE [+1,+15] min (cuff SD 5 / 8 mmHg)')
for sd, s in T[T.group != 'open'].groupby('sd'):
    L.append(f'  SD {sd:g}: none {s.none.median():.1f} | event {s.event.median():.1f} | random1 {s.rand1.median():.1f} | PPG trigger ({s.n_ppg.mean():.1f}) '
             f'{s.ppg.median():.1f} | PPG+event {s.ppgev.median():.1f} | per10 {s.per10.median():.1f} | per10+event {s.per10ev.median():.1f} | per5 {s.per5.median():.1f} '
             f'| cuff-only per10 {s.per10_co.median():.1f}')
    for a, b in [('event', 'rand1'), ('event', 'none'), ('ppgev', 'per10'), ('per10ev', 'per10'), ('per10', 'per10_co')]:
        x = s[[a, b]].dropna(); L.append(f'      {a} vs {b}: {np.median(x[a]-x[b]):+.2f}, p={stats.wilcoxon(x[a], x[b]).pvalue:.2g}')
txt = '\n'.join(L); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
