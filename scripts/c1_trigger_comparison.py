"""C1 (post hoc; v2 2026-10-03 uses the REAL-TIME ventilator detector: reading = online detection + 60 s, fires in any
case incl. false alarms in open surgery; adds ppg+event and PPG thresholds 5/15 mmHg), CHANGES_REQUIRED.md): recalibration-trigger comparison.

Initial calibration: arterial SBP over [-20,-10) min, using M2 calibrated on the same window (column m2_c20), so no
reference data from the evaluation window enters the model. Evaluation window: [-10, +30) min around the event
(30-s bins). A 'cuff reading' = arterial bin SBP + N(0, 5 mmHg); it resets the offset of the estimator.
Estimators: M2+cuff (offset reset at each reading) and cuff-only (hold last reading; no PPG).
Strategies:
  none         initial calibration only
  event        one reading at ventilator-detected event + 3 min (insufflated cases only; open has no ventilator event)
  pelt         oracle: readings at PELT change points of reference SBP+DBP (ruptures rbf, pen=5, Tae et al. 2026)
  pelt1        oracle single: the PELT change point with the largest SBP shift
  ppg          online PPG-only trigger: 1-min median of M2 output moves >= 10 mmHg from its value at the last
               calibration for 2 consecutive bins; 5-min refractory
  rand_k       k readings at uniformly random times in the evaluation window (k matched per case to the trigger)
  per5/per10   routine cuff every 5 / 10 min, random phase (10 phases averaged)
  per10+event  routine 10-min cuff plus the event reading
"""
import os, numpy as np, pandas as pd, ruptures as rpt
from scipy import stats

R = 'results/full'; OUT = 'results/c1_online'; os.makedirs(OUT, exist_ok=True)
NOISE, LAT, TH, REFR = 5.0, 180, 10.0, 300
E0, E1 = -600, 1800          # evaluation window (s)
X = pd.read_parquet(f'{R}/bins.parquet', columns=['caseid', 'bin', 'sbp', 'dbp', 'm2_c20', 'group'])
keep = pd.read_csv(f'{R}/H3_cases.csv').caseid
X = X[X.caseid.isin(keep)]
ON = pd.read_csv('results/online/online_detections.csv').set_index('caseid')
ONT = ((ON['det_0.2_3.0'] - ON.t0) + 60).to_dict()      # reading time relative to the (pseudo-)event, s


def run(c, times, rng, use_ppg=True):
    """Return predictions for evaluation bins given reading times (s)."""
    cal = c[c.bin.between(-1200, -601)].dropna(subset=['sbp', 'm2_c20'])
    ev = c[(c.bin >= E0) & (c.bin < E1)]
    b = ev.bin.values; m2 = ev.m2_c20.values; ref = ev.sbp.values
    if use_ppg:
        off = (cal.sbp - cal.m2_c20).mean(); pred = m2 + off
    else:
        pred = np.full(len(b), cal.sbp.mean())
    for t in sorted(times):
        j = np.searchsorted(b, (t // 30) * 30)
        for jj in range(j, min(j + 3, len(b))):                     # nearest valid bin within 1 min
            if np.isfinite(ref[jj]) and np.isfinite(m2[jj]):
                cuff = ref[jj] + rng.normal(0, NOISE)
                if use_ppg:
                    pred[jj:] = m2[jj:] + (cuff - m2[jj])
                else:
                    pred[jj:] = cuff
                break
    return b, ref, pred


def mae(b, ref, pred, lo=E0, hi=E1):
    m = (b >= lo) & (b < hi) & np.isfinite(ref) & np.isfinite(pred)
    return np.abs(pred[m] - ref[m]).mean() if m.sum() >= 5 else np.nan


def pelt_times(c):
    ev = c[(c.bin >= E0) & (c.bin < E1)][['bin', 'sbp', 'dbp']].copy()
    ev[['sbp', 'dbp']] = ev[['sbp', 'dbp']].interpolate(limit_direction='both')
    if ev.sbp.isna().any() or len(ev) < 10:
        return [], []
    sig = ev[['sbp', 'dbp']].values
    cps = rpt.Pelt(model='rbf', min_size=1, jump=1).fit(sig).predict(pen=5)[:-1]
    t = [ev.bin.values[i] for i in cps]
    shifts = [abs(ev.sbp.values[i:i + 4].mean() - ev.sbp.values[max(i - 4, 0):i].mean()) for i in cps]
    return t, ([t[int(np.argmax(shifts))]] if t else [])


def ppg_times(c, TH=TH):
    cal = c[c.bin.between(-1200, -601)]
    ev = c[(c.bin >= E0) & (c.bin < E1)]
    anchor = cal.m2_c20.mean(); out, last, hit = [], -1e9, 0
    rm = ev.m2_c20.rolling(2, min_periods=1).median().values
    for b, v, raw in zip(ev.bin.values, rm, ev.m2_c20.values):
        if not np.isfinite(v):
            continue
        hit = hit + 1 if abs(v - anchor) >= TH else 0
        if hit >= 2 and b - last >= REFR:
            t = b + 30; out.append(t); last = t; hit = 0
            anchor = raw if np.isfinite(raw) else v
    return out


rows = []
for cid, c in X.groupby('caseid'):
    c = c.sort_values('bin'); g = c.group.iloc[0]; ins = g != 'open'
    if len(c[c.bin.between(-1200, -601)].dropna(subset=['sbp', 'm2_c20'])) < 5:
        continue
    rng = np.random.default_rng(int(cid))
    r = dict(caseid=cid, group=g)
    pl, pl1 = pelt_times(c); pp = ppg_times(c)
    ev = [ONT[cid]] if np.isfinite(ONT.get(cid, np.nan)) else []
    strat = {'none': [], 'pelt': pl, 'pelt1': pl1, 'ppg': pp, 'event': ev, 'ppg+event': sorted(set(pp) | set(ev)),
             'ppg5': ppg_times(c, 5.0), 'ppg15': ppg_times(c, 15.0)}
    for name, ts in strat.items():
        for ppg_flag, suf in [(True, ''), (False, '_cuffonly')]:
            b, ref, pred = run(c, ts, rng, ppg_flag)
            r[f'{name}{suf}'] = mae(b, ref, pred); r[f'{name}{suf}_post'] = mae(b, ref, pred, 60, 900)
        r[f'n_{name}'] = len(ts)
    # random, count-matched to each trigger (20 draws)
    for name in ['event', 'pelt', 'pelt1', 'ppg', 'ppg+event']:
        if name not in strat: continue
        k = len(strat[name]); vals, vp = [], []
        for _ in range(20):
            ts = list(rng.uniform(E0, E1, k)) if k else []
            b, ref, pred = run(c, ts, rng, True); vals.append(mae(b, ref, pred)); vp.append(mae(b, ref, pred, 60, 900))
        r[f'rand_{name}'] = np.nanmean(vals); r[f'rand_{name}_post'] = np.nanmean(vp)
    # periodic
    for P, name in [(300, 'per5'), (600, 'per10')]:
        for ppg_flag, suf in [(True, ''), (False, '_cuffonly')]:
            vals, vp, ns = [], [], []
            for _ in range(10):
                ph = rng.uniform(0, P); ts = list(np.arange(E0 + ph, E1, P))
                b, ref, pred = run(c, ts, rng, ppg_flag); vals.append(mae(b, ref, pred)); vp.append(mae(b, ref, pred, 60, 900)); ns.append(len(ts))
                if name == 'per10':
                    b, ref, pred = run(c, ts + ev, rng, ppg_flag)
                    r.setdefault(f'per10+event{suf}_l', []).append((mae(b, ref, pred), mae(b, ref, pred, 60, 900)))
            r[f'{name}{suf}'] = np.nanmean(vals); r[f'{name}{suf}_post'] = np.nanmean(vp); r[f'n_{name}'] = np.mean(ns)
    for suf in ['', '_cuffonly']:
        L = r.pop(f'per10+event{suf}_l', None)
        if L:
            r[f'per10+event{suf}'] = np.nanmean([a for a, _ in L]); r[f'per10+event{suf}_post'] = np.nanmean([p for _, p in L])
    r['n_per10+event'] = r['n_per10'] + len(ev)
    rows.append(r)

D = pd.DataFrame(rows); D.to_csv(f'{OUT}/case_results.csv', index=False)
D['ins'] = D.group != 'open'

S = ['none', 'event', 'rand_event', 'ppg5', 'ppg', 'ppg15', 'rand_ppg', 'ppg+event', 'rand_ppg+event', 'pelt1', 'rand_pelt1', 'pelt', 'rand_pelt',
     'per10', 'per10+event', 'per5']
lines = []
for gname, sel in [('insufflated', D.ins), ('open', ~D.ins), ('robotic', D.group == 'robotic')]:
    d = D[sel]; lines.append(f'\n=== {gname} (n={len(d)}) ===')
    lines.append(f"{'strategy':14s} {'readings':>8s} {'MAE M2+cuff':>12s} {'post':>6s} {'MAE cuff-only':>14s} {'post':>6s}")
    for s in S:
        if s not in d or d[s].isna().all(): continue
        n = d.get(f"n_{s.replace('rand_', '')}", pd.Series([np.nan])).mean() if not s.startswith('rand') else d[f"n_{s[5:]}"].mean()
        co = d.get(f'{s}_cuffonly'); cop = d.get(f'{s}_cuffonly_post')
        lines.append(f"{s:14s} {n:8.2f} {d[s].median():12.2f} {d[s + '_post'].median():6.2f} "
                     f"{(co.median() if co is not None else np.nan):14.2f} {(cop.median() if cop is not None else np.nan):6.2f}")
    def w(a, b, col=''):
        x = d[[a + col, b + col]].dropna(); p = stats.wilcoxon(x[a + col], x[b + col]).pvalue
        return f'{a}{col} vs {b}{col}: median diff {np.median(x[a + col] - x[b + col]):+.2f}, p={p:.2g}, n={len(x)}'
    pairs = [('ppg', 'rand_ppg'), ('pelt', 'rand_pelt'), ('pelt1', 'rand_pelt1'), ('per10', 'none'), ('per5', 'per10')]
    pairs = [('event', 'rand_event'), ('event', 'none'), ('event', 'ppg'), ('event', 'pelt1'), ('per10+event', 'per10'),
             ('event', 'per10'), ('ppg+event', 'ppg'), ('ppg+event', 'rand_ppg+event'), ('ppg+event', 'per10')] + pairs
    for a, b in pairs:
        for col in ['', '_post']:
            lines.append(w(a, b, col))
    for s in ['none', 'per10', 'per5', 'event', 'per10+event', 'ppg+event']:
        x = d[[s, s + '_cuffonly']].dropna()
        lines.append(f'PPG between cuffs, {s}: M2+cuff {x[s].median():.2f} vs cuff-only {x[s + "_cuffonly"].median():.2f}, '
                     f'p={stats.wilcoxon(x[s], x[s + "_cuffonly"]).pvalue:.2g}')
txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
