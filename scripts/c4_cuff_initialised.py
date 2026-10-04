"""C4 (post hoc): cuff-initialised calibration instead of arterial (ISO 81060-3 forbids reference initialisation).

M2/M1 relative changes do not depend on the arterial labels used internally (they cancel), so cuff calibration re-anchors:
  pred(t) = m(t) - m(t_c) + cuff(t_c)   (several cuffs: mean offset)
Cuff models (from results/c4/nibp_vs_art.csv: NIBP - ART = -3.7 +/- 16.4; between-subject SD 12.2, within 8.7):
  ideal   cuff = ART + N(0, 5)
  within  cuff = ART + N(0, 8.7)
  full    cuff = ART + b_subject + N(0, 8.7),  b ~ N(-3.7, 12.2)  (same b for all readings of a patient)
Part A (primary windows): single cuff at -3 min, or 3 cuffs at -13/-8/-3 min; evaluation [+1,+15] min.
  -> M2/M1/carry-forward MAE, adjusted insufflated/open ratio, M2 vs event-aware baseline (cross-fitted), change-test bias.
Part B (trigger comparison, C1 v2 design): initial single cuff at -15 min, all later readings from the same cuff model.
"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import analyze_full as A

OUT = 'results/c4'
X = pd.read_parquet('results/full/bins.parquet', columns=['caseid', 'bin', 'sbp', 'm1', 'm2', 'm1_c20', 'm2_c20', 'group'])
T = pd.read_csv('results/full/H3_cases.csv')
for c in ['age', 'bmi']: T[c] = pd.to_numeric(T[c], errors='coerce')
X = X[X.caseid.isin(T.caseid)]
ON = pd.read_csv('results/online/online_detections.csv').set_index('caseid')
ONT = ((ON['det_0.2_3.0'] - ON.t0) + 60).to_dict()
MODELS = {'ideal': (0, 0, 5.0), 'within': (0, 0, 8.7), 'full': (-3.7, 12.2, 8.7)}


def cuff_fn(model, rng):
    mu, sb, sw = MODELS[model]; b = rng.normal(mu, sb) if sb else 0.0
    return lambda art: art + b + rng.normal(0, sw)


def at(c, col, t):
    """value of col and sbp at the first valid bin in [t, t+60]."""
    s = c[(c.bin >= (t // 30) * 30) & (c.bin <= (t // 30) * 30 + 60)].dropna(subset=['sbp', col])
    return (s[col].iloc[0], s.sbp.iloc[0]) if len(s) else (np.nan, np.nan)


# ---------------- Part A ----------------
rowsA = []
CACHE = os.path.exists(f'{OUT}/partA_cases.csv')
for cid, c in ([] if CACHE else X.groupby('caseid')):
    c = c.sort_values('bin'); post = c[c.bin.between(60, 899)]
    for model in MODELS:
        for design, times in [('1cuff', [-180]), ('3cuffs', [-780, -480, -180])]:
            rng = np.random.default_rng(int(cid)); cf = cuff_fn(model, rng)
            r = dict(caseid=cid, model=model, design=design)
            for col in ['m2', 'm1']:
                offs, cuffs = [], []
                rng2 = np.random.default_rng(int(cid)); cf2 = cuff_fn(model, rng2)
                for t in times:
                    m, art = at(c, col, t)
                    if np.isfinite(m): cu = cf2(art); offs.append(cu - m); cuffs.append(cu)
                if not offs: break
                pred = post[col] + np.mean(offs)
                r[f'mae_{col}'] = (pred - post.sbp).abs().mean(); r[f'me_{col}'] = (pred - post.sbp).mean()
                r['cuffmean'] = np.mean(cuffs)
                if col == 'm2':
                    up = post.sbp - c[c.bin.between(-900, -61)].sbp.mean() >= 15
                    r['me_m2_rise15'] = (pred - post.sbp)[up].mean() if up.sum() else np.nan
            else:
                r['mae_cf'] = (r['cuffmean'] - post.sbp).abs().mean(); r['d_post'] = post.sbp.mean() - r['cuffmean']
                rowsA.append(r)
A_ = pd.read_csv(f'{OUT}/partA_cases.csv') if CACHE else pd.DataFrame(rowsA).merge(T[['caseid', 'group', 'age', 'sex', 'bmi', 'asa', 'base_sbp']], on='caseid')
# event-aware baseline, cross-fitted: cuff baseline + mean (post SBP - cuff baseline) of other folds in same group
rng = np.random.default_rng(42); fold = {cid: f for cid, f in zip(T.caseid, rng.permutation(np.arange(len(T)) % 5))}
A_['fold'] = A_.caseid.map(fold); A_['ins'] = A_.group != 'open'
if not CACHE: A_['mae_ea'] = np.nan
for (model, design), s in ([] if CACHE else A_.groupby(['model', 'design'])):
    for f in range(5):
        for ins in [True, False]:
            tr = s[(s.fold != f) & (s.ins == ins)]; te = s[(s.fold == f) & (s.ins == ins)]
            rise = tr.d_post.mean()
            for i, row in te.iterrows():
                post = X[(X.caseid == row.caseid) & X.bin.between(60, 899)]
                A_.loc[i, 'mae_ea'] = (row.cuffmean + rise - post.sbp).abs().mean()
if not CACHE: A_.to_csv(f'{OUT}/partA_cases.csv', index=False)

lines = ['PART A: cuff-initialised primary windows, evaluation [+1,+15] min (median MAE, mmHg)']
for (model, design), s in A_.groupby(['model', 'design'], sort=False):
    ins = s[s.ins]; op = s[~s.ins]
    tt = s.dropna(subset=['mae_m2']).copy()
    ratio, lo, hi, p = A.did_reg(tt.assign(base_sbp=tt.base_sbp), 'mae_m2')
    w = stats.wilcoxon(ins.mae_m2, ins.mae_ea).pvalue
    lines.append(f'{model:6s} {design:6s} | insufflated M2 {ins.mae_m2.median():.1f}  M1 {ins.mae_m1.median():.1f}  carry-fwd {ins.mae_cf.median():.1f}  '
                 f'event-aware {ins.mae_ea.median():.1f} (M2 vs EA p={w:.1g}) | open M2 {op.mae_m2.median():.1f}  carry-fwd {op.mae_cf.median():.1f} | '
                 f'ratio ins/open (adj) {ratio:.2f} [{lo:.2f},{hi:.2f}] | M2 bias on rises >=15: {ins.me_m2_rise15.mean():+.1f}')

# ---------------- Part B ----------------
src = open('scripts/c1_trigger_comparison.py').read(); ns = {}
exec(src[:src.index('rows = []')], ns)            # reuse ppg_times, pelt_times etc.
E0, E1 = -600, 1800


def runB(c, times, cf, use_ppg, init_t=-900):
    ev = c[(c.bin >= E0) & (c.bin < E1)]; b = ev.bin.values; m2 = ev.m2_c20.values; ref = ev.sbp.values
    m0, a0 = at(c, 'm2_c20', init_t)
    if not np.isfinite(m0): return np.nan
    cu0 = cf(a0); pred = m2 + (cu0 - m0) if use_ppg else np.full(len(b), cu0)
    for t in sorted(times):
        j = np.searchsorted(b, (t // 30) * 30)
        for jj in range(j, min(j + 3, len(b))):
            if np.isfinite(ref[jj]) and np.isfinite(m2[jj]):
                cu = cf(ref[jj]); pred[jj:] = (m2[jj:] + (cu - m2[jj])) if use_ppg else cu; break
    m = (b >= 60) & (b < 900) & np.isfinite(ref) & np.isfinite(pred)
    return np.abs(pred[m] - ref[m]).mean() if m.sum() >= 5 else np.nan


rowsB = []
for cid, c in X.groupby('caseid'):
    c = c.sort_values('bin'); ev = [ONT[cid]] if np.isfinite(ONT.get(cid, np.nan)) else []
    pp = ns['ppg_times'](c)
    for model in MODELS:
        r = dict(caseid=cid, group=c.group.iloc[0], model=model)
        strat = {'none': [], 'event': ev, 'ppg': pp, 'ppg+event': sorted(set(pp) | set(ev))}
        for name, ts in strat.items():
            for flag, suf in [(True, ''), (False, '_cuffonly')]:
                rng = np.random.default_rng(int(cid)); r[name + suf] = runB(c, ts, cuff_fn(model, rng), flag)
        k = len(ev); rng = np.random.default_rng(int(cid) + 7); cf = cuff_fn(model, rng)
        r['rand_event'] = np.nanmean([runB(c, list(rng.uniform(E0, E1, k)), cf, True) for _ in range(10)]) if k else r['none']
        for P, name in [(600, 'per10'), (300, 'per5')]:
            for flag, suf in [(True, ''), (False, '_cuffonly')]:
                vals, vals_e = [], []
                for _ in range(5):
                    rng = np.random.default_rng(int(cid) + 13); cf = cuff_fn(model, rng)
                    ts = list(np.arange(E0 + rng.uniform(0, P), E1, P))
                    vals.append(runB(c, ts, cf, flag))
                    if name == 'per10': vals_e.append(runB(c, ts + ev, cf, flag))
                r[name + suf] = np.nanmean(vals)
                if name == 'per10': r['per10+event' + suf] = np.nanmean(vals_e)
        rowsB.append(r)
B = pd.DataFrame(rowsB); B.to_csv(f'{OUT}/partB_cases.csv', index=False)
lines.append('\nPART B: trigger comparison, cuff-initialised at -15 min; median MAE [+1,+15] min, insufflated (open in brackets)')
for model, s in B.groupby('model', sort=False):
    ins = s[s.group != 'open']; op = s[s.group == 'open']
    cols = ['none', 'event', 'rand_event', 'ppg', 'ppg+event', 'per10', 'per10+event', 'per5']
    lines.append(f'{model:6s} M2+cuff: ' + ', '.join(f'{k} {ins[k].median():.1f} ({op[k].median():.1f})' for k in cols))
    lines.append(f'{model:6s} cuff-only: ' + ', '.join(f'{k} {ins[k + "_cuffonly"].median():.1f}' for k in ['none', 'event', 'ppg', 'ppg+event', 'per10', 'per10+event', 'per5']))
    for a, b in [('event', 'rand_event'), ('event', 'none'), ('ppg+event', 'per10'), ('ppg+event', 'ppg'), ('per10+event', 'per10')]:
        x = ins[[a, b]].dropna(); lines.append(f'   {a} vs {b}: median diff {np.median(x[a]-x[b]):+.2f}, p={stats.wilcoxon(x[a], x[b]).pvalue:.2g}')
    x = ins[['per10', 'per10_cuffonly']].dropna(); lines.append(f'   PPG between cuffs (per10): {x.per10.median():.1f} vs {x.per10_cuffonly.median():.1f}, p={stats.wilcoxon(x.per10, x.per10_cuffonly).pvalue:.2g}')
txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
