"""Preliminary analysis (75 cases): H1 within-patient change, H2 dose-response, H3 calibration failure (DiD vs open)."""
import glob, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

coh = pd.read_csv('results/prelim/cohort_prelim.csv')
B = pd.concat([pd.read_parquet(f) for f in glob.glob('results/prelim/beats/*.parquet')])
B['bin'] = (B.t // 30) * 30
PPGF = ['rt', 'rt_ratio', 'w50', 'w25', 'sys_area', 'dia_decay', 'skew', 'b_a', 'amp_raw']
ECGF = ['rr', 'sbp', 'dbp', 'map', 'pat_abp']

# beat-level plausibility filters
p = B[B.src == 'ppg'].copy(); p = p[p.rt.between(.04, .5) & p.b_a.between(-3, 0.5)]
e = B[B.src == 'ecg'].copy(); e = e[e.sbp.between(50, 230) & e.dbp.between(20, 150) & (e.sbp - e.dbp > 10) & e.pat_abp.between(.06, .35)]
e['rmssd_part'] = e.groupby('caseid').rr.diff() ** 2
e.loc[e.rmssd_part > .2 ** 2, 'rmssd_part'] = np.nan   # drop ectopic/missed-beat jumps
pb = p.groupby(['caseid', 'bin'])[PPGF].median()
eb = e.groupby(['caseid', 'bin']).agg(**{k: (k, 'median') for k in ECGF}, rmssd=('rmssd_part', lambda s: np.sqrt(s.mean()) * 1000))
X = pb.join(eb, how='inner').reset_index().merge(coh[['caseid', 'group', 'dose', 'pip']], on='caseid')
X['hr'] = 60 / X.rr; X['pp'] = X.sbp - X.dbp
X.to_csv('results/prelim/bins_30s.csv', index=False)
FEAT = ['rt', 'rt_ratio', 'w50', 'w25', 'sys_area', 'dia_decay', 'skew', 'b_a', 'amp_raw', 'hr', 'rmssd', 'sbp', 'map', 'pp', 'pat_abp']

out = []
print('cases with usable bins per group:', X.groupby('group').caseid.nunique().to_dict())

# ---------- H1 / DiD: pre [-8,-1] vs post [+3,+10] min ----------
pre = X[X.bin.between(-480, -60)].groupby('caseid')[FEAT].median()
post = X[X.bin.between(180, 600)].groupby('caseid')[FEAT].median()
D = (post - pre).dropna(how='all').join(coh.set_index('caseid')[['group', 'dose', 'pip']])
D.to_csv('results/prelim/deltas.csv')
D['insuff'] = D.group != 'open'
print('\nH1 — within-patient change (post-pre); mean [95% CI], dz; DiD p (insufflated vs open, Mann-Whitney)')
rows = []
for f in FEAT:
    r = dict(feature=f)
    for g in ['robotic', 'lap', 'open']:
        v = D.loc[D.group == g, f].dropna()
        se = v.std() / np.sqrt(len(v))
        r[g] = f'{v.mean():+.3g} [{v.mean()-1.96*se:+.3g},{v.mean()+1.96*se:+.3g}] dz={v.mean()/v.std():+.2f}'
    a, b = D.loc[D.insuff, f].dropna(), D.loc[~D.insuff, f].dropna()
    r['DiD_p'] = stats.mannwhitneyu(a, b).pvalue
    r['dz_insuff'] = a.mean() / a.std(); r['dz_open'] = b.mean() / b.std()
    sub = D[D.insuff][[f, 'dose']].dropna()
    r['H2_rho'], r['H2_p'] = stats.spearmanr(sub[f], sub.dose)
    rows.append(r)
H1 = pd.DataFrame(rows); H1.to_csv('results/prelim/H1_H2.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_colwidth', 40):
    print(H1[['feature', 'robotic', 'lap', 'open', 'DiD_p', 'H2_rho', 'H2_p']].to_string(index=False))

# ---------- H3: SBP estimation calibrated pre-event ----------
MF = ['rt', 'rt_ratio', 'w50', 'w25', 'sys_area', 'dia_decay', 'skew', 'b_a', 'hr']   # gain-invariant PPG + HR (no ABP)
cal_w, test_w, recal_w, test2_w = (-900, -60), (60, 900), (60, 240), (300, 900)


def fit_pred(tr, te):
    tr, te = tr.dropna(subset=MF + ['sbp']), te.dropna(subset=MF + ['sbp'])
    if len(tr) < 10 or len(te) < 5:
        return None
    sc = StandardScaler().fit(tr[MF]); m = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(sc.transform(tr[MF]), tr.sbp)
    return te.sbp.values, m.predict(sc.transform(te[MF]))


res = []
cases = X.caseid.unique()
# population model (leave-one-case-out) trained on everyone's pre-event bins, then per-patient offset
popX = X[X.bin.between(*cal_w)].dropna(subset=MF + ['sbp'])
for cid in cases:
    c = X[X.caseid == cid]; g = c.group.iloc[0]
    cal, te, rc, te2 = (c[c.bin.between(*w)] for w in (cal_w, test_w, recal_w, test2_w))
    if len(cal.dropna(subset=MF + ['sbp'])) < 10 or len(te2.dropna(subset=MF + ['sbp'])) < 5:
        continue
    r = dict(caseid=cid, group=g)
    # (a) constant: last calibration SBP carried forward
    r['const'] = np.mean(np.abs(te.sbp - cal.sbp.mean()))
    # (b) personal ridge
    y, yh = fit_pred(cal, te); r['personal'] = np.mean(np.abs(y - yh))
    y0, yh0 = fit_pred(cal.iloc[:len(cal) * 2 // 3], cal.iloc[len(cal) * 2 // 3:]) or (np.nan, np.nan)
    r['personal_precal'] = np.mean(np.abs(y0 - yh0))   # in-window holdout error, before any event
    # (c) population + offset
    tr = popX[popX.caseid != cid]; sc = StandardScaler().fit(tr[MF])
    pm = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(sc.transform(tr[MF]), tr.sbp)
    cc = cal.dropna(subset=MF + ['sbp']); off = (cc.sbp - pm.predict(sc.transform(cc[MF]))).mean()
    tt = te.dropna(subset=MF + ['sbp']); r['pop_offset'] = np.mean(np.abs(tt.sbp - pm.predict(sc.transform(tt[MF])) - off))
    # (d) recalibration at event: refit personal model with +1..+4 min added, test +5..+15; vs no recal on same window
    y, yh = fit_pred(cal, te2); r['personal_te2'] = np.mean(np.abs(y - yh))
    y, yh = fit_pred(pd.concat([cal, rc]), te2); r['personal_recal'] = np.mean(np.abs(y - yh))
    # (e) offset-only recal (simulated cuff reading at +2..+4 min)
    cuff = c[c.bin.between(120, 240)].sbp.mean(); r['const_recal'] = np.mean(np.abs(te2.sbp - cuff))
    r['sbp_change'] = te.sbp.mean() - cal.sbp.mean()
    res.append(r)
R = pd.DataFrame(res); R.to_csv('results/prelim/H3.csv', index=False)
print('\nH3 — SBP MAE (mmHg), median [IQR] by group')
cols = ['personal_precal', 'const', 'personal', 'pop_offset', 'personal_te2', 'personal_recal', 'const_recal', 'sbp_change']
print(R.groupby('group')[cols].agg(lambda s: f'{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]').T.to_string())
ins = R.group != 'open'
for k in ['const', 'personal', 'pop_offset']:
    print(f'DiD {k}: insufflated vs open MAE p = {stats.mannwhitneyu(R.loc[ins, k], R.loc[~ins, k]).pvalue:.3f}')
print('recal benefit (insufflated) personal_te2 vs personal_recal: Wilcoxon p =',
      f"{stats.wilcoxon(R.loc[ins, 'personal_te2'], R.loc[ins, 'personal_recal']).pvalue:.3f}")
