"""Confirmatory analysis per ANALYSIS_PLAN.md v1.0.
  python analyze_full.py bins      -> 30-s bins with reference, PPG features, M1/M2 predictions
  python analyze_full.py stats     -> H3 / H3b / H1 / H2 / subgroups / sensitivity tables
"""
import sys, os, glob, numpy as np, pandas as pd, torch
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from models import prep, M1, M2
from extract_full import abp_beats

R = 'results/full'
coh = pd.read_csv(f'{R}/cohort.csv')
PPGF = ['rt', 'rt_ratio', 'w50', 'w25', 'sys_area', 'dia_decay', 'skew', 'b_a']
MF = PPGF + ['hr']
H1F = ['sbp', 'map', 'pat_abp', 'hr', 'rmssd'] + PPGF
CAL, POST, EARLY, LATE = (-900, -60), (60, 900), (60, 240), (300, 900)
PRE = 1200


def bins_for_case(cid, m1, m2):
    b = pd.read_parquet(f'{R}/beats/{cid}.parquet'); b['bin'] = (b.t // 30) * 30
    p = b[b.src == 'ppg']; p = p[p.rt.between(.04, .5) & p.b_a.between(-3, .5)]
    e = b[b.src == 'ecg']; e = e[e.sbp.between(50, 230) & e.dbp.between(20, 150) & (e.sbp - e.dbp > 10) & e.pat_abp.between(.06, .35)].copy()
    e['d2'] = e.rr.diff() ** 2; e.loc[e.d2 > .04, 'd2'] = np.nan
    pb = p.groupby('bin').agg(**{k: (k, 'median') for k in PPGF}, n_ppg=('rt', 'size'))
    eb = e.groupby('bin').agg(sbp=('sbp', 'median'), dbp=('dbp', 'median'), map=('map', 'median'), pat_abp=('pat_abp', 'median'),
                              rr=('rr', 'median'), rmssd=('d2', lambda s: np.sqrt(s.mean()) * 1000), n_abp=('sbp', 'size'))
    X = pb.join(eb, how='inner'); X = X[(X.n_ppg >= 10) & (X.n_abp >= 10)]
    X['hr'] = 60 / X.rr
    # CNN predictions on 10-s windows (3 per bin)
    w = np.load(f'{R}/wave/{cid}.npz'); ppg, art = w['ppg'], w['art']
    n = len(ppg) // 1000; W = ppg[:n * 1000].reshape(n, 1000); tw = np.arange(n) * 10 - PRE
    good = ~np.isnan(W).any(1) & (np.ptp(np.nan_to_num(W), 1) > 1)
    bt, bs, _ = abp_beats(art, 100); wsbp = np.full(n, np.nan)
    for k in range(n):
        m = (bt >= k * 1000) & (bt < (k + 1) * 1000)
        if m.sum() >= 5: wsbp[k] = np.median(bs[m])
    x, hr = prep(np.nan_to_num(W)); x, hr = torch.tensor(x), torch.tensor(hr)
    CALS = {'': CAL, '_c10': (-600, -60), '_c5': (-900, -300), '_c20': (-1200, -600)}
    with torch.no_grad():
        p1 = m1(x, hr).numpy(); cols = {}
        rng = np.random.default_rng(int(cid))
        for suf, cw in CALS.items():
            cal = np.where(good & (tw >= cw[0]) & (tw < cw[1]) & np.isfinite(wsbp))[0]
            p2 = np.full(n, np.nan); off = np.nan
            if len(cal) >= 10:
                c = rng.choice(cal, 10, replace=False); acc = np.zeros(n)
                for ci in c:
                    acc += m2(x[[ci] * n], hr[[ci] * n], x, hr).numpy() + wsbp[ci]
                p2 = acc / len(c)
                off = np.nanmean(wsbp[cal] - p1[cal])   # M1 offset from this calibration window
            cols['m1' + suf] = p1 + off; cols['m2' + suf] = p2
    pw = pd.DataFrame(dict(bin=(tw // 30) * 30, **cols))[good]
    X = X.join(pw.groupby('bin').median(), how='left').reset_index()
    X['vaso'] = bool(w['vaso']); X['caseid'] = cid
    return X


def make_bins():
    m1, m2 = M1(), M2()
    m1.load_state_dict(torch.load(f'{R}/m1.pt')); m2.load_state_dict(torch.load(f'{R}/m2.pt')); m1.eval(); m2.eval()
    out = []
    for cid in coh.caseid:
        if os.path.exists(f'{R}/beats/{cid}.parquet') and os.path.exists(f'{R}/wave/{cid}.npz'):
            try:
                out.append(bins_for_case(cid, m1, m2))
            except Exception as ex:
                print(cid, ex)
    X = pd.concat(out).merge(coh, on='caseid'); X.to_parquet(f'{R}/bins.parquet'); print('bins', len(X), 'cases', X.caseid.nunique())


def ridge_pred(tr, te):
    tr = tr.dropna(subset=MF + ['sbp']); te = te.dropna(subset=MF)
    sc = StandardScaler().fit(tr[MF]); m = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(sc.transform(tr[MF]), tr.sbp)
    return pd.Series(m.predict(sc.transform(te[MF])), index=te.index)


def h3_case(c, cal_w=CAL, post_w=POST, cuff_sd=5.0, seed=0):
    suf = {CAL: '', (-600, -60): '_c10', (-900, -300): '_c5', (-1200, -600): '_c20'}[tuple(cal_w)]
    c = c.assign(m1=c['m1' + suf], m2=c['m2' + suf])
    rng = np.random.default_rng(seed + int(c.caseid.iloc[0]))
    cal = c[c.bin.between(cal_w[0], cal_w[1] - 1)]; post = c[c.bin.between(post_w[0], post_w[1] - 1)]
    late = c[c.bin.between(LATE[0], LATE[1] - 1)]
    if len(cal.dropna(subset=MF + ['sbp'])) < 10 or len(late.dropna(subset=['sbp'])) < 5:
        return None
    r = dict(caseid=c.caseid.iloc[0])
    c = c.copy(); c['m0'] = ridge_pred(cal, c); c['const'] = cal.sbp.mean()
    for k in ['m0', 'm1', 'm2', 'const']:
        pp = c.loc[post.index]; r[f'mae_{k}'] = (pp[k] - pp.sbp).abs().mean(); r[f'me_{k}'] = (pp[k] - pp.sbp).mean()
        r[f'pre_mae_{k}'] = (c.loc[cal.index, k] - cal.sbp).abs().mean()   # in-sample for m0/m1/m2 offset; reported only descriptively
    # H3b: single cuff offset, event-timed (+3 min) vs random-timed in [-10, +4] min; evaluated on LATE
    L = c.loc[late.index]
    for k in ['m2', 'm0']:
        r[f'late_norecal_{k}'] = (L[k] - L.sbp).abs().mean()
        def recal_at(tsec):
            row = c[c.bin == (tsec // 30) * 30]
            if row.empty or not np.isfinite(row.sbp.iloc[0]) or not np.isfinite(row[k].iloc[0]): return np.nan
            off = row.sbp.iloc[0] + rng.normal(0, cuff_sd) - row[k].iloc[0]
            return (L[k] + off - L.sbp).abs().mean()
        r[f'late_event_{k}'] = recal_at(180)
        r[f'late_random_{k}'] = np.nanmean([recal_at(rng.uniform(-600, 240)) for _ in range(20)])
    r['dsbp'] = post.sbp.mean() - cal.sbp.mean(); r['base_sbp'] = cal.sbp.mean()
    return r


def h3_table(X, **kw):
    rows = [h3_case(c, **kw) for _, c in X.groupby('caseid')]
    return pd.DataFrame([r for r in rows if r]).merge(coh, on='caseid')


def did_reg(T, y, log=True):
    T = T.dropna(subset=[y, 'age', 'bmi', 'asa', 'base_sbp']).copy(); T['ins'] = (T.group != 'open').astype(int)
    T['yy'] = np.log(T[y]) if log else T[y]
    f = smf.ols('yy ~ ins + age + C(sex) + bmi + C(asa) + base_sbp', T).fit(cov_type='HC3')
    est, lo, hi = f.params['ins'], *f.conf_int().loc['ins']
    return (np.exp(est), np.exp(lo), np.exp(hi), f.pvalues['ins']) if log else (est, lo, hi, f.pvalues['ins'])


def summarize(T, label, out):
    for k in ['m2', 'm1', 'm0', 'const']:
        g = T.groupby('group')[f'mae_{k}'].median()
        ratio, lo, hi, p = did_reg(T, f'mae_{k}')
        mw = stats.mannwhitneyu(T.loc[T.group != 'open', f'mae_{k}'], T.loc[T.group == 'open', f'mae_{k}']).pvalue
        out.append(dict(analysis=label, model=k, n_ins=int((T.group != 'open').sum()), n_open=int((T.group == 'open').sum()),
                        med_rob=g.get('robotic'), med_lap=g.get('lap'), med_open=g.get('open'),
                        ratio_ins_vs_open=ratio, ci_lo=lo, ci_hi=hi, p_adj=p, p_mw=mw,
                        pct_le10_ins=(T.loc[T.group != 'open', f'mae_{k}'] <= 10).mean(), pct_le10_open=(T.loc[T.group == 'open', f'mae_{k}'] <= 10).mean()))


def run_stats():
    X = pd.read_parquet(f'{R}/bins.parquet')
    for c in ['age', 'bmi']: X[c] = pd.to_numeric(X[c], errors='coerce')
    out = []
    T = h3_table(X); T.to_csv(f'{R}/H3_cases.csv', index=False); summarize(T, 'primary', out)
    # ISO-style group stats over bins in post window
    # H3b
    ins = T[T.group != 'open']; hb = []
    for k in ['m2', 'm0']:
        d = ins[[f'late_norecal_{k}', f'late_event_{k}', f'late_random_{k}']].dropna()
        hb.append(dict(model=k, n=len(d), norecal=d.iloc[:, 0].median(), event=d.iloc[:, 1].median(), random=d.iloc[:, 2].median(),
                       p_event_vs_random=stats.wilcoxon(d.iloc[:, 1], d.iloc[:, 2]).pvalue, p_event_vs_none=stats.wilcoxon(d.iloc[:, 1], d.iloc[:, 0]).pvalue))
    pd.DataFrame(hb).to_csv(f'{R}/H3b.csv', index=False)
    # H1 + H2
    pre = X[X.bin.between(-480, -61)].groupby('caseid')[H1F].median(); post = X[X.bin.between(180, 599)].groupby('caseid')[H1F].median()
    D = (post - pre).join(T.set_index('caseid')[['group', 'age', 'sex', 'bmi', 'asa', 'base_sbp', 'dose', 'pip', 'mae_m2', 'opname', 'position']], how='inner')
    D.to_csv(f'{R}/H1_deltas.csv')
    h1 = []
    for f in H1F:
        Dd = D.rename(columns={f: 'v'}).dropna(subset=['v']); Dd['ins'] = (Dd.group != 'open').astype(int)
        fit = smf.ols('v ~ ins + age + C(sex) + bmi + C(asa) + base_sbp', Dd).fit(cov_type='HC3')
        row = dict(feature=f, did=fit.params['ins'], lo=fit.conf_int().loc['ins', 0], hi=fit.conf_int().loc['ins', 1], p=fit.pvalues['ins'])
        for g in ['robotic', 'lap', 'open']:
            v = Dd.loc[Dd.group == g, 'v']; row[f'mean_{g}'] = v.mean(); row[f'dz_{g}'] = v.mean() / v.std()
        insd = Dd[Dd.ins == 1]; row['H2_rho_dose'], row['H2_p_dose'] = stats.spearmanr(insd.v, insd.dose)
        h1.append(row)
    H1 = pd.DataFrame(h1); H1['q_fdr'] = multipletests(H1.p, method='fdr_bh')[1]; H1.to_csv(f'{R}/H1_H2.csv', index=False)
    insd = D[D.group != 'open']
    h2 = dict(rho_dose_mae=stats.spearmanr(insd.dose, insd.mae_m2, nan_policy='omit'), rho_pip_mae=stats.spearmanr(insd.pip, insd.mae_m2, nan_policy='omit'),
              rho_dose_dsbp=stats.spearmanr(insd.dose, insd.sbp, nan_policy='omit'))
    pd.Series({k: f'rho={v[0]:.3f} p={v[1]:.3g}' for k, v in h2.items()}).to_csv(f'{R}/H2.csv')
    # subgroups (exploratory)
    sg = []
    for name, m in [('robotic', T.group == 'robotic'), ('lap', T.group == 'lap'),
                    ('robotic_RARP', T.opname.eq('Radical prostatectomy') & (T.group == 'robotic')),
                    ('ins_nonRARP', ~T.opname.eq('Radical prostatectomy') & (T.group != 'open'))]:
        s = T[m]; sg.append(dict(subgroup=name, n=len(s), mae_m2=s.mae_m2.median(), mae_m0=s.mae_m0.median(), dsbp=s.dsbp.median()))
    sg.append(dict(subgroup='robotic_vs_lap_p_mae_m2', n=0, mae_m2=stats.mannwhitneyu(T.loc[T.group == 'robotic', 'mae_m2'].dropna(), T.loc[T.group == 'lap', 'mae_m2'].dropna()).pvalue))
    pd.DataFrame(sg).to_csv(f'{R}/subgroups.csv', index=False)
    # sensitivity analyses
    # 1 propensity-matched open controls
    P = T.dropna(subset=['age', 'bmi', 'asa', 'base_sbp']).copy(); P['ins'] = (P.group != 'open').astype(int)
    ps = smf.logit('ins ~ age + C(sex) + bmi + C(asa) + C(department) + base_sbp', P).fit(disp=0); P['ps'] = ps.predict(P)
    tr, ct = P[P.ins == 1], P[P.ins == 0].copy(); used = []
    for _, r in tr.sort_values('ps').iterrows():
        cc = ct[~ct.index.isin(used)]
        if cc.empty: break
        j = (cc.ps - r.ps).abs().idxmin(); used.append(j)
    summarize(pd.concat([tr, ct.loc[used]]), 'S1_psmatched', out)
    summarize(T[T.strict], 'S2_strict_detection', out)
    novaso = X.groupby('caseid').vaso.first(); summarize(T[T.caseid.map(~novaso)], 'S3_no_vasoactive', out)
    summarize(h3_table(X, cal_w=(-600, -60)), 'S4a_cal_-10', out)
    summarize(h3_table(X, post_w=(60, 1800)), 'S4b_post_30min', out)
    summarize(h3_table(X, cal_w=(-900, -300)), 'S6_cal_-15_to_-5 (post hoc)', out)
    summarize(h3_table(X, cal_w=(-1200, -600)), 'S7_cal_-20_to_-10 (post hoc)', out)
    for sd in [0.0, 8.0]:
        Ts = h3_table(X, cuff_sd=sd); d = Ts[Ts.group != 'open'][['late_event_m2', 'late_random_m2']].dropna()
        out.append(dict(analysis=f'S5_cuffsd{sd:g}', model='m2', n_ins=len(d), med_rob=d.late_event_m2.median(), med_lap=d.late_random_m2.median(),
                        p_adj=stats.wilcoxon(d.late_event_m2, d.late_random_m2).pvalue))
    pd.DataFrame(out).to_csv(f'{R}/H3_summary.csv', index=False)
    # ISO 81060-2 style (bin-level, post window)
    pw = X[X.bin.between(POST[0], POST[1] - 1)].copy()
    iso = []
    for k in ['m2', 'm1']:
        e = (pw[k] - pw.sbp); iso.append(dict(model=k, **{f'{g}_me_sd': f'{e[pw.group == g].mean():.1f} +/- {e[pw.group == g].std():.1f}' for g in ['robotic', 'lap', 'open']}))
    pd.DataFrame(iso).to_csv(f'{R}/iso_style.csv', index=False)
    print(pd.DataFrame(out).round(3).to_string()); print(pd.DataFrame(hb).round(3).to_string()); print(H1.round(4).to_string()); print(pd.DataFrame(iso).to_string())


if __name__ == '__main__':
    make_bins() if sys.argv[1] == 'bins' else run_stats()
