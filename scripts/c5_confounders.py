"""C5 (post hoc): co-interventions / confounders around the (pseudo-)event.
Tracks (10 s): Primus/ETCO2, Orchestra/RFTN20_CE (remifentanil Ce), Orchestra/PPF20_CE (propofol Ce), Primus/MAC,
BIS/BIS, Solar8000/BT, Orchestra vasopressor infusion rates. Case-level: position (VitalDB clinical table).
Pre [-8,-1] min vs post [+3,+10] min (same as H1); evaluation for M2 errors [+1,+15] min (C2 predictions).
  python c5_confounders.py load | analyse
"""
import sys, os, numpy as np, pandas as pd, vitaldb
import statsmodels.formula.api as smf
from scipy import stats
from concurrent.futures import ThreadPoolExecutor

OUT = 'results/c5'; os.makedirs(OUT, exist_ok=True)
TR = {'etco2': 'Primus/ETCO2', 'remi': 'Orchestra/RFTN20_CE', 'ppf': 'Orchestra/PPF20_CE', 'mac': 'Primus/MAC',
      'bis': 'BIS/BIS', 'bt': 'Solar8000/BT', 'phe': 'Orchestra/PHEN_RATE', 'nepi': 'Orchestra/NEPI_RATE'}
coh = pd.read_csv('results/full/cohort.csv'); keep = set(pd.read_csv('results/full/H3_cases.csv').caseid)
coh = coh[coh.caseid.isin(keep)]


def load(args):
    cid, t0 = args
    try:
        x = vitaldb.load_case(int(cid), list(TR.values()), 10)
        a, b = int((t0 - 1200) / 10), int((t0 + 1800) / 10)
        df = pd.DataFrame(x[max(a, 0):b], columns=list(TR)); df['t'] = (np.arange(len(df)) + max(a, 0)) * 10 - t0; df['caseid'] = cid
        return df
    except Exception:
        return None


if sys.argv[1] == 'load':
    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(load, zip(coh.caseid, coh.t0)) if r is not None]
    pd.concat(res).to_parquet(f'{OUT}/confounder_tracks.parquet'); print('loaded', len(res)); sys.exit()

V = pd.read_parquet(f'{OUT}/confounder_tracks.parquet')
for k, (lo, hi) in {'etco2': (10, 80), 'remi': (0, 30), 'ppf': (0, 10), 'mac': (0, 3), 'bis': (5, 100), 'bt': (30, 42)}.items():
    V.loc[~V[k].between(lo, hi), k] = np.nan
pre = V[V.t.between(-480, -61)].groupby('caseid').median(numeric_only=True)
post = V[V.t.between(180, 599)].groupby('caseid').median(numeric_only=True)
vaso = V[V.t.between(-900, 900)].groupby('caseid')[['phe', 'nepi']].apply(lambda s: (s.fillna(0) > 0).any().any())
D = (post - pre)[list(k for k in TR if k not in ('phe', 'nepi'))].add_prefix('d_').join(pre[['etco2', 'remi', 'mac', 'bis']].add_prefix('pre_'))
D['vaso'] = vaso
H = pd.read_csv('results/full/H1_deltas.csv').set_index('caseid')[['sbp', 'map', 'group', 'age', 'sex', 'bmi', 'asa', 'base_sbp']]
C2 = pd.read_csv('results/c2/case_metrics.csv').set_index('caseid')[['mae_m2', 'mae_ea_curve', 'me_m2', 'd_ref', 'd_m2']]
cl = pd.read_csv('data/cases_flags.csv').set_index('caseid')[['position', 'ane_type']]
D = D.join(H, how='inner').join(C2, how='left').join(cl)
D['ins'] = (D.group != 'open').astype(int)
for c in ['age', 'bmi']: D[c] = pd.to_numeric(D[c], errors='coerce')
D.to_csv(f'{OUT}/case_confounders.csv')

L = []
L.append('1) Change pre [-8,-1] -> post [+3,+10] min: insufflated vs open (median [IQR]; Mann-Whitney)')
for k in ['etco2', 'remi', 'ppf', 'mac', 'bis', 'bt']:
    a, b = D.loc[D.ins == 1, f'd_{k}'].dropna(), D.loc[D.ins == 0, f'd_{k}'].dropna()
    if len(a) < 20: continue
    L.append(f'   {k:6s} ins {a.median():+.2f} [{a.quantile(.25):+.2f},{a.quantile(.75):+.2f}] n={len(a)} | open {b.median():+.2f} '
             f'[{b.quantile(.25):+.2f},{b.quantile(.75):+.2f}] n={len(b)} | p={stats.mannwhitneyu(a, b).pvalue:.2g}')
L.append(f'   vasopressor infusion active in [-15,+15] min: ins {D.loc[D.ins==1,"vaso"].mean():.1%}, open {D.loc[D.ins==0,"vaso"].mean():.1%}')

L.append('\n2) Does adjusting for co-interventions explain the insufflation SBP rise? (DiD on SBP change, OLS HC3)')
base = 'sbp ~ ins + age + C(sex) + bmi + C(asa) + base_sbp'
DD = D.dropna(subset=['sbp', 'age', 'bmi', 'asa', 'base_sbp', 'd_etco2', 'd_mac', 'd_bis']).copy()
DD['d_remi0'] = DD.d_remi.fillna(0); DD['has_remi'] = DD.d_remi.notna().astype(int)
for name, f in [('base', base), ('+ dEtCO2', base + ' + d_etco2'), ('+ dEtCO2 + dMAC + dBIS + dRemi + vaso', base + ' + d_etco2 + d_mac + d_bis + d_remi0 + has_remi + vaso')]:
    m = smf.ols(f, DD).fit(cov_type='HC3'); ci = m.conf_int().loc['ins']
    L.append(f'   {name:42s} DiD SBP {m.params.ins:+.1f} [{ci[0]:+.1f},{ci[1]:+.1f}] (n={int(m.nobs)})' +
             (f'; dEtCO2 coef {m.params.d_etco2:+.2f}/mmHg p={m.pvalues.d_etco2:.2g}' if 'd_etco2' in f else ''))

L.append('\n3) Do co-interventions alter M2 performance? (insufflated cases)')
I = DD[DD.ins == 1].dropna(subset=['me_m2', 'd_ref', 'd_m2'])
m = smf.ols('me_m2 ~ d_ref + d_etco2 + d_mac + d_bis + d_remi0 + has_remi + vaso', I).fit(cov_type='HC3')
L.append('   signed M2 error ~ actual dSBP + co-interventions: ' + ', '.join(f'{k} {m.params[k]:+.2f} (p={m.pvalues[k]:.2g})' for k in
         ['d_ref', 'd_etco2', 'd_mac', 'd_bis', 'd_remi0', 'vaso[T.True]'] if k in m.params))
for k, lab in [('d_etco2', 'EtCO2 change'), ('d_mac', 'MAC change'), ('d_bis', 'BIS change')]:
    q = pd.qcut(I[k], 3, labels=['low', 'mid', 'high'], duplicates='drop')
    parts = []
    for g, s in I.groupby(q, observed=True):
        sl = stats.linregress(s.d_ref, s.d_m2); w = stats.wilcoxon(s.mae_m2, s.mae_ea_curve).pvalue
        parts.append(f'{g}: slope {sl.slope:.2f}, M2 {s.mae_m2.median():.1f} vs EA {s.mae_ea_curve.median():.1f} (p={w:.2g})')
    L.append(f'   tertiles of {lab}: ' + ' | '.join(parts))
for v, s in I.groupby('vaso'):
    sl = stats.linregress(s.d_ref, s.d_m2)
    L.append(f'   vasopressor infusion={v}: n={len(s)}, slope {sl.slope:.2f}, M2 MAE {s.mae_m2.median():.1f} vs EA {s.mae_ea_curve.median():.1f}')

L.append('\n4) Position (case-level, insufflated)')
for pos, s in D[D.ins == 1].dropna(subset=['d_ref', 'd_m2']).groupby('position'):
    if len(s) < 15: continue
    sl = stats.linregress(s.d_ref, s.d_m2)
    L.append(f'   {pos:24s} n={len(s):3d} | SBP rise (H1) {s.sbp.median():+.1f} | M2 slope {sl.slope:.2f} | M2 MAE {s.mae_m2.median():.1f} vs EA {s.mae_ea_curve.median():.1f}')
txt = '\n'.join(L); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
