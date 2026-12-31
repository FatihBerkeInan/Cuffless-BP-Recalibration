from real_cuff_checks import *
D = pd.read_parquet(OUT / 'oof_predictions.parquet'); subj = D.groupby('case').subj.first(); M = ['hold','cuff_age','cuff_age_event','m2','m2_gain','morph','cuff_age_m2','ppg','ppg_event']
rows = []
for l, m in (('INS', (D.grp != 'open') & D.post), ('OPEN', (D.grp == 'open') & D.post)):
    E = casemae(D, D[M], m)
    for k in M: lo, hi = boot(E[k], subj); rows.append(dict(set=l, model=k, mae=E[k].mean(), lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(OUT / 'mae_ci.csv', index=False); print(pd.DataFrame(rows).round(2).to_string(index=False))
H = pd.read_csv(ROOT / 'results/full/H3_cases.csv'); C = pd.read_csv(ROOT / 'data/cases.csv')[['caseid', 'emop', 'opstart', 'opend']]; H = H.merge(C, on='caseid'); H['dur'] = (H.opend - H.opstart) / 60
H['ins'] = H.group != 'open'; H['cuffset'] = H.caseid.isin(D.case)
def q(s, d=0): return f'{s.median():.{d}f} ({s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f})'
for n, g in [('all ins', H[H.ins]), ('all open', H[~H.ins]), ('cuff ins', H[H.ins & H.cuffset]), ('cuff open', H[~H.ins & H.cuffset])]:
    print(n, len(g), 'age', q(g.age), 'male %.0f' % (100 * g.sex.isin(['M', 1, '1']).mean()), 'bmi', q(g.bmi, 1), 'asa3 %.0f' % (100 * (g.asa >= 3).mean()), 'emop %.1f' % (100 * g.emop.mean()), 'sbp', q(g.base_sbp), 'dur', q(g.dur), 'robotic', (g.group == 'robotic').sum(), 'dsbp', q(g.dsbp))
print(H.sex.unique()[:4], H.asa.isna().groupby(H.group).mean())
