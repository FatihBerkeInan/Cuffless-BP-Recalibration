"""Post hoc (2026-12-31): recorded-cuff result by patient sex, from the saved out-of-fold predictions (no refitting). Run real_cuff_checks.py main first."""
import numpy as np, pandas as pd
from real_cuff_checks import ROOT, OUT, casemae, boot
D = pd.read_parquet(OUT / 'oof_predictions.parquet'); s = pd.read_csv(ROOT / 'results/full/H3_cases.csv').set_index('caseid').sex; subj = D.groupby('case').subj.first(); rows = []
for g, m in (('Insufflated', D.grp != 'open'), ('Open', D.grp == 'open')):
    M = casemae(D, D[['hold', 'cuff_age_event', 'm2', 'ppg']], m & D.post); z = s.reindex(M.index); assert z.isin(['F', 'M']).all()
    for v in 'FM':
        q = M[z == v]; d = q.ppg - q.cuff_age_event; lo, hi = boot(d, subj); rows.append(dict(cohort=g, sex=v, n=len(q), **q.mean(), diff=d.mean(), lo=lo, hi=hi))
R = pd.DataFrame(rows); R.to_csv(OUT / 'sex_subgroup.csv', index=False); print(R.round(2).to_string(index=False))
