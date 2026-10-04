"""C2 (post hoc, CHANGES_REQUIRED.md): does PPG add information beyond knowing that the event occurred?

Baselines (no PPG):
  CF       carry-forward: calibration-window mean SBP held constant
  EA-const event-aware: CF + group-mean SBP rise over [+1,+15] min learned on other folds
  EA-curve event-aware: CF + group-mean SBP change for each 30-s bin after the event (other folds)
PPG estimators: M2 (primary), M1, M0 (from bins.parquet / H3 pipeline), and
  M2-slope: M2 change rescaled by a cross-fitted attenuation correction (exploratory).
5-fold cross-fitting by case, stratified by group. Same cases and windows as the primary H3 analysis.
"""
import numpy as np, pandas as pd
from scipy import stats
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import analyze_full as A

R = 'results/full'; OUT = 'results/c2'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)
X = pd.read_parquet(f'{R}/bins.parquet')
T = pd.read_csv(f'{R}/H3_cases.csv')[['caseid', 'group']]
X = X[X.caseid.isin(T.caseid)].copy()

# M0 predictions as in the primary analysis (per-patient ridge on calibration window)
m0 = []
for cid, c in X.groupby('caseid'):
    cal = c[c.bin.between(-900, -61)]
    m0.append(A.ridge_pred(cal, c).rename('m0'))
X = X.join(pd.concat(m0))

cal = X[X.bin.between(-900, -61)].groupby('caseid').sbp.mean().rename('cal')
X = X.join(cal, on='caseid')
P = X[X.bin.between(60, 899)].copy()
P['d_ref'] = P.sbp - P.cal

# folds
T['fold'] = -1
for g, s in T.groupby('group'):
    T.loc[s.index, 'fold'] = rng.permutation(np.arange(len(s)) % 5)
P = P.merge(T[['caseid', 'fold']], on='caseid')
P['ins'] = P.group != 'open'

P['ea_const'] = np.nan; P['ea_curve'] = np.nan; P['m2_slope'] = np.nan
for f in range(5):
    tr, te = P[P.fold != f], P.fold == f
    for ins in [True, False]:
        trg = tr[tr.ins == ins]
        # case-level mean change, then mean over cases (each case weighs equally)
        const = trg.groupby('caseid').d_ref.mean().mean()
        curve = trg.groupby(['caseid', 'bin']).d_ref.mean().groupby('bin').mean()
        idx = te & (P.ins == ins)
        P.loc[idx, 'ea_const'] = P.loc[idx, 'cal'] + const
        P.loc[idx, 'ea_curve'] = P.loc[idx, 'cal'] + P.loc[idx, 'bin'].map(curve).fillna(const)
        # attenuation correction for M2: regress d_ref on d_m2 (case means) in training folds
        cm = trg.assign(d_m2=trg.m2 - trg.cal).groupby('caseid')[['d_ref', 'd_m2']].mean().dropna()
        b = np.polyfit(cm.d_m2, cm.d_ref, 1)
        P.loc[idx, 'm2_slope'] = P.loc[idx, 'cal'] + np.polyval(b, P.loc[idx, 'm2'] - P.loc[idx, 'cal'])
P['cf'] = P.cal

EST = ['cf', 'ea_const', 'ea_curve', 'm0', 'm1', 'm2', 'm2_slope']
P.to_parquet(f'{OUT}/post_bins_predictions.parquet')

# per-case metrics
rows = []
for cid, c in P.groupby('caseid'):
    r = dict(caseid=cid, group=c.group.iloc[0])
    for k in EST:
        e = (c[k] - c.sbp).dropna()
        r[f'mae_{k}'] = e.abs().mean(); r[f'me_{k}'] = e.mean(); r[f'rmse_{k}'] = np.sqrt((e ** 2).mean())
    r['d_ref'] = c.d_ref.mean(); r['d_m2'] = (c.m2 - c.cal).mean(); r['d_ea'] = (c.ea_const - c.cal).mean()
    rows.append(r)
C = pd.DataFrame(rows).dropna(subset=['mae_m2', 'mae_ea_curve'])
C.to_csv(f'{OUT}/case_metrics.csv', index=False)


def boot_diff(a, b, n=2000):
    d = (a - b).values; bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pitman_morgan(e1, e2):
    """Test equal variances of paired samples: corr(e1+e2, e1-e2) = 0."""
    r, p = stats.pearsonr(e1 + e2, e1 - e2); return r, p


lines = []
for gname, sel in [('insufflated', C.group != 'open'), ('open', C.group == 'open'), ('robotic', C.group == 'robotic')]:
    S = C[sel]
    lines.append(f'\n=== {gname} (n={len(S)}) ===')
    lines.append('median MAE: ' + ', '.join(f'{k} {S[f"mae_{k}"].median():.2f}' for k in EST))
    lines.append('mean ME +/- SD of case means: ' + ', '.join(f'{k} {S[f"me_{k}"].mean():+.1f}+/-{S[f"me_{k}"].std():.1f}' for k in EST))
    for ref in ['ea_curve', 'cf']:
        for k in ['m2', 'm1', 'm0', 'm2_slope']:
            m, lo, hi = boot_diff(S[f'rmse_{k}'], S[f'rmse_{ref}'])
            w = stats.wilcoxon(S[f'mae_{k}'], S[f'mae_{ref}']).pvalue
            tb = stats.ttest_rel(S[f'me_{k}'], S[f'me_{ref}']).pvalue
            pr, pp = pitman_morgan(S[f'me_{k}'].values, S[f'me_{ref}'].values)
            lines.append(f'{k} vs {ref}: dRMSE {m:+.2f} [{lo:+.2f},{hi:+.2f}]; MAE Wilcoxon p={w:.2g}; bias paired-t p={tb:.2g}; '
                         f'SD Pitman-Morgan r={pr:+.2f} p={pp:.2g}; M2 better in {(S[f"mae_{k}"] < S[f"mae_{ref}"]).mean()*100:.0f}% of cases')
    # individual tracking beyond the mean event effect
    dev_ref = S.d_ref - S.d_ref.mean(); dev_m2 = S.d_m2 - S.d_m2.mean()
    r, p = stats.spearmanr(dev_ref, dev_m2)
    lines.append(f'individual deviation from mean rise: Spearman(actual, M2) = {r:.2f} (p={p:.2g}); '
                 f'SD of actual case-mean change {S.d_ref.std():.1f} mmHg')
txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
