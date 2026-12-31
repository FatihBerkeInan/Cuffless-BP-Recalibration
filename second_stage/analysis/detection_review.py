"""Post hoc (2026-12-31): aggregate result of the blinded human review of 50 detections, and the recorded-cuff result by size of the ventilator step.
Large step: the stricter detection rule of the analysis plan (compliance fall > 30%, PIP rise > 5 mbar). Models were not refitted."""
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
from real_cuff_checks import ROOT, OUT, casemae, boot
m = pd.read_csv(ROOT / 'human_review/human_review_scored.csv'); i, o = m[m.kind == 'insufflated'], m[m.kind == 'open']; d = (i.marked_min - i.detected_min).abs(); k = int(d.notna().sum()); lo, hi = proportion_confint(k, len(i), method='wilson')
pd.DataFrame([('detections reviewed', len(i)), ('step marked', k), ('marked, clear', (i.answer == 'clear').sum()), ('marked, unsure', (i.answer == 'unsure').sum()), ('no step seen', (i.answer == 'none').sum()), ('marked, % (Wilson CI low)', 100 * lo), ('marked, % (Wilson CI high)', 100 * hi), ('largest absolute difference, min', d.max()), ('median absolute difference, min', d.median()), ('open operations shown', len(o)), ('open operations, no step seen', (o.answer == 'none').sum())], columns=['measure', 'value']).round(2).to_csv(OUT / 'detection_review.csv', index=False)
D = pd.read_parquet(OUT / 'oof_predictions.parquet'); subj = D.groupby('case').subj.first(); s = pd.read_csv(ROOT / 'results/full/cohort.csv').set_index('caseid').strict
M = casemae(D, D[['hold', 'cuff_age_event', 'm2', 'ppg']], (D.grp != 'open') & D.post); z = s.reindex(M.index).astype(bool); rows = []
for n, w in (('large', z), ('small', ~z)): q = M[w]; e = q.ppg - q.cuff_age_event; a, b = boot(e, subj); rows.append(dict(step=n, n=len(q), **q.mean(), diff=e.mean(), lo=a, hi=b))
pd.DataFrame(rows).to_csv(OUT / 'step_size_subgroup.csv', index=False); print(pd.read_csv(OUT / 'detection_review.csv').to_string(index=False)); print(pd.DataFrame(rows).round(3).to_string(index=False))
