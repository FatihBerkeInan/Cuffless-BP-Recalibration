"""Blinded review of insufflation detection. Same 50 random insufflated operations as the first check, plus 10 random open operations (no insufflation expected),
in random order. The page shows compliance and peak inspiratory pressure only: no detected time, operation type, case number, surgery start, or blood pressure."""
import json, numpy as np, pandas as pd, vitaldb
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent
v = pd.read_csv(A / 'results/full/validation50.csv')[['caseid', 't0']].assign(kind='insufflated')
c = pd.read_csv(A / 'results/full/cohort.csv'); o = c[c.group == 'open'].sample(10, random_state=2027)[['caseid', 't0']].assign(kind='open')
s = pd.concat([v, o]).merge(pd.read_csv(A / 'data/cases_flags.csv')[['caseid', 'opstart']], on='caseid'); rng = np.random.default_rng(31122026)
s = s.iloc[rng.permutation(len(s))].reset_index(drop=True); s['item'] = s.index + 1; s['start'] = s.opstart - 60 * rng.uniform(18, 32, len(s))   # random plot start hides where surgery begins
def load(r):
    x = vitaldb.load_case(int(r.caseid), ['Primus/COMPLIANCE', 'Primus/PIP_MBAR'], 10); i = np.arange(420) + int(r.start / 10); ok = (i >= 0) & (i < len(x)); y = np.full((420, 2), np.nan); y[ok] = x[i[ok]]; y[(y <= 0) | (y > 200)] = np.nan
    return [[None if np.isnan(z) else round(float(z), 1) for z in y[:, k]] for k in (0, 1)]
with ThreadPoolExecutor(8) as ex: X = list(ex.map(load, s.itertuples()))
s['detected_min'] = (s.t0 - s.start) / 60; assert s.detected_min[s.kind == 'insufflated'].between(5, 95).all(); print('in window (0-70 min):', s.detected_min[s.kind == 'insufflated'].between(0, 70).sum(), 'empty:', sum(all(z is None for z in q[0]) for q in X))
s.to_csv(H / 'answer_key_DO_NOT_OPEN.csv', index=False)
(H / 'review.html').write_text((H / 'template.html').read_text(encoding='utf8').replace('__DATA__', json.dumps(X)), encoding='utf8')
