"""Exploratory: when should the cuff reading be taken after real-time insufflation detection?
Reading at detection + {0..5} min; event-only and PPG(10 mmHg)+event. Same machinery as c1_trigger_comparison (v2)."""
import numpy as np, pandas as pd, importlib.util, sys, types
src = open('scripts/c1_trigger_comparison.py').read()
head = src[:src.index('rows = []')]                       # definitions only, no main loop
mod = types.ModuleType('c1'); exec(head, mod.__dict__)
X, ON = mod.X, mod.ON
det = (ON['det_0.2_3.0'] - ON.t0).to_dict()
rows = []
for cid, c in X.groupby('caseid'):
    c = c.sort_values('bin'); g = c.group.iloc[0]
    if g == 'open' or not np.isfinite(det.get(cid, np.nan)): continue
    if len(c[c.bin.between(-1200, -601)].dropna(subset=['sbp', 'm2_c20'])) < 5: continue
    pp = mod.ppg_times(c); r = dict(caseid=cid, group=g)
    for dl in [0, 60, 120, 180, 240, 300]:
        rng = np.random.default_rng(int(cid)); t = det[cid] + dl
        b, ref, pred = mod.run(c, [t], rng, True); r[f'ev_{dl}'] = mod.mae(b, ref, pred, 60, 900)
        rng = np.random.default_rng(int(cid))
        b, ref, pred = mod.run(c, sorted(set(pp) | {t}), rng, True); r[f'pe_{dl}'] = mod.mae(b, ref, pred, 60, 900)
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv('results/c1_online/delay_sensitivity.csv', index=False)
out = 'reading delay after detection (min): ' + ', '.join(f'{dl//60}: event {D[f"ev_{dl}"].median():.2f} / ppg+event {D[f"pe_{dl}"].median():.2f}' for dl in [0, 60, 120, 180, 240, 300])
print(f'n={len(D)}'); print(out); open('results/c1_online/delay_sensitivity.txt', 'w').write(out)
