"""Feasibility probe: do ventilator/capnography numerics show a clear pneumoperitoneum step?"""
import sys, pandas as pd, numpy as np, vitaldb, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('data/cases_flags.csv')
r = d[(d.approach == 'Robotic') & d.full]
ids = list(r[r.opname == 'Radical prostatectomy'].caseid[:4]) + list(r[r.opname == 'Distal gastrectomy'].caseid[:2]) \
    + list(d[(d.approach == 'Videoscopic') & d.full & (d.opname == 'Cholecystectomy')].caseid[:2])
trks = ['Primus/COMPLIANCE', 'Primus/PIP_MBAR', 'Primus/ETCO2', 'Solar8000/ART_MBP', 'Solar8000/HR']
fig, ax = plt.subplots(len(ids), 1, figsize=(12, 2.6 * len(ids)))
for a, cid in zip(ax, ids):
    x = vitaldb.load_case(int(cid), trks, 10)
    row = d[d.caseid == cid].iloc[0]
    t = np.arange(len(x)) * 10 / 60
    for j, n in enumerate(trks):
        y = pd.Series(x[:, j]).interpolate(limit=30).values
        a.plot(t, y, label=n.split('/')[1], lw=.8)
    for k in ['opstart', 'opend']:
        a.axvline(row[k] / 60, color='k', ls='--', lw=.6)
    a.set_title(f"case {cid} {row.approach} {row.opname} ({row.position})", fontsize=9); a.set_ylim(0, 150)
ax[0].legend(ncol=5, fontsize=7)
ax[-1].set_xlabel('min from case start'); plt.tight_layout(); plt.savefig('results/feasibility/insufflation_probe.png', dpi=80)
print(ids)
