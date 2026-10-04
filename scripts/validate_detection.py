"""Visual validation montage: compliance/PIP/EtCO2 around opstart with detected insufflation (red) and desufflation (blue)."""
import pandas as pd, numpy as np, vitaldb, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = pd.read_csv('results/feasibility/insufflation_detect.csv')
r['ok'] = (r.ins_rel > 0.2) & (r.pip_rise > 3)
rng = np.random.default_rng(7)
pick = pd.concat([r[r.ok & (r.approach == 'Robotic')].sample(16, random_state=7),
                  r[r.ok & (r.approach == 'Videoscopic')].sample(24, random_state=7),
                  r[~r.ok].sample(10, random_state=7)])
pick.to_csv('results/feasibility/validation_sample.csv', index=False)
for page in range(0, len(pick), 25):
    sub = pick.iloc[page:page + 25]
    fig, ax = plt.subplots(5, 5, figsize=(20, 14)); ax = ax.ravel()
    for a, (_, row) in zip(ax, sub.iterrows()):
        x = vitaldb.load_case(int(row.caseid), ['Primus/COMPLIANCE', 'Primus/PIP_MBAR', 'Primus/ETCO2'], 10)
        t = np.arange(len(x)) * 10 / 60
        for j, c in enumerate(['C', 'PIP', 'EtCO2']): a.plot(t, x[:, j], lw=.7, label=c)
        a.axvline(row.opstart / 60, color='k', ls=':')
        if row.ok or np.isfinite(row.ins_t): a.axvline(row.ins_t / 60, color='r' if row.ok else 'orange')
        if np.isfinite(row.des_t): a.axvline(row.des_t / 60, color='b')
        a.set_ylim(0, 100); a.set_title(f"{row.caseid} {row.approach[:3]} {row.opname[:22]} ok={row.ok}", fontsize=8)
    ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(f'results/feasibility/validation_{page//25}.png', dpi=55)
