"""Plan §2: visual check of 50 random confirmatory insufflation detections."""
import pandas as pd, numpy as np, vitaldb, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = pd.read_csv('results/full/cohort.csv'); d = pd.read_csv('data/cases_flags.csv').set_index('caseid')
s = c[c.group != 'open'].sample(50, random_state=11); s.to_csv('results/full/validation50.csv', index=False)
for page in range(2):
    sub = s.iloc[page * 25:(page + 1) * 25]
    fig, ax = plt.subplots(5, 5, figsize=(20, 13)); ax = ax.ravel()
    for k, (a, (_, r)) in enumerate(zip(ax, sub.iterrows())):
        x = vitaldb.load_case(int(r.caseid), ['Primus/COMPLIANCE', 'Primus/PIP_MBAR', 'Solar8000/ART_MBP'], 10)
        t = np.arange(len(x)) * 10 / 60 - r.t0 / 60
        for j in range(3): a.plot(t, x[:, j], lw=.7)
        a.axvline(0, color='r'); a.axvline((d.loc[r.caseid, 'opstart'] - r.t0) / 60, color='k', ls=':')
        a.set_xlim(-40, 40); a.set_ylim(0, 130); a.set_title(f"#{page*25+k} {r.caseid} {r.group} {r.opname[:20]}", fontsize=8)
    plt.tight_layout(); plt.savefig(f'results/full/validation50_{page}.png', dpi=55)
