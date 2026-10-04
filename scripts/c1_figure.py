"""Fig: error vs number of cuff readings per strategy (insufflated cases, post-event window [+1,+15] min)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REF, EST, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1a1a19', '#6b6a63', '#e4e3dc'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
D = pd.read_csv('results/c1/case_results.csv'); d = D[D.group != 'open']
lab = {'none': 'Initial calibration only', 'event': 'Ventilator event', 'rand_event': 'Random (1)', 'ppg': 'PPG trigger',
       'rand_ppg': 'Random (matched to PPG)', 'pelt1': 'Oracle, best single', 'pelt': 'Oracle, all change points',
       'per10': 'Routine every 10 min', 'per10+event': 'Every 10 min + event', 'per5': 'Routine every 5 min'}
n = lambda s: d[f"n_{s[5:]}"].mean() if s.startswith('rand') else d[f'n_{s}'].mean()
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for s, l in lab.items():
    x, y = n(s), d[f'{s}_post'].median()
    ax.plot(x, y, 'o', color=REF, ms=8, mec='white', mew=1.5, zorder=3)
    dx = {'none': (0.12, -0.45), 'rand_event': (0.12, 0.45), 'event': (0.12, 0.35), 'pelt1': (0.12, -0.45), 'pelt': (-0.1, 0.55), 'ppg': (0.12, -0.45), 'rand_ppg': (0.12, 0.1)}.get(s, (0.12, 0))
    ax.text(x + dx[0], y + dx[1], l, fontsize=7.5, color=INK, va='center')
    if f'{s}_cuffonly_post' in d:
        yc = d[f'{s}_cuffonly_post'].median()
        ax.plot(x, yc, 's', color=EST, ms=6, mec='white', mew=1.2, zorder=3); ax.plot([x, x], [y, yc], color=GRID, lw=1, zorder=1)
ax.set_xlabel('Cuff readings per case in the 40-min window (mean)'); ax.set_ylabel('SBP MAE, +1 to +15 min (mmHg, median)')
ax.grid(axis='y', color=GRID, lw=.6); ax.set_xlim(-0.3, 10.5)
ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=REF, label='PPG model (M2) + cuff readings'),
                   plt.Line2D([], [], marker='s', ls='', color=EST, label='Cuff readings only (hold last value)')],
          frameon=False, fontsize=7.5, loc='upper right')
plt.tight_layout(); plt.savefig('figures/fig3_triggers.png', dpi=200); plt.savefig('figures/fig3_triggers.pdf')
