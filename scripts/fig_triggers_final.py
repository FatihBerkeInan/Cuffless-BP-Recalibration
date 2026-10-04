"""Main Fig. 3: SBP error vs cuff readings, insufflated cases, real-time ventilator detector, realistic cuff noise
(within-subject SD 8.7 mmHg; C4 part B), post-event window [+1,+15] min."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REF, EST, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1a1a19', '#6b6a63', '#e4e3dc'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
B = pd.read_csv('results/c4/partB_cases.csv'); B = B[(B.model == 'within') & (B.group != 'open')]
C = pd.read_csv('results/c1_online/case_results.csv'); C = C[C.group != 'open']
n = {'none': 0, 'event': C.n_event.mean(), 'rand_event': C.n_event.mean(), 'ppg': C.n_ppg.mean(),
     'ppg+event': C['n_ppg+event'].mean(), 'per10': 4, 'per10+event': C['n_per10+event'].mean(), 'per5': 8}
lab = {'none': 'Initial calibration only', 'event': 'Ventilator event', 'rand_event': 'Random time',
       'ppg': 'PPG trigger', 'ppg+event': 'PPG trigger + ventilator event', 'per10': 'Routine, every 10 min',
       'per10+event': 'Every 10 min + ventilator event', 'per5': 'Routine, every 5 min'}
pos = {'none': (0.12, 12.05), 'rand_event': (1.12, 13.45), 'event': (1.12, 10.35), 'ppg': (1.95, 9.35),
       'per10': (4.15, 10.8), 'ppg+event': (3.2, 8.2), 'per10+event': (5.15, 9.6), 'per5': (6.85, 8.35)}
fig, ax = plt.subplots(figsize=(6.85, 3.9))
for s, l in lab.items():
    x, y = n[s], B[s].median()
    if s + '_cuffonly' in B:
        yc = B[s + '_cuffonly'].median(); ax.plot([x, x], [y, yc], color=GRID, lw=1, zorder=1)
        ax.plot(x, yc, 's', color=EST, ms=6, mec='white', mew=1.2, zorder=3)
    ax.plot(x, y, 'o', color=REF, ms=8, mec='white', mew=1.5, zorder=4)
    ax.text(*pos[s], l, fontsize=8, color=INK, va='center', ha='left')
ax.set_xlabel('Cuff readings per case in the 40-min window (mean)')
ax.set_ylabel('SBP MAE, +1 to +15 min after insufflation\n(mmHg, median)')
ax.set_xlim(-0.4, 9.5); ax.set_ylim(7.8, 24.8); ax.grid(axis='y', color=GRID, lw=.6)
ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=REF, label='PPG estimate (M2) between cuff readings'),
                   plt.Line2D([], [], marker='s', ls='', color=EST, label='Cuff readings only (last value held)')],
          frameon=False, fontsize=8, loc='upper right')
plt.tight_layout(); plt.savefig('figures/fig3_triggers_final.png', dpi=200); plt.savefig('figures/fig3_triggers_final.pdf')
print({s: round(B[s].median(), 2) for s in lab})
