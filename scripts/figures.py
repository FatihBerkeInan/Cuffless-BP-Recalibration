"""Fig 1: reference SBP vs M2 estimate around the event, by group. Fig 2: H3b recalibration."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REF, EST, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1a1a19', '#6b6a63', '#e4e3dc'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
X = pd.read_parquet('results/full/bins.parquet'); T = pd.read_csv('results/full/H3_cases.csv')
X = X[X.caseid.isin(T.caseid)]
cal = X[X.bin.between(-900, -61)].groupby('caseid').sbp.mean()
X['d_ref'] = X.sbp - X.caseid.map(cal); X['d_m2'] = X.m2 - X.caseid.map(cal)
fig, ax = plt.subplots(1, 3, figsize=(6.85, 2.6), sharey=True)
for a, (g, title) in zip(ax, [('robotic', 'Robotic'), ('lap', 'Laparoscopic'), ('open', 'Open (pseudo-event)')]):
    s = X[(X.group == g) & X.bin.between(-900, 1770)].groupby('bin')[['d_ref', 'd_m2']]
    m, se = s.mean(), s.std() / np.sqrt(s.count())
    t = m.index / 60
    for k, c, lab in [('d_ref', REF, 'Arterial line'), ('d_m2', EST, 'PPG model (M2)')]:
        a.fill_between(t, m[k] - 1.96 * se[k], m[k] + 1.96 * se[k], color=c, alpha=.18, lw=0)
        a.plot(t, m[k], color=c, lw=1.6, ls='-' if k == 'd_ref' else '--')
        pass
    a.axvline(0, color=MUTED, lw=1, ls=':'); a.axhline(0, color=GRID, lw=1, zorder=0)
    a.axvspan(-15, -1, color=GRID, alpha=.5, lw=0)
    a.set_title(f'{title} (n={T[T.group == g].shape[0]})', fontsize=8, color=INK, loc='left')
    a.set_xlabel('Minutes from insufflation'); a.grid(axis='y', color=GRID, lw=.6)
ax[0].set_ylabel('SBP change from calibration (mmHg)')
ax[0].text(-14.5, ax[0].get_ylim()[1] * .9, 'calibration', color=MUTED, fontsize=8)
fig.legend(handles=[plt.Line2D([], [], color=REF, lw=1.6, label='Arterial line (reference)'), plt.Line2D([], [], color=EST, lw=1.6, ls='--', label='PPG estimate (M2), calibrated -15 to -1 min')],
           frameon=False, fontsize=8, loc='upper center', ncol=2, bbox_to_anchor=(.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, .93)); fig.subplots_adjust(wspace=.15); plt.savefig('figures/fig1_timecourse.png', dpi=300); plt.savefig('figures/fig1_timecourse.pdf')

b = T[T.group != 'open'][['late_norecal_m2', 'late_event_m2', 'late_random_m2']].dropna()
fig, a = plt.subplots(figsize=(4.2, 2.6))
labs = ['No recalibration', 'Random-timed cuff', 'Event-timed cuff']; cols = ['late_norecal_m2', 'late_random_m2', 'late_event_m2']
for i, c in enumerate(cols):
    q = b[c].quantile([.25, .5, .75])
    a.plot([q[.25], q[.75]], [i, i], color=REF, lw=2); a.plot(q[.5], i, 'o', color=REF, ms=8, mec='white', mew=2)
    a.text(q[.75] + .4, i, f'{q[.5]:.1f}', va='center', color=INK, fontsize=8)
a.set_yticks(range(3)); a.set_yticklabels(labs); a.set_xlabel('SBP MAE, +5 to +15 min (mmHg)\nmedian and IQR, insufflated cases (n=%d)' % len(b))
a.grid(axis='x', color=GRID, lw=.6); plt.tight_layout(); plt.savefig('figures/fig2_recal.png', dpi=200); plt.savefig('figures/fig2_recal.pdf')
