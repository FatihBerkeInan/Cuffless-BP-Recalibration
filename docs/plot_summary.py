"""Render the portfolio comparison from published aggregate summary CSVs.

Run from the repository root: python docs/plot_summary.py
Requires pandas and matplotlib, both listed in requirements.txt.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / 'docs/summary/recalibration.csv').set_index('strategy')
    keys = ['per10', 'ppg+event', 'per5']
    labels = ['Routine: every 10 min', 'PPG + ventilator trigger', 'Routine: every 5 min']
    colors = ['#8295AB', '#008F83', '#376CB0']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={'width_ratios': [1.1, 1]})
    fig.patch.set_facecolor('#F6F8FB')
    for ax, column, title, limit in zip(
            axes, ['sbp_mae_mmHg', 'mean_recalibration_readings'],
            ['SBP estimation error', 'Cuff readings per case'], [13, 10]):
        ax.set_facecolor('#F6F8FB')
        values = data.loc[keys, column].to_numpy()
        ax.barh(range(3), values, color=colors, height=.42)
        for y, value in enumerate(values):
            ax.text(value + .22, y, f'{value:.1f}', va='center', weight='bold', color='#14283F')
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_yticks(range(3), labels if ax is axes[0] else [''] * 3)
        ax.tick_params(axis='y', length=0, pad=12, labelcolor='#14283F')
        ax.tick_params(axis='x', length=0, labelcolor='#617186')
        ax.xaxis.grid(True, color='#DEE5ED', linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc='left', weight='bold', fontsize=15, color='#14283F', pad=18)
        ax.set_xlabel('Median per-case MAE (mmHg)' if ax is axes[0]
                      else 'Mean over the 40-minute schedule window', color='#617186', fontsize=10, labelpad=12)
    fig.text(.035, .94, 'When to measure matters.', fontsize=24, weight='bold', color='#14283F')
    fig.text(.035, .865, 'Similar observed error with about 45% fewer recalibration readings',
             fontsize=13, color='#008F83')
    fig.text(.035, .055, 'Retrospective, post hoc comparison | 646 evaluable insufflated operations | Simulated cuff noise: SD 8.7 mmHg',
             fontsize=9, color='#617186')
    fig.text(.035, .02, 'PPG estimator M2 between readings; error evaluated +1 to +15 min after the detected event. No equivalence test is implied.',
             fontsize=9, color='#617186')
    fig.subplots_adjust(left=.235, right=.95, bottom=.235, top=.72, wspace=.30)
    fig.savefig(ROOT / 'docs/figures/recalibration-overview.png', dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == '__main__':
    main()
