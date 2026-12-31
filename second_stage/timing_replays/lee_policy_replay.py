"""Compare Lee et al. trigger rules on the existing M2 archive with recorded arterial BP updates."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

START, END = -600, 1800
SCORE_START, SCORE_END = 60, 900
BIN_SECONDS = 30
THRESHOLDS = (5, 8, 10, 15, 20, 30)
REFRACTORY_TIMES = (60, 300)
GAINS = (np.inf, 1600.0, 400.0, 100.0)
PERIODS = (180, 300, 600, 900, 1800, 3600)


@dataclass(frozen=True)
class Policy:
    kind: str
    threshold: int = 0
    refractory: int = 0
    interval: int = 0

    def name(self):
        if self.kind == 'periodic':
            return f'periodic_{self.interval // 60}min'
        return f'{self.kind}_{self.threshold}mmHg_{self.refractory}s'


def replay(times, raw, arterial, policy, event=np.inf, gain_values=GAINS):
    """Score first. Only then can a requested reading become the new reference."""
    error = np.empty((len(gain_values), len(times) - 1))
    updates = []
    anchor = 0
    sum_xx = sum_xy = 0.0
    gains = np.array(gain_values, dtype=float)
    finite_gains = np.flatnonzero(np.isfinite(gains))
    for i, time in enumerate(times[1:], 1):
        elapsed = time - times[anchor]
        ppg_change = raw[i] - raw[anchor]
        reconstructed = arterial[anchor] + ppg_change
        error[:, i - 1] = reconstructed - arterial[i]
        for index in finite_gains:
            error[index, i - 1] += ppg_change * (sum_xy - sum_xx) / (sum_xx + gains[index])
        periodic = bool(policy.interval and elapsed >= policy.interval)
        ppg = bool(policy.threshold and elapsed >= policy.refractory and abs(ppg_change) >= policy.threshold)
        vent = time >= event
        if vent:
            event = np.inf
        if i < len(times) - 1 and (periodic or ppg or vent):
            sum_xx += ppg_change ** 2
            sum_xy += ppg_change * (arterial[i] - arterial[anchor])
            anchor = i
            updates.append(time)
    return error, np.asarray(updates)


def summarize(frame, name):
    return {
        'policy': name,
        'cases': len(frame),
        'requests_per_case': frame.updates.mean(),
        'updates_in_scoring_window_per_case': frame.updates_post.mean(),
        'segment_weighted_post_mae': frame.post_sae.sum() / frame.post_n.sum(),
        'mean_case_post_mae': (frame.post_sae / frame.post_n).mean(),
        'median_case_post_mae': (frame.post_sae / frame.post_n).median(),
        'segment_weighted_whole_replay_mae': frame.all_sae.sum() / frame.all_n.sum(),
    }


def candidates():
    periodic = [Policy('periodic', interval=period) for period in PERIODS]
    trigger = [Policy(kind, threshold, refractory, 1800 if kind == 'hybrid' else 0)
               for kind in ('threshold', 'hybrid')
               for threshold in THRESHOLDS for refractory in REFRACTORY_TIMES]
    return periodic, trigger


def score_cases(study_root):
    root = study_root / 'results'
    predictions = pd.read_parquet(root / 'full/bins.parquet', columns=['caseid', 'group', 'bin', 'm2_c20', 'sbp'])
    cohort = pd.read_csv(root / 'full/cohort.csv').set_index('caseid')
    eligible = pd.read_csv(root / 'full/H3_cases.csv').caseid
    events = pd.read_csv(root / 'online/online_detections.csv').set_index('caseid')
    cues = (events['det_0.2_3.0'] - events.t0 + 60).to_dict()
    policies = sum(candidates(), [])
    rows = []
    cases = predictions.loc[predictions.group.ne('open') & predictions.caseid.isin(eligible)]
    for cid, case in cases.groupby('caseid'):
        valid = case[case.bin.between(START, END - BIN_SECONDS)].dropna().sort_values('bin')
        if valid.empty:
            continue
        times = valid.bin.to_numpy() + BIN_SECONDS
        raw, arterial = valid.m2_c20.to_numpy(), valid.sbp.to_numpy()
        post = (times[1:] >= SCORE_START + BIN_SECONDS) & (times[1:] <= SCORE_END)
        if times[0] > START + 120 or post.sum() < 5:
            continue
        event = cues.get(cid, np.inf)
        event = event if np.isfinite(event) and times[0] < event <= times[-1] else np.inf
        for policy in policies:
            for uses_vent in (False, True):
                error, updates = replay(times, raw, arterial, policy, event if uses_vent else np.inf)
                for gain, trace in zip(GAINS, np.abs(error)):
                    rows.append({
                        'caseid': cid, 'subjectid': cohort.at[cid, 'subjectid'],
                        'kind': policy.kind, 'base': policy.name(), 'vent': uses_vent,
                        'gain': gain, 'updates': len(updates),
                        'updates_post': ((updates >= SCORE_START + BIN_SECONDS) & (updates <= SCORE_END)).sum(),
                        'post_n': post.sum(), 'post_sae': trace[post].sum(),
                        'all_n': len(trace), 'all_sae': trace.sum(),
                    })
    return pd.DataFrame(rows)


def crossfit(metrics, period):
    unique = sorted(metrics.subjectid.unique())
    fold_map = {subject: index % 5 for index, subject in enumerate(unique)}
    m = metrics.assign(fold=metrics.subjectid.map(fold_map))
    by = ['kind', 'base', 'vent', 'gain']
    baseline = m[m.base.eq(f'periodic_{period}min') & ~m.vent & np.isinf(m.gain)]
    choices = []
    tests = [baseline.assign(selected_family='fixed')]
    for fold in range(5):
        mean_schedule = baseline.loc[baseline.fold.ne(fold), 'updates'].mean()
        tune = m[m.fold.ne(fold)].groupby(by, as_index=False).agg(
            requests=('updates', 'mean'), abs_errors=('post_sae', 'sum'), segments=('post_n', 'sum'))
        tune['error'] = tune.abs_errors / tune.segments
        eligible = tune[tune.requests <= mean_schedule * 1.05 + 1e-9]
        for uses_vent, family in [(False, 'No ventilator'), (True, 'Ventilator informed')]:
            options = eligible[eligible.vent.eq(uses_vent)]
            pick = options.sort_values(['error', 'requests', 'base', 'gain']).iloc[0]
            test = m[m.fold.eq(fold) & m.base.eq(pick.base) & m.vent.eq(uses_vent) & m.gain.eq(pick.gain)]
            tests.append(test.assign(selected_family=family))
            choices.append(dict(reference_minutes=period, fold=fold, family=family, rule=pick.base,
                                gain_prior=pick.gain, training_requests_per_case=pick.requests,
                                training_budget=mean_schedule, heldout_cases=len(test)))
    return pd.concat(tests, ignore_index=True), pd.DataFrame(choices)


def paired_interval(a, b):
    keys = ['subjectid', 'caseid']
    paired = a.set_index(keys)[['post_sae', 'post_n']].join(
        b.set_index(keys)[['post_sae', 'post_n']], how='inner', rsuffix='_b')
    if len(paired) != len(a) or len(paired) != len(b) or not (paired.post_n == paired.post_n_b).all():
        raise ValueError('Policies must be scored on identical bins')
    clusters = paired.assign(delta=paired.post_sae - paired.post_sae_b).groupby(level='subjectid')[
        ['delta', 'post_n']].sum().to_numpy()
    rng = np.random.default_rng(3713)
    draw = clusters[rng.integers(0, len(clusters), size=(5000, len(clusters)))].sum(axis=1)
    lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
    return len(paired), clusters[:, 0].sum() / clusters[:, 1].sum(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    m = score_cases(args.study_root)
    overview, comparisons, chosen = [], [], []
    for period in (15, 10, 5):
        scores, picks = crossfit(m, period)
        chosen.append(picks)
        groups = dict(tuple(scores.groupby('selected_family')))
        overview.extend(dict(summarize(frame, name), reference_minutes=period) for name, frame in groups.items())
        for a, b in [('No ventilator', 'fixed'), ('Ventilator informed', 'No ventilator'), ('Ventilator informed', 'fixed')]:
            n, diff, lo, hi = paired_interval(groups[a], groups[b])
            comparisons.append({'reference_minutes': period, 'policy': a, 'comparator': b, 'paired_cases': n,
                                'post_mae_difference': diff, 'ci95_low': lo, 'ci95_high': hi})
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in [('lee_policy_replay', pd.DataFrame(overview)), ('paired_differences', pd.DataFrame(comparisons)),
                        ('heldout_fold_rules', pd.concat(chosen, ignore_index=True))]:
        table.to_csv(args.output / f'{name}.csv', index=False)
        print(name)
        print(table.round(5).to_string(index=False))


if __name__ == '__main__':
    main()

