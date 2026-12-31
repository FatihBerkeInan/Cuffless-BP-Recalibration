from pathlib import Path
import argparse

import numpy as np
import pandas as pd

START, END = -600, 1800
SCORE_START, SCORE_END = 60, 900
BIN_SECONDS = 30
LEE_CASES = [1, 4, 5, 7, 10, 13, 16, 17, 19, 20, 22, 24, 25, 26, 27, 28, 29]
THRESHOLDS = np.arange(4, 16.5, 0.5)
PHASES = (0, 0.25, 0.5, 0.75)


def ppg_requests(bin_starts, predictions, initial_signal, threshold):
    """Use the manuscript trigger: median of two bins, two crossings, five-minute refractory time."""
    recent = pd.Series(predictions).rolling(2, min_periods=1).median().to_numpy()
    requests = []
    crossings = 0
    anchor = initial_signal
    last = -np.inf
    for start, smooth, raw in zip(bin_starts, recent, predictions):
        if not np.isfinite(smooth):
            continue
        crossings = crossings + 1 if abs(smooth - anchor) >= threshold else 0
        if crossings >= 2 and start - last >= 300:
            request = start + BIN_SECONDS
            if request >= END:
                break
            requests.append(request)
            last, crossings = request, 0
            anchor = raw if np.isfinite(raw) else smooth
    return requests


def score_replay(times, reference, predicted, requests, initial_offset):
    """Compare the estimate before each update, then anchor subsequent estimates to real ART."""
    requests = sorted(set(t for t in requests if START <= t < END))
    valid = np.flatnonzero(np.isfinite(reference) & np.isfinite(predicted))
    available = times[valid]
    offsets = {j: reference[j] - predicted[j] for t in requests
               if (k := np.searchsorted(available, t)) < len(valid)
               and available[k] - t <= 60 and available[k] < END
               for j in [valid[k]]}
    offset = initial_offset
    errors = []
    for j in valid:
        if SCORE_START + BIN_SECONDS <= times[j] <= SCORE_END:
            errors.append(abs(predicted[j] + offset - reference[j]))
        if j in offsets:
            offset = offsets[j]
    return np.mean(errors), len(requests), len(offsets), sum(SCORE_START + BIN_SECONDS <= times[j] <= SCORE_END for j in offsets)


def periodic(interval, phase):
    return np.arange(START + phase * interval, END, interval)


def spread_requests(count):
    return [periodic((END - START) / count, phase) if count else [] for phase in PHASES]


def advance_next_request(times, event):
    """Use the event to advance the next scheduled request without adding one."""
    times = times.copy()
    if event:
        i = np.searchsorted(times, event[0])
        if i < len(times):
            times[i] = event[0]
    return times


def compare_case(case, event_time):
    z = case.sort_values('bin')
    valid = z[['sbp', 'm2_c20']].notna().all(axis=1)
    baseline = z.loc[valid & z.bin.between(-1200, -630), 'm2_c20']
    initial = z.loc[valid & z.bin.between(-900, -870)].head(1)
    e = z.loc[z.bin.between(START, END - BIN_SECONDS)]
    times = e.bin.to_numpy() + BIN_SECONDS
    reference = e.sbp.to_numpy()
    predictions = e.m2_c20.to_numpy()
    common = np.isfinite(reference) & np.isfinite(predictions) & (times >= SCORE_START + BIN_SECONDS) & (times <= SCORE_END)
    if len(baseline) < 5 or initial.empty or common.sum() < 5:
        return None
    initial_offset = float((initial.sbp - initial.m2_c20).iloc[0])
    initial_signal = float(baseline.mean())
    event = [event_time] if np.isfinite(event_time) and START <= event_time < END else []
    schedule = {
        'initial_only': [[]],
        'vent_only': [event],
        **{f'ppg_{t:g}': [ppg_requests(e.bin.to_numpy(), predictions, initial_signal, t)] for t in THRESHOLDS},
        **{f'periodic_{minutes}min': [periodic(minutes * 60, phase) for phase in PHASES] for minutes in (5, 10, 15)},
    }
    combined = sorted(set(schedule['ppg_10'][0] + event))
    schedule['ppg_10_plus_vent'] = [combined]
    schedule['periodic_count_matched'] = spread_requests(len(combined))
    schedule['periodic_ppg_count_matched'] = spread_requests(len(schedule['ppg_10'][0]))
    schedule['periodic_10min_advanced_by_vent'] = [
        advance_next_request(times, event) for times in schedule['periodic_10min']
    ]
    rows = []
    for policy, phases in schedule.items():
        averages = np.mean([score_replay(times, reference, predictions, seq, initial_offset) for seq in phases], axis=0)
        rows.append(dict(policy=policy, mae=averages[0], requests=averages[1], updates=averages[2],
                         updates_during_score=averages[3]))
    return rows


def select_ppg_burden_match(per_case):
    """Select by cuff count in other cases only. Preserve outcomes for held-out folds."""
    subjects = sorted(per_case.subjectid.unique())
    folds = {sid: i % 5 for i, sid in enumerate(subjects)}
    tagged = per_case.assign(fold=per_case.subjectid.map(folds))
    candidate_policies = [f'ppg_{threshold:g}' for threshold in THRESHOLDS]
    chosen = []
    for fold in range(5):
        tuning = tagged[tagged.fold != fold]
        average_counts = tuning.groupby('policy').requests.mean()
        goal = average_counts['ppg_10_plus_vent']
        policy = min(candidate_policies, key=lambda p: (abs(average_counts[p] - goal), p))
        chosen.append(tagged[(tagged.fold == fold) & (tagged.policy == policy)].assign(
            policy='ppg_crossfit_rate_matched', threshold=float(policy.split('_')[-1])))
    return pd.concat(chosen, ignore_index=True)


def summarize(frame):
    return frame.groupby('policy').agg(
        cases=('caseid', 'size'), mean_case_mae=('mae', 'mean'), median_case_mae=('mae', 'median'),
        requests_per_case=('requests', 'mean'), successful_updates_per_case=('updates', 'mean'),
        updates_in_score_window=('updates_during_score', 'mean')).reset_index()


def paired_comparisons(frame):
    wide = frame.pivot(index=['caseid', 'subjectid'], columns='policy', values='mae')
    policies = ('initial_only', 'vent_only', 'ppg_10', 'ppg_crossfit_rate_matched',
                'periodic_count_matched', 'periodic_5min', 'periodic_10min', 'periodic_15min')
    pairs = [('ppg_10_plus_vent', policy) for policy in policies]
    pairs.extend([('ppg_10', 'periodic_ppg_count_matched'),
                  ('periodic_10min_advanced_by_vent', 'periodic_10min')])
    rng = np.random.default_rng(173)
    output = []
    for treatment, comparator in pairs:
        diff = (wide[treatment] - wide[comparator]).dropna()
        clusters = diff.groupby(level='subjectid').agg(['sum', 'size']).to_numpy()
        resamples = clusters[rng.integers(0, len(clusters), size=(5000, len(clusters)))].sum(axis=1)
        bootstrap = resamples[:, 0] / resamples[:, 1]
        lo, hi = np.quantile(bootstrap, [0.025, 0.975])
        output.append({'treatment': treatment, 'comparator': comparator, 'paired_cases': len(diff),
                       'treatment_minus_comparator_mean_mae': diff.mean(), 'ci95_low': lo, 'ci95_high': hi,
                       'median_paired_difference': np.median(diff), 'fraction_treatment_better': (diff < 0).mean()})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_root', type=Path)
    parser.add_argument('--output', type=Path, default=Path.cwd())
    args = parser.parse_args()
    p = args.study_root / 'results'
    h3 = pd.read_csv(p / 'full/H3_cases.csv')
    subjects = pd.read_csv(p / 'full/cohort.csv').set_index('caseid').subjectid
    cases = pd.read_parquet(p / 'full/bins.parquet', columns=['caseid', 'bin', 'group', 'sbp', 'm2_c20'])
    cases = cases[cases.caseid.isin(h3.caseid)]
    detected = pd.read_csv(p / 'online/online_detections.csv').set_index('caseid')
    events = (detected['det_0.2_3.0'] - detected.t0 + 60).to_dict()
    rows = []
    for cid, case in cases.groupby('caseid'):
        results = compare_case(case, events.get(cid, np.nan))
        if results is not None:
            rows.extend(dict(row, caseid=cid, subjectid=subjects.loc[cid], group=case.group.iloc[0]) for row in results)
    per_case = pd.DataFrame(rows)
    ins = per_case[per_case.group != 'open'].copy()
    ins = pd.concat([ins, select_ppg_burden_match(ins)], ignore_index=True)
    outputs = args.output
    outputs.mkdir(parents=True, exist_ok=True)
    summary = summarize(ins)
    comparison = paired_comparisons(ins)
    summary.to_csv(outputs / 'arterial_replay_summary.csv', index=False)
    comparison.to_csv(outputs / 'paired_policy_differences.csv', index=False)
    cols = ['initial_only', 'vent_only', 'ppg_10', 'ppg_10_plus_vent', 'ppg_crossfit_rate_matched',
            'periodic_count_matched', 'periodic_ppg_count_matched', 'periodic_5min', 'periodic_10min',
            'periodic_10min_advanced_by_vent', 'periodic_15min']
    print('Insufflated cases, pre-update scoring, +1 to +15 min')
    print(summary[summary.policy.isin(cols)].round(4).to_string(index=False))
    print(comparison.round(4).to_string(index=False))
    print('Rate-matched PPG thresholds and case counts', ins.threshold.value_counts().to_dict())
    print('Open cases with valid replay', per_case.loc[per_case.group.eq('open'), 'caseid'].nunique())
    print('Overlap with Lee in event-window archive, descriptive only')
    overlap = per_case[per_case.caseid.isin(LEE_CASES)]
    print(overlap[overlap.policy.isin(cols)].groupby(['group', 'policy']).mae.agg(['size','mean','median']).round(3).to_string())


if __name__ == '__main__':
    main()

