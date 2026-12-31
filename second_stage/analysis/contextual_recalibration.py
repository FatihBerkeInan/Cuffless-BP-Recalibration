"""Equal-request arterial replay and an analysis of recorded cuff measurements."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BIN = 30
SCHEDULING_SECONDS = 1800
EVALUATION_SECONDS = 2100
POST_START, POST_END = 60, 900
UPDATE_TIMEOUT = 60
EARLY_REFRACTORY = 120
VENT_FRESHNESS = 180
PERIODS = (600, 300, 900)
THRESHOLDS = (5, 8, 10, 15, 20, 30)
FIXED_PHASES = (0, 60, 120, 180)
GAINS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
FOLDS = 5
FAMILY_KEYS = {
    'fixed': tuple(f'fixed_{phase}' for phase in FIXED_PHASES),
    'ppg': tuple(f'ppg_{threshold}' for threshold in THRESHOLDS),
    'ppg_vent': tuple(f'ppg_vent_{threshold}' for threshold in THRESHOLDS),
}


@dataclass(frozen=True)
class Recording:
    case_id: int
    subject_id: int
    group: str
    entry_times: np.ndarray
    arterial: np.ndarray
    m2: np.ndarray
    vent_ready: float
    cuff_times: np.ndarray
    cuff_values: np.ndarray

    @property
    def post(self):
        starts = self.entry_times - BIN
        return (starts >= POST_START) & (starts < POST_END)

    @property
    def fold(self):
        return self.subject_id % FOLDS


@dataclass(frozen=True)
class AnchorTrace:
    anchor: np.ndarray
    pressure: np.ndarray
    received_at: np.ndarray
    requests: int
    updates: int
    vent_requests: int


def read_recordings(study_root):
    results = study_root / 'results'
    cohort = pd.read_csv(results / 'full/H3_cases.csv').set_index('caseid')
    development = pd.read_csv(results / 'full/devset.csv')
    pilot = pd.read_csv(results / 'prelim/cohort_prelim.csv')
    pilot_subjects = pd.read_csv(study_root / 'data/cases.csv', usecols=['caseid', 'subjectid'])
    pilot_subjects = pilot_subjects.loc[pilot_subjects.caseid.isin(pilot.caseid), 'subjectid']
    excluded_subjects = set(development.subjectid) | set(pilot_subjects)
    detections = pd.read_csv(results / 'online/online_detections.csv').set_index('caseid')
    cue_times = (detections['det_0.2_3.0'] - detections.t0 + 60).to_dict()
    cuffs = pd.read_csv(results / 'c4/nibp_vs_art.csv', usecols=['caseid', 't', 'nibp']).dropna()
    cuff_groups = dict(tuple(cuffs.groupby('caseid')))
    bins = pd.read_parquet(results / 'full/bins.parquet', columns=['caseid', 'bin', 'm2_c20', 'sbp'])
    accepted, flow = [], []
    for case_id, case in bins[bins.caseid.isin(cohort.index)].groupby('caseid'):
        meta = cohort.loc[case_id]
        subject_id = int(meta.subjectid)
        if subject_id in excluded_subjects:
            flow.append((meta.group, 'development or pilot subject'))
            continue
        x = case.loc[case.bin.ge(-600)].dropna().sort_values('bin')
        if x.empty or x.bin.iloc[0] > -480:
            flow.append((meta.group, 'early anchor unavailable'))
            continue
        if x.bin.duplicated().any():
            raise ValueError(f'Duplicate waveform bins in case {case_id}')
        t_start = x.bin.iloc[0] + BIN
        x = x.loc[x.bin + BIN <= t_start + EVALUATION_SECONDS]
        cuff = cuff_groups.get(case_id)
        clip_t = (cuff.t - meta.t0).to_numpy() if cuff is not None else np.array([])
        c = Recording(case_id, subject_id, meta.group, x.bin.to_numpy() + BIN,
                      x.sbp.to_numpy(), x.m2_c20.to_numpy(), cue_times.get(case_id, np.nan),
                      clip_t, cuff.nibp.to_numpy() if cuff is not None else np.array([]))
        if c.post.sum() < 5 or len(c.entry_times) < 30:
            flow.append((meta.group, 'insufficient common scoring bins'))
            continue
        flow.append((meta.group, 'included'))
        accepted.append(c)
    groups = pd.DataFrame(flow, columns=['group', 'status'])
    return accepted, groups.value_counts().rename('cases').reset_index()


def scheduled_trace(c, interval, mode, parameter):
    """Allocate one request to each slot; score a bin before accepting its measurement."""
    times = c.entry_times
    deadlines = times[0] + interval * np.arange(1, SCHEDULING_SECONDS // interval + 1)
    anchor = np.zeros(len(times), dtype=int)
    pressure = np.empty(len(times))
    pressure[0] = c.arterial[0]
    j = slot = updates = vent_requests = crossings = 0
    vent_used = False
    for i, t in enumerate(times[1:], 1):
        anchor[i] = j
        pressure[i] = c.arterial[j]
        pp = abs(c.m2[i] - c.m2[j])
        if mode != 'fixed' and pp >= parameter:
            crossings = crossings + 1 if t - times[i - 1] == BIN else 1
        else:
            crossings = 0
        while slot < len(deadlines):
            deadline = deadlines[slot]
            planned = deadline - parameter if mode == 'fixed' else deadline
            vent_ready = (mode == 'ppg_vent' and not vent_used
                          and 0 <= t - c.vent_ready <= VENT_FRESHNESS)
            advance = (mode != 'fixed' and deadline - interval <= t < deadline
                       and t - times[j] >= EARLY_REFRACTORY
                       and (crossings >= 2 or vent_ready))
            if t >= planned:
                requested = planned
            elif advance:
                requested = t
                vent_used = vent_used or vent_ready
                vent_requests += int(vent_ready and crossings < 2)
            else:
                break
            slot += 1
            if t - requested <= UPDATE_TIMEOUT:
                j = i
                updates += 1
                crossings = 0
    return AnchorTrace(anchor, pressure, times[anchor], len(deadlines), updates, vent_requests)


def observed_cuff_trace(c):
    """Apply original NIBP values only to bins that start after the observed receipt."""
    order = np.argsort(c.cuff_times, kind='stable')
    times = c.cuff_times[order]
    values = c.cuff_values[order]
    # PPG reference must have finished before the cuff measurement was available.
    index = np.searchsorted(c.entry_times, times, side='right') - 1
    match = (index >= 0) & (times < c.entry_times[-1] - BIN)
    match &= times - c.entry_times[np.maximum(index, 0)] <= UPDATE_TIMEOUT
    times, values, index = times[match], values[match], index[match]
    if not len(times):
        return None
    selected = np.searchsorted(times, c.entry_times - BIN, side='left') - 1
    valid = selected >= 0
    anchors = np.full(len(selected), -1, dtype=int)
    pressures = np.full(len(selected), np.nan)
    received_at = np.full(len(selected), np.nan)
    anchors[valid] = index[selected[valid]]
    pressures[valid] = values[selected[valid]]
    received_at[valid] = times[selected[valid]]
    used = len(np.unique(selected[valid]))
    return AnchorTrace(anchors, pressures, received_at, len(times), used, 0)


def candidate_traces(c, interval):
    return {
        **{f'fixed_{phase}': scheduled_trace(c, interval, 'fixed', phase) for phase in FIXED_PHASES},
        **{f'ppg_{value}': scheduled_trace(c, interval, 'ppg', value) for value in THRESHOLDS},
        **{f'ppg_vent_{value}': scheduled_trace(c, interval, 'ppg_vent', value) for value in THRESHOLDS},
    }


def prediction_parts(c, trace):
    delta = c.m2 - c.m2[np.maximum(trace.anchor, 0)]
    valid = (trace.anchor >= 0) & np.isfinite(trace.pressure)
    valid[0] = False
    return delta, valid


def case_errors(c, trace, gains=GAINS):
    delta, valid = prediction_parts(c, trace)
    mask = valid & c.post
    if mask.sum() < 5:
        return None
    err = trace.pressure[mask, None] + delta[mask, None] * np.array(gains) - c.arterial[mask, None]
    return np.abs(err).mean(axis=0)


def describe(c, trace, gain, predicted=None):
    delta, valid = prediction_parts(c, trace)
    predicted = trace.pressure + gain * delta if predicted is None else predicted
    error = predicted - c.arterial
    out = {'caseid': c.case_id, 'subjectid': c.subject_id, 'fold': c.fold,
           'group': c.group, 'requests': trace.requests, 'updates': trace.updates,
           'vent_requests': trace.vent_requests, 'gain': gain}
    old = c.arterial[np.maximum(trace.anchor, 0)]
    ref_delta = c.arterial - old
    for name, condition in [('post', c.post), ('whole', np.ones(len(valid), dtype=bool)),
                            ('large_change', np.abs(ref_delta) >= 15)]:
        mask = condition & valid
        e = error[mask]
        x, y = ref_delta[mask], (predicted - trace.pressure)[mask]
        out.update({f'{name}_n': len(e), f'{name}_sae': np.abs(e).sum(),
                    f'{name}_bias_sum': e.sum(), f'{name}_sse': (e ** 2).sum(),
                    f'{name}_over15': (np.abs(e) > 15).sum(),
                    f'{name}_xx': (x ** 2).sum(), f'{name}_xy': (x * y).sum(),
                    f'{name}_x': x.sum(), f'{name}_y': y.sum(),
                    f'{name}_direction': (np.sign(x) == np.sign(y)).sum()})
    return out


def learn(case_bank, obs_bank):
    table = []
    for fold in range(FOLDS):
        train = [(c, traces) for c, traces in case_bank[600] if c.fold != fold and c.group != 'open']
        fixed_errors = np.array([case_errors(c, traces['fixed_0']) for c, traces in train])
        gain_index = np.argmin(fixed_errors.mean(axis=0))
        cuff_train = [err for c, tr in obs_bank if c.fold != fold and c.group != 'open'
                      if (err := case_errors(c, tr)) is not None]
        if not cuff_train:
            raise ValueError('No training cases with measured cuff observations')
        cuff_gain = GAINS[np.argmin(np.mean(cuff_train, axis=0))]
        for period in PERIODS:
            k = {'fold': fold, 'period': period, 'gain': GAINS[gain_index],
                 'actual_cuff_gain': cuff_gain, 'actual_cuff_training_cases': len(cuff_train)}
            train = [(c, tr) for c, tr in case_bank[period] if c.fold != fold and c.group != 'open']
            for family, keys in FAMILY_KEYS.items():
                means = {key: np.mean([case_errors(c, tr[key], (GAINS[gain_index],))[0] for c, tr in train])
                         for key in keys}
                k[family] = min(means, key=means.get)
            table.append(k)
    return pd.DataFrame(table)


def heldout_rows(bank, obs, choices):
    rows = []
    lookup = choices.set_index(['fold', 'period'])
    for period, cases in bank.items():
        for c, traces in cases:
            choice = lookup.loc[(c.fold, period)]
            options = {
                'scheduled_carry': ('fixed_0', 0.0),
                'scheduled_m2': ('fixed_0', 1.0),
                'scheduled_scaled': ('fixed_0', choice.gain),
                'best_fixed_scaled': (choice.fixed, choice.gain),
                'ppg_only_scaled': (choice.ppg, choice.gain),
                'ppg_vent_scaled': (choice.ppg_vent, choice.gain),
                'best_fixed_m2': (choice.fixed, 1.0),
                'ppg_only_m2': (choice.ppg, 1.0),
                'ppg_vent_m2': (choice.ppg_vent, 1.0),
            }
            for name, (key, gain) in options.items():
                rows.append(dict(describe(c, traces[key], gain), policy=name, interval=period, source='arterial'))
    for c, tr in obs:
        if case_errors(c, tr) is None:
            continue
        options = {'actual_cuff_carry': 0.0, 'actual_cuff_m2': 1.0,
                   'actual_cuff_scaled': lookup.loc[(c.fold, 600)].actual_cuff_gain}
        for name, gain in options.items():
            rows.append(dict(describe(c, tr, gain), policy=name, interval=0, source='observed cuff'))
    return pd.DataFrame(rows)


def summarize(frame):
    result = []
    for (source, subgroup, interval, policy), g in frame.groupby(['source', 'subgroup', 'interval', 'policy']):
        row = dict(source=source, cohort=subgroup, interval_minutes=interval // 60, policy=policy,
                   cases=g.caseid.nunique(), subjects=g.subjectid.nunique(),
                   requests_per_case=g.requests.mean(), updates_per_case=g.updates.mean(),
                   vent_requests_per_case=g.vent_requests.mean(), gain_mean=g.gain.mean())
        for window in ('post', 'whole', 'large_change'):
            n = g[f'{window}_n']
            s = g[f'{window}_sae']
            total = n.sum()
            if not total:
                continue
            x, y = g[f'{window}_x'].sum(), g[f'{window}_y'].sum()
            variance = g[f'{window}_xx'].sum() - x * x / total
            slope = (g[f'{window}_xy'].sum() - x * y / total) / variance if variance > 0 else np.nan
            row.update({f'{window}_bins': total, f'{window}_case_mae': (s[n > 0] / n[n > 0]).mean(),
                        f'{window}_pooled_mae': s.sum() / total,
                        f'{window}_bias': g[f'{window}_bias_sum'].sum() / total,
                        f'{window}_rmse': np.sqrt(g[f'{window}_sse'].sum() / total),
                        f'{window}_over15_fraction': g[f'{window}_over15'].sum() / total,
                        f'{window}_trend_slope': slope,
                        f'{window}_direction_fraction': g[f'{window}_direction'].sum() / total})
        result.append(row)
    return pd.DataFrame(result)


def comparisons(frame, policy_pairs=None):
    arterial = [('scheduled_m2', 'scheduled_carry'), ('scheduled_scaled', 'scheduled_m2'),
                ('ppg_only_scaled', 'best_fixed_scaled'), ('ppg_vent_scaled', 'ppg_only_scaled'),
                ('ppg_vent_scaled', 'best_fixed_scaled'), ('ppg_vent_m2', 'ppg_only_m2')]
    observed = [('actual_cuff_m2', 'actual_cuff_carry'), ('actual_cuff_scaled', 'actual_cuff_m2')]
    policy_pairs = {'arterial': arterial, 'observed cuff': observed} if policy_pairs is None else policy_pairs
    rng = np.random.default_rng(12971)
    result = []
    for (source, subgroup, interval), g in frame.groupby(['source', 'subgroup', 'interval']):
        for a, b in policy_pairs[source]:
            for window in ('post', 'whole'):
                wide = g.assign(mae=g[f'{window}_sae'] / g[f'{window}_n']).pivot(
                    index=['caseid', 'subjectid'], columns='policy', values='mae')
                diff = (wide[a] - wide[b]).dropna()
                cluster = diff.groupby(level='subjectid').agg(['sum', 'size']).to_numpy()
                if not len(cluster):
                    continue
                resample = cluster[rng.integers(0, len(cluster), size=(5000, len(cluster)))].sum(axis=1)
                lo, hi = np.quantile(resample[:, 0] / resample[:, 1], [0.025, 0.975])
                result.append(dict(source=source, cohort=subgroup, interval_minutes=interval // 60,
                                   window=window, candidate=a, comparator=b, paired_cases=len(diff),
                                   difference_mmhg=diff.mean(), lower95=lo, upper95=hi,
                                   fraction_candidate_better=(diff < 0).mean()))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    recordings, flow = read_recordings(args.study_root)
    bank = {interval: [(c, candidate_traces(c, interval)) for c in recordings] for interval in PERIODS}
    observed = [(c, tr) for c in recordings if (tr := observed_cuff_trace(c)) is not None]
    folds = learn(bank, observed)
    out = heldout_rows(bank, observed, folds)
    out['subgroup'] = np.where(out.group.eq('open'), 'open control', 'insufflated')
    summary, pairs = summarize(out), comparisons(out)
    coverage = out.loc[out.source.eq('observed cuff') & out.policy.eq('actual_cuff_carry')].groupby(
        'subgroup').agg(cases=('caseid', 'nunique'), usable_scoring_bins=('post_n', 'sum'),
                       requests_mean=('requests', 'mean')).reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in [('cohort_flow', flow), ('observed_cuff_coverage', coverage),
                        ('frozen_fold_choices', folds), ('performance', summary), ('paired_differences', pairs)]:
        table.to_csv(args.out / f'{name}.csv', index=False)
    print(flow.to_string(index=False))
    print(coverage.to_string(index=False))
    result = summary.loc[summary.cohort.eq('insufflated') & summary.interval_minutes.isin([0, 10])]
    cols = ['source', 'policy', 'cases', 'requests_per_case', 'updates_per_case', 'gain_mean',
            'post_case_mae', 'whole_case_mae', 'post_trend_slope', 'post_over15_fraction']
    print(result[cols].round(4).to_string(index=False))
    print(pairs.loc[pairs.cohort.eq('insufflated') & pairs.interval_minutes.isin([0, 10])].round(4).to_string(index=False))


if __name__ == '__main__':
    main()

