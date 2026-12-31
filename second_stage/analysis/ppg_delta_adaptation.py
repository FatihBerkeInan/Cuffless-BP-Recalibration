"""Fit two small, out-of-fold SBP adaptors at identical observed reading times."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from contextual_recalibration import (
    BIN, FOLDS, GAINS, AnchorTrace, Recording, case_errors, comparisons, describe, observed_cuff_trace,
    prediction_parts, read_recordings, scheduled_trace, summarize,
)

FEATURES = ('rt', 'rt_ratio', 'w50', 'w25', 'sys_area', 'dia_decay', 'skew', 'b_a')
COMPARISONS = [('ppg_delta_boosted', 'm2_unchanged'), ('ppg_delta_boosted', 'anchor_age_boosted'),
               ('ppg_delta_boosted', 'hold_latest'), ('ppg_delta_boosted', 'm2_scaled'),
               ('morphology_boosted', 'anchor_age_boosted'), ('morphology_boosted', 'm2_unchanged'),
               ('m2_unchanged', 'hold_latest')]
MORPHOLOGY_INPUTS = [0, 1, *range(3, 3 + 2 * len(FEATURES))]


@dataclass
class Example:
    recording: Recording
    trace: AnchorTrace
    valid: np.ndarray
    features: np.ndarray
    target: np.ndarray


def build_examples(study_root):
    recordings, _ = read_recordings(study_root)
    features = pd.read_parquet(study_root / 'results/full/bins.parquet', columns=['caseid', 'bin', *FEATURES])
    grouped = dict(tuple(features.groupby('caseid')))
    datasets = {'arterial': [], 'observed cuff': []}
    for c in recordings:
        f = grouped[c.case_id].set_index('bin').reindex(c.entry_times - BIN)[list(FEATURES)].to_numpy()
        sources = {'arterial': scheduled_trace(c, 600, 'fixed', 0), 'observed cuff': observed_cuff_trace(c)}
        for name, trace in sources.items():
            if trace is None or case_errors(c, trace) is None:
                continue
            delta, mask = prediction_parts(c, trace)
            anchors = trace.anchor[mask]
            age_minutes = (c.entry_times[mask] - trace.received_at[mask]) / 60
            x = np.column_stack((trace.pressure[mask], age_minutes, delta[mask],
                                 f[mask] - f[anchors], f[anchors]))
            y = c.arterial[mask] - trace.pressure[mask]
            if np.min(age_minutes) <= 0:
                raise ValueError('Calibration from the current or a future bin')
            datasets[name].append(Example(c, trace, mask, x, y))
    return datasets


def fit(train, columns):
    x = np.vstack([d.features[:, columns] for d in train])
    y = np.concatenate([d.target for d in train])
    weights = np.concatenate([np.full(len(d.target), 1.0 / len(d.target)) for d in train])
    weights *= len(weights) / weights.sum()
    # Fixed capacity and loss before inspecting evaluated folds.
    model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=90,
                                           max_leaf_nodes=15, min_samples_leaf=60,
                                           learning_rate=0.08, l2_regularization=1.0,
                                           early_stopping=False, random_state=12971)
    model.fit(x, y, sample_weight=weights)
    return model


def evaluate_bank(bank):
    rows, training = [], []
    for source, data in bank.items():
        for fold in range(FOLDS):
            train = [d for d in data if d.recording.fold != fold and d.recording.group != 'open']
            test = [d for d in data if d.recording.fold == fold]
            if {d.recording.subject_id for d in train} & {d.recording.subject_id for d in test}:
                raise ValueError('Subject overlap between training and test')
            inputs = {'anchor_age_boosted': slice(0, 2), 'morphology_boosted': MORPHOLOGY_INPUTS,
                      'ppg_delta_boosted': slice(None)}
            models = {name: fit(train, columns) for name, columns in inputs.items()}
            gain = GAINS[np.argmin(np.mean([case_errors(d.recording, d.trace) for d in train], axis=0))]
            training.append(dict(source=source, fold=fold, patients=len({d.recording.subject_id for d in train}),
                                 cases=len(train), training_bins=sum(len(d.target) for d in train), linear_gain=gain))
            for d in test:
                c, tr = d.recording, d.trace
                for name, multiplier in [('hold_latest', 0.0), ('m2_unchanged', 1.0), ('m2_scaled', gain)]:
                    rows.append(dict(describe(c, tr, multiplier), source=source, interval=600 if source == 'arterial' else 0,
                                     policy=name, subgroup='open control' if c.group == 'open' else 'insufflated'))
                for name, model in models.items():
                    pred = np.full(len(d.valid), np.nan)
                    pred[d.valid] = tr.pressure[d.valid] + model.predict(d.features[:, inputs[name]])
                    rows.append(dict(describe(c, tr, np.nan, predicted=pred), source=source,
                                     interval=600 if source == 'arterial' else 0, policy=name,
                                     subgroup='open control' if c.group == 'open' else 'insufflated'))
    return pd.DataFrame(rows), pd.DataFrame(training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    bank = build_examples(args.study_root)
    with threadpool_limits(limits=4):
        rows, training = evaluate_bank(bank)
    result = summarize(rows)
    paired = comparisons(rows, {'arterial': COMPARISONS, 'observed cuff': COMPARISONS})
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / 'estimator_performance.csv', index=False)
    paired.to_csv(args.out / 'estimator_paired_differences.csv', index=False)
    training.to_csv(args.out / 'estimator_fold_training.csv', index=False)
    print(result.loc[result.cohort.eq('insufflated'),
                     ['source', 'policy', 'cases', 'post_case_mae', 'whole_case_mae',
                      'post_trend_slope', 'post_over15_fraction']].round(4).to_string(index=False))
    print(paired.loc[paired.cohort.eq('insufflated')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()

