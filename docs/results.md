# Results and interpretation

## Primary endpoint

| Cohort | Operations | Median M2 SBP MAE |
|---|---:|---:|
| Robotic | 52 | 11.6 mmHg |
| Laparoscopic | 619 | 11.0 mmHg |
| Open | 989 | 8.7 mmHg |

The adjusted insufflated/open ratio of geometric mean MAE was **1.25 (95% CI 1.17-1.34)**. This is an observational association, not evidence that insufflation alone caused a distinct calibration failure.

## Tracking, beyond average error

Post hoc analyses gave a change-versus-change slope of **0.55** in both cohorts (95% CI 0.51-0.59 in insufflated operations and 0.52-0.58 in open operations). The estimator therefore attenuated the magnitude of pressure changes on average. Insufflated-cohort four-quadrant concordance was **95.3%** under the saved tracking definition; this is a directional metric, not 95.3% blood-pressure accuracy.

After additional adjustment for absolute SBP change, the MAE ratio was **1.05 (0.99-1.12)**. That exploratory adjustment supports a change-size interpretation, but does not prove equivalence or exclude residual confounding.

## Recalibration and reading burden

The main comparison on the front page uses 646 evaluable operations from the saved cuff-initialized, within-patient-noise output. Combined triggers yielded **8.8 mmHg** median SBP MAE, with **4.4** mean recalibration readings, versus **8.9 mmHg** and **8.0** readings for 5-min cuffing. Reading counts come from the original online-trigger output, with 661 available operations, or the fixed periodic schedule.

The roughly **45% reduction** refers to average recalibration readings over the 40-minute schedule window and excludes initial calibration. Similar error medians do not establish statistical equivalence. Both the trigger comparison and the cuff-error analysis are post hoc.

With patient-specific cuff offsets included, errors rise to **12.8 mmHg** for combined triggers and **12.7 mmHg** for 5-min cuffing. Recalibration timing cannot remove a persistent cuff/arterial offset.

See [aggregate CSVs and precise definitions](summary/README.md).

## Detector performance

The online ventilator detector fired within -2 to +5 min of the offline event in **96.4%** of selected insufflated operations, with a median latency of **0.8 min**. It also fired at least once in **15.8%** of open controls. Cohort selection by a related offline detector can make the apparent sensitivity optimistic.

## Interpretation and limits

PPG adds information between readings, while calibration timing affects how well estimates keep up with physiological change. These findings motivate prospective evaluation of selective recalibration.

Important limits are single-center retrospective data, a small robotic subgroup, uncertain event labels, monitor-specific PPG gain/timing behavior, co-interventions near insufflation, simulated cuffs, and the post hoc nature of several comparisons. The primary arterial initialization is not a conformant clinical device-validation design.

The portfolio checks recalculated the displayed cohort counts, group medians and recalibration medians from saved outputs. Models were not retrained and waveforms were not re-extracted for this update.
