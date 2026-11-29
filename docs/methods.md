# Study design

This page summarizes the saved final manuscript and analysis code. It does not introduce new model training or measurements.

## Cohorts and signals

The primary evaluation includes 671 insufflated operations (52 robotic and 619 laparoscopic) and 989 open operations with a matched pseudo-event. A separate 1,393-operation development set was used for neural-network training and validation, with patient separation from the analysis cohort. The 75-case pilot was excluded from confirmatory evaluation.

The available signals include finger PPG, ECG, invasive radial arterial pressure, respiratory compliance, and peak inspiratory pressure. The primary M2 estimator uses PPG-derived inputs; the handcrafted M0 comparator additionally uses ECG-derived heart rate. All estimators require an initial calibration.

## Estimators

| Model | Approach |
|---|---|
| M0 | Handcrafted physiological features with ridge regression |
| M1 | PPG convolutional neural network with a calibration offset |
| M2 | Paired-difference neural network estimating pressure change from a calibrated PPG reference |
| Carry-forward | Hold the calibration value without PPG |
| Event-aware baseline | Use knowledge of the event and its average response without individual PPG information |

See [model implementations](../scripts/models.py) and [primary evaluation](../scripts/analyze_full.py).

## Windows and endpoints

The primary endpoint is per-operation systolic BP mean absolute error (MAE) over +1 to +15 min after the event, after calibration over -15 to -1 min. The primary initialization uses the arterial reference. The adjusted insufflated/open comparison accounts for age, sex, BMI, ASA class and baseline SBP; complete-case regression uses 1,625 operations.

The online detector uses only past ventilator samples. It compares recent respiratory compliance and peak inspiratory pressure with a preceding baseline and requires a sustained threshold crossing. Its performance is assessed relative to the offline event definition, which also selected the insufflated cohort. Consequently, detector sensitivity is not an independent prospective validation.

## Recalibration comparison

The post hoc comparisons examine ventilator-event triggers, PPG triggers, combined triggers, count-matched random timing, and routine schedules. The M2 prediction continues between cuff readings. Cuff-only comparators hold the latest reading constant.

The main portfolio comparison uses cuff initialization and zero-mean within-patient cuff noise with SD 8.7 mmHg. That noise estimate comes from real cuff/arterial pairs. A fuller empirical model adds a patient-specific offset and yields larger absolute errors. Neither setup is an actual intervention trial.

Error is evaluated over +1 to +15 min, while the reading burden is counted over the original 40-minute schedule window. The [aggregate-table notes](summary/README.md) give the saved-output denominators and exclusions.

## Analysis provenance

The repository preserves the original [analysis plan](../ANALYSIS_PLAN.md), its hash, and [deviations](../DEVIATIONS.md). The hash verifies file integrity; it is not an independently registered protocol. Tracking, online-trigger and cuff-error analyses are post hoc relative to the original primary plan.
