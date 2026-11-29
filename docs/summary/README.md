# Aggregate study results

These tables contain group and strategy summaries, with no case identifiers or individual records.

- `primary-cohorts.csv`: group counts and median M2 SBP MAE calculated from the saved primary analysis output (`H3_cases.csv`). Calibration: -15 to -1 min; evaluation: +1 to +15 min relative to event/pseudo-event. The three groups total 1,660 operations.
- `recalibration.csv`: medians from the saved cuff-initialized comparison (`partB_cases.csv`, model `within`, insufflated groups only). There are 646 evaluable operations in these rows, rather than the 661-671 stated for the broader trigger analysis in the manuscript. The portfolio uses the actual saved-output denominator. SBP error is evaluated +1 to +15 min after the event. Cuffs are simulated with zero-mean, within-patient noise SD 8.7 mmHg.

Reading counts follow the original Figure 3: means from the saved online-trigger output (`case_results.csv`, insufflated groups, 661 operations), or fixed schedules of four/eight readings over the 40-minute window. Thus reading counts and error medians have slightly different available-case denominators. Counts exclude initial calibration. `rand_event` uses the count matched to the ventilator-event arm. Empty cuff-only cells mean that comparison was not exported.

The full empirical cuff model also includes patient-specific bias. It produces larger absolute errors: 12.8 mmHg for combined triggers and 12.7 mmHg for 5-min cuffing. The within-patient-noise comparison must not be interpreted as bias-free clinical performance or proof of equivalence.

The recalibration analysis is post hoc. These are saved research outputs, not results of a new training run or prospective device validation. Values in CSVs retain six decimal places for reproducibility of the presentation; the README reports rounded values.
