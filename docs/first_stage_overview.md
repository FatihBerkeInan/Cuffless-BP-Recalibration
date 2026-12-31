> **Earlier overview (first stage).** The recalibration results on this page used simulated cuff readings. With recorded cuffs and a fixed number of readings, the ventilator cue added little. See the [main README](../README.md) for the current paper.

# Cuffless Blood Pressure

### Knowing when a measurement needs recalibration.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](../requirements.txt)
[![Data source](https://img.shields.io/badge/Data_source-VitalDB-008F83?style=flat-square)](https://vitaldb.net/)
[![Study](https://img.shields.io/badge/Study-Retrospective-617186?style=flat-square)](methods.md)
[![License](https://img.shields.io/badge/Code-MIT-617186?style=flat-square)](../LICENSE)

**Can a continuous pulse-based estimate tell us when to take the next cuff reading?**

This project investigates what happens when physiology changes faster than a blood pressure model's calibration. Using surgical recordings from VitalDB, we examine how finger photoplethysmography (PPG) tracks a large pressure change, then test whether PPG and ventilator signals can help time cuff recalibration.

**Fatih B. Inan · Alp Omer Canturk**  
Research code for *Recalibration of cuffless blood pressure monitoring during abdominal insufflation*.

[Study design](methods.md) · [Results and definitions](results.md) · [Analysis code](../scripts/) · [Reproduce the analysis](reproduce.md)

![Comparison of SBP error and cuff-reading burden for routine and event-triggered recalibration](figures/recalibration-overview.png)

*A new visualization of saved aggregate results. The combined trigger had similar observed error to 5-min cuffing with about 45% fewer recalibration readings. This is a retrospective comparison using simulated cuffs, not a prospective equivalence trial.*

## The question behind the work

A model can follow the direction of a pressure change and still miss its magnitude. During laparoscopic and robotic surgery, abdominal insufflation provides a marked physiological transition. It also changes respiratory compliance, creating a signal available from the ventilator independently of blood pressure and PPG.

We use that transition to ask two connected questions: **How much of the pressure change does PPG capture? And when is a new cuff reading most informative?**

## Study at a glance

| Element | Design |
|---|---|
| Primary analysis | **1,660 operations:** 52 robotic, 619 laparoscopic, 989 open controls |
| Model development | 1,393 separate operations; patient separation from the analysis cohort |
| Estimator | Paired-difference convolutional neural network (M2), with additional model and baseline comparisons |
| Reference | Invasive arterial pressure |
| Event signal | Change in ventilator respiratory compliance and peak inspiratory pressure |
| Recalibration evaluation | Simulated cuff readings; empirical noise informed by 7,827 cuff/arterial reading pairs |

## What the results show

**Direction is easier than magnitude.** The M2 tracking slope was approximately **0.55** in both insufflated and open operations. In the insufflated cohort, four-quadrant directional concordance was **95.3%**, despite underestimation of large rises. These post hoc tracking results suggest broader attenuation of pressure changes, rather than a failure unique to insufflation.

![Mean arterial-reference and PPG-estimated SBP changes around insufflation or the open-surgery pseudo-event, with confidence bands](figures/fig1_timecourse.png)

*Original study figure. Solid blue: arterial reference. Dashed orange: calibrated M2 estimate. Shading: 95% confidence intervals. Time zero is the detected event, or the matched pseudo-event in open surgery.*

**Timing can reduce the reading burden.** With M2 running between readings and simulated within-patient cuff noise (SD 8.7 mmHg):

| Recalibration strategy | Mean readings per case | Median SBP MAE |
|---|---:|---:|
| Routine, every 10 min | 4.0 | 10.3 mmHg |
| PPG-triggered | 3.5 | 9.8 mmHg |
| **PPG + ventilator-triggered** | **4.4** | **8.8 mmHg** |
| Routine, every 5 min | 8.0 | 8.9 mmHg |

*Post hoc comparison. Error: 646 evaluable insufflated operations, +1 to +15 min after the event. Reading counts: 40-minute schedule, excluding initial calibration; event-trigger counts use 661 available cases. [Exact values and denominator details](summary/README.md).*

![Original study comparison of SBP error against cuff-reading count, with and without continuous PPG estimation](figures/fig3_triggers_final.png)

*Original study figure. Blue circles show M2 between cuff readings; orange squares hold the last cuff value. With the full empirical cuff model, which adds patient-specific bias, combined triggers and 5-min cuffing had higher errors of 12.8 and 12.7 mmHg, respectively.*

## From signals to a recalibration decision

```mermaid
flowchart TD
    A[Finger PPG] --> B[Paired-difference BP estimator]
    C[Ventilator compliance and pressure] --> D[Insufflation detector]
    B --> E[PPG change trigger]
    E --> F[Request simulated cuff reading]
    D --> F
    F --> G[Update calibration]
    G --> B
    H[Arterial reference] --> I[Evaluate error and tracking]
    B --> I
```

*The arterial waveform is the evaluation reference. Primary analyses also use arterial initialization; separate cuff-initialized analyses test that assumption. This diagram summarizes the retrospective analysis.*

## Explore the repository

| Resource | What you can inspect |
|---|---|
| [Methods](methods.md) | Cohorts, estimator inputs, calibration windows, event detection |
| [Results](results.md) | Primary endpoint, post hoc findings, interpretation and limitations |
| [Aggregate summaries](summary/) | Group and strategy results behind this presentation |
| [Python analysis](../scripts/) | Signal processing, training, evaluation and sensitivity analyses |
| [Analysis plan](../ANALYSIS_PLAN.md) · [Deviations](../DEVIATIONS.md) | Original plan and documented changes |
| [Reproduction guide](reproduce.md) | Environment, original pipeline and presentation-only plotting |

## Scope and next steps

The study uses retrospective, single-center monitor recordings and simulated recalibration readings. Monitor PPG has timing and gain limitations; wearable PPG may behave differently. The detected event can overlap with positioning and other surgical changes. Several analyses were post hoc, and the robotic subgroup is small. This work does not establish clinical device validation or replace cuff/arterial monitoring.

The next questions are external validation, independent event adjudication, robustness to patient-specific cuff bias, and prospective testing of the trigger strategy.

## Authors and source

**Fatih B. Inan**, Georgia Institute of Technology  
**Alp Omer Canturk**, Sakarya University Faculty of Medicine

[Fatih's research profile](https://scholar.google.com/citations?user=NAZg13cAAAAJ) · [finan3@gatech.edu](mailto:finan3@gatech.edu)

Data source: Lee H-C et al. *VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients*. Scientific Data 9, 279 (2022). [Dataset paper](https://doi.org/10.1038/s41597-022-01411-5) · [VitalDB access and terms](https://vitaldb.net/)

Code is available under the [MIT license](../LICENSE). VitalDB data remain subject to their own terms.
