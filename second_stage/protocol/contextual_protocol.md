# Protocol for evaluating context-guided BP recalibration

## Purpose

Determine whether ventilator information helps decide **when to take a reference reading** around abdominal insufflation. Separately determine whether finger photoplethysmography (PPG) improves systolic blood pressure (SBP) estimates between actual upper-arm cuff readings.

This is a retrospective secondary analysis of an existing, single-center VitalDB archive. This protocol was written for the present reanalysis after earlier results were available. Its out-of-fold estimates provide internal validation for the new rules. An independent cohort is needed for external confirmation.

## What the prior studies changed in this design

| Source | Design decision |
|---|---|
| Mukkamala et al., *Hypertension* (2021) | Include last-reference carry-forward and quantify within-case pressure changes. Report absolute error, change magnitude and direction. [Article](https://doi.org/10.1161/HYPERTENSIONAHA.121.17747) |
| Ghamri et al., *Anesthesia & Analgesia* (2020) and Degiorgis et al., *Journal of Personalized Medicine* (2022) | Retain the intraoperative context, use recorded invasive pressure as the reference, and describe distinctly retrospective, reference-driven replay and observations made with a real cuff. [Ghamri](https://doi.org/10.1213/ANE.0000000000004678) · [Degiorgis](https://doi.org/10.3390/jpm12101571) |
| Lee et al., *Diagnostics* (2026) | Score each bin before a recalibration update, compare timing policies at the same planned reading count, and tune decision rules outside the evaluated subjects. The published model used different data and inputs. [Article](https://doi.org/10.3390/diagnostics16223713) |
| Joung et al., *Scientific Reports* (2023), and Dias et al., *Physiological Measurement* (2025) | Inspect error during large within-subject changes and reserve device accuracy and cross-study performance claims for aligned test conditions. [Joung](https://doi.org/10.1038/s41598-023-35492-y) · [Dias](https://doi.org/10.1088/1361-6579/adcb86) |
| TRIPOD+AI and PROBAST+AI | Report participant flow, a subject-level development/evaluation split for new tuning, common scoring support, comparator definitions and uncertainty. [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) · [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505) |
| AHA cuffless BP scientific statement, ISO 81060-3, and the January 2026 FDA draft | Reserve clinical validation claims for a prospective, independent device evaluation. Treat technical agreement, trend tracking and clinical evaluation as distinct questions. [AHA](https://pubmed.ncbi.nlm.nih.gov/41376592/) · [ISO](https://www.iso.org/standard/71161.html) · [FDA draft](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/cuffless-non-invasive-blood-pressure-measuring-devices-clinical-performance-testing-and-evaluation) |

## 1. Analysis population and time axis

- Start from the 1,660-case archive used for the original primary analysis. Exclude any patients appearing in the M2 development list or pilot data. Show the included and excluded counts by operation group. Analyze laparoscopic and robotic cases with a detected insufflation as the target group. Evaluate the frozen rules separately in the open-surgery control cases.
- Use complete 30-second paired bins containing both the saved M2 output and invasive SBP from the original signal extraction. The replay releases each saved bin at its right edge. The archive only contains time near the detector-defined event. Start the policy clock at the first qualifying bin from -10 through -8 minutes. Schedule updates for 30 minutes and score for up to 35 minutes so that a deadline update has time to affect later estimates.
- Require at least five usable bins from +1 to +15 minutes and 30 usable bins overall. Do not impute missing pressures. The offline event time defines the scoring window and the boundaries of the available archive. Within the replay, request decisions depend on elapsed time from entry, completed PPG bins, and the stored causal ventilator cue. The original offline cohort detector used related signal features, which limits claims about detector sensitivity or unselected surgical populations.
- The saved signal extraction filtered each archived waveform segment in both directions before computing morphology. Beat segmentation and reference quality filtering also used the full segments. The model uses archived paired bins with reliable arterial and PPG features, and the timing is causal only at the level of the replay and reference updates. A streaming implementation must rebuild features from the waveform available at the decision time, use PPG quality alone for production abstention, and report availability separately against eligible reference times.

## 2. Fixed-budget arterial-reference replay

All rules use the same stored M2 trace and initial recorded arterial SBP. At a requested update, accept the next available paired bin within 60 seconds, score that bin without the new reference, and apply its recorded arterial SBP to subsequent bins. Count missed updates and report both nominal requests and successful updates. Pressure values and cues are not synthesized.

- **Scheduled holding and scheduled M2.** Request at the end of each fixed slot. Hold the latest reference as the baseline. For M2, add the change in the saved PPG-based score since the latest anchor.
- **Trend scaling.** Estimate a single gain for the M2 change from the other four subject folds using the 10-minute scheduled rule. Evaluate this against unscaled M2 using the same request times and anchors. Candidate gains are 0, 0.5, 0.75, 1, 1.25, 1.5, 1.75 and 2. The same trained gain is used in each timing comparison.
- **Tuned fixed timing.** Compare evenly spaced schedules with the same number of slots, advancing the request in each slot by 0, 60, 120 or 180 seconds. Select the phase on the four training folds. This controls for bias from choosing one fixed phase.
- **PPG-only timing.** Advance the slot's next request after two consecutive completed bins exceed the selected absolute change threshold relative to the last M2 anchor. The possible thresholds are 5, 8, 10, 15, 20 and 30 mmHg. An early request requires at least 120 seconds since the last update. If the slot is still unused at its deadline, issue a scheduled request.
- **PPG plus ventilator timing.** Use the same schedule and threshold grid plus one optional advance when the already-recorded online ventilator detection plus 60 seconds is available. The cue expires 180 seconds after becoming available. It spends the current slot's request and cannot create an extra request. Report actual cue-only advances, including in controls. Each adaptive policy can create intervals longer or shorter than fixed spacing and is evaluated as an investigational strategy.
- **Primary contrast.** PPG plus ventilator versus tuned PPG-only, both with three requests during 30 minutes. The primary endpoint is the paired difference in mean operation-level SBP MAE from +1 to +15 minutes. A negative difference favors the ventilator. Whole-replay MAE is a key secondary endpoint. Keep the five- and 15-minute budgets and the phase-matched fixed comparator visible even when differences are small or unfavorable.

The subject's deterministic fold is determined before tuning. Train and select on four folds of insufflated cases, evaluate on the fifth, and repeat. Apply each fold's selected rules to its corresponding open cases without tuning on open surgery. Do not evaluate any case on parameters selected using that patient. Also report the timing contrast at gain 1.

## 3. Actual-cuff analysis at observed measurement times

Use the archived measured upper-arm NIBP SBP values and their original timestamps. For each reading, use the most recent complete PPG bin that finished by the recorded timestamp, within 60 seconds. Apply the recorded cuff value only to scoring bins that start after its receipt. Compare cuff-only hold, cuff-anchored M2 and cuff-anchored M2 with trend gain fitted on the other subjects' actual-cuff records on identical subsequent bins. The gain analysis is exploratory.

The original cuff archive stored distinct cuff values with paired invasive measurements nearby. It can omit consecutive cuff readings with identical values. Report analytical coverage and interpret the cuff cohort as selected. This analysis measures tracking between existing clinical readings. Evaluating new request timing with actual cuff values requires cuff readings collected at those new times.

### Supplementary estimation benchmark

Evaluate a compact gradient-boosted predictor of the change from the last pressure reference. Use the same three scheduled arterial requests or the same observed cuff readings for every estimator within its respective analysis. The baseline is the pressure reference held constant. Include the unscaled and single-gain M2 estimates plus three boosted models. One boosted model uses only the last measured pressure and minutes since its receipt. The second also uses differences and anchor values for eight archived PPG morphology features. The third adds the M2 change. The target for supervised fitting is the recorded arterial SBP minus the latest pressure reference. Model inputs exclude concurrent arterial pressure and the insufflation label. The morphology-only model also excludes the M2 input, whose original PPG templates were selected from early eligible paired recordings.

Fix capacity and loss before evaluation: absolute-error histogram boosting, 90 iterations, at most 15 leaves, at least 60 observations per leaf, learning rate 0.08 and L2 regularization 1. Each training operation gets equal total weight. Train separate arterial- and actual-cuff models on the other four insufflated-patient folds and evaluate on all available bins of the withheld cases. Score the post-event and whole-replay windows separately. Errors relative to an anchor-only learned control quantify the additional information in PPG beyond knowledge of reference pressure and its age. This estimator analysis is supplementary and exploratory.

## 4. Endpoints, results and interpretation

Report group and coverage counts, planned requests, successful updates, operation-weighted and pooled SBP MAE, signed bias, pooled RMSE, the fraction of absolute errors greater than 15 mmHg, and within-anchor change slope and direction. Report error when the arterial change since the reference was at least 15 mmHg as a descriptive stress test. Those large-change sets can differ between policies and should be compared only on common selected bins in a dedicated paired analysis.

Compute unadjusted paired 95% bootstrap intervals using 5,000 patient-cluster resamples with fixed seeds. Resample paired errors from the existing held-out predictions without refitting each model. Compare the same cases and scoring bins within each policy contrast. Interpret the primary contrast before reviewing secondary intervals. A lower post-event error with worse whole-window error is a timing trade-off. Similar medians are descriptive. Clinical equivalence would require an independently justified margin and an appropriate independent validation study.

## 5. Independent confirmation

Lock the prediction and request policies before testing a fresh cohort. Compare with the last measured cuff and fixed schedules on the same patients and timestamps. Obtain independently adjudicated insufflation timing and continuous reference pressure, evaluate calibration and evaluation at distinct observation times, and record actual measurement receipt times and failures. Match planned reading burden, assess delays, coverage and large pressure changes, and define the outcomes and acceptable trade-offs before examining results. A live evaluation of cuff requests would require a prospectively approved study and independent clinical monitoring.

For an estimator-level comparison with Lee et al., use only independent patients and align both models' inputs, arterial reference, windows and scoring before comparing errors. The supplemental code alone supplies neither fitted weights nor aligned feature or prediction exports. The previously published MAEs are descriptive external context.

