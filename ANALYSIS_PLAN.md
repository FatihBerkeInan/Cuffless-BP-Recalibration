# Pre-specified analysis plan (v1.0, locked 2026-10-03 before any confirmatory data are extracted)

Working title: *CO2 pneumoperitoneum as a natural experiment for calibration failure in PPG-based
blood-pressure estimation: a ventilator-detected, difference-in-differences analysis in laparoscopic
and robotic surgery.*

Design inputs that are already known (feasibility + 75-case pilot, `results/prelim/`): insufflation
raises SBP ~+24 mmHg vs ~+7 mmHg at a matched point in open surgery; VitalDB PLETH has a ~400 ms
drifting device delay (no ECG->PPG timing) and is auto-gained (no amplitude). The 75 pilot cases
are **excluded** from all confirmatory analyses.

## 1. Data and cohorts
Source: VitalDB (6,388 cases). Required tracks: SNUADC/ECG_II, SNUADC/PLETH, SNUADC/ART,
Primus/COMPLIANCE, Primus/PIP_MBAR, ETCO2 (Primus or Solar8000).

- **Insufflated cohort**: approach Robotic or Videoscopic; department General surgery, Urology or
  Gynecology; operation name not matching Biopsy|Excision|sympath|Thoracic; detected insufflation (§2);
  event time >= 20 min after recording start.
- **Open control cohort**: approach Open, same departments/exclusions; pseudo-event = opstart + a lag
  drawn at random (seed 1) from the insufflated cohort's (event - opstart) distribution; event >= 20 min
  after start and >= 30 min before opend.
- **Model-development set** (for the deep models, §4): every remaining VitalDB case with PLETH and ART
  that is not in either analysis cohort and not a pilot case, split by `subjectid` (85% train / 15% validation).
  No patient in the development set appears in the analysis cohorts.

## 2. Event detection (fixed before analysis)
Compliance sampled every 10 s; values <=0 or >200 set missing. Event time = index maximising the drop
in median compliance (5 min after vs 5 min before) within [opstart-10, opstart+60] min.
Detected if relative drop > 20% and median PIP rise > 3 mbar and event >= opstart - 5 min.
Validation already done on 40 random cases (37/40 correct; all errors thoracic, now excluded).
A second independent visual check of 50 random confirmatory cases will be reported.

## 3. Signals and windows
250 Hz extraction of [event - 20 min, event + 30 min]. 30-s bins.
- Reference: beat-wise radial ABP SBP/DBP/MAP (ECG R-peak segmented), ECG->ABP-foot PAT.
- PPG shape features (gain-invariant; segmented on the PPG itself): rise time, rise-time ratio,
  width at 50/25%, systolic area fraction, diastolic decay, skewness, APG b/a.
- ECG: HR, RMSSD.
- Bin validity: >= 10 valid PPG beats and >= 10 valid ABP beats; ABP SBP 50-230, PP > 10.
- Windows: calibration [-15, -1] min; post [+1, +15]; early post [+1, +4]; late post [+5, +15];
  H1 pre [-8, -1], H1 post [+3, +10].
- Cases with < 10 valid calibration bins or < 5 valid late-post bins are excluded from H3 (reported).

## 4. BP estimation models (architectures and training fixed now)
- **M0** handcrafted: per-patient ridge (RidgeCV, alphas 10^-1..10^3) on the 8 PPG shape features + HR,
  fitted on the calibration window (exactly the pilot model).
- **M1** calibration-free CNN + offset: 1D ResNet (4 residual blocks, 32-64 channels) on 10-s PPG windows
  at 100 Hz (band-pass 0.5-10 Hz, per-window z-score; channels = PPG, 1st, 2nd derivative) plus HR,
  predicting SBP. Per patient, a constant offset = mean(ABP SBP - prediction) over the calibration window.
- **M2 (primary model)** paired-difference CNN: same encoder, shared weights, inputs (calibration window,
  target window) -> predicts SBP_target - SBP_cal. At test time, the prediction is averaged over 10 random
  calibration windows from the calibration period, then added to their mean reference SBP.
- Training: development set only; 10-s windows labelled with median ABP SBP; Huber loss; AdamW 1e-3;
  batch 256; 15 epochs; checkpoint = best validation MAE. M2 training pairs are drawn within the same case
  with time separation 0-120 min. No tuning on analysis cohorts.
- Each 30-s bin estimate = median over the 10-s windows inside it.

## 5. Hypotheses and endpoints
**H3 (primary).** Calibration done before the event fails after insufflation, more than drift over the
same horizon in open surgery.
- Primary endpoint: per-case SBP MAE of M2 over [+1, +15] min.
- Primary test: difference in MAE, insufflated minus open, by linear regression of log(MAE) on group
  plus age, sex, BMI, ASA, baseline (calibration) SBP; HC3 robust SEs; two-sided alpha 0.05.
  Mann-Whitney U also reported.
- Supportive: the same analysis for M0 and M1; the group-level ISO 81060-2-style statistic
  (mean error +/- SD over bins) per group and window; % of cases with MAE <= 10 mmHg.

**H3b (key secondary).** An event-triggered recalibration fixes it.
- Over [+5, +15] min, compare MAE with no recalibration, with event-timed recalibration
  (single simulated cuff value = ABP SBP 30-s median at +3 min, plus N(0, 5 mmHg) noise, used as
  a new offset), and with a randomly timed single recalibration (uniform in [-10, +4] min; same
  number of cuff readings).
- Test: Wilcoxon signed-rank (event-timed vs random-timed), insufflated cohort.

**H1 (secondary).** Within-patient change (H1 post - H1 pre) of SBP, MAP, PAT_ABP, HR, RMSSD and the 8 PPG
shape features. Difference-in-differences vs open with the same covariate-adjusted regression
(untransformed delta). Benjamini-Hochberg FDR across the 13 features.

**H2 (exploratory).** In the insufflated cohort, association of relative compliance drop and PIP rise
with (a) delta SBP and (b) M2 post-event MAE; Spearman and covariate-adjusted regression.

**Robotic subgroup (exploratory).** H3 and H1 estimates in robotic vs laparoscopic; robotic radical
prostatectomy (steep Trendelenburg/lithotomy) vs all others.

## 6. Sensitivity analyses
1. Propensity-matched open controls (1:1 nearest neighbour on age, sex, BMI, ASA, department, baseline SBP).
2. Stricter detection (drop > 30%, PIP rise > 5).
3. Excluding cases with any vasoactive infusion (Orchestra PHEN/NEPI/EPI/DOPA/DOBU/VASO tracks) active in [-15, +15] min.
4. Alternative calibration window [-10, -1] and post window [+1, +30].
5. Cuff noise SD 0 and 8 mmHg for H3b.

## 7. Reporting
Flow diagram with all exclusions. Effect sizes with 95% CIs. All deviations from this plan are listed
in `DEVIATIONS.md` with the date and reason. Null results are reported in full.
