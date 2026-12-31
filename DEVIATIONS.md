# Deviations from ANALYSIS_PLAN.md v1.0

1. **2026-10-03, post hoc sensitivity analyses S6/S7 (added after seeing Figure 1).** The mean arterial SBP
   starts rising ~3-4 min before the ventilator-detected event (also before the pseudo-event in open surgery,
   so likely incision/trocar stimulation and/or detection lag). Because the pre-specified calibration window
   ends at -1 min, we added calibration windows [-15, -5] (S6) and [-20, -10] (S7). Labelled post hoc everywhere.
2. **2026-10-03, bug fix before final numbers.** In the first run, the M1/M2 calibration was computed once at
   inference with the primary window, so sensitivity S4a (calibration [-10,-1]) changed only M0/const.
   Fixed: M1/M2 are now recalibrated per calibration window. Primary-window results are unaffected (same draws).
3. **Exclusions not anticipated in the plan:** 19 cohort cases had the analysis window outside the recording;
   145 cases had no 30-s bin with >= 10 valid PPG and ABP beats (mostly no usable arterial line in the window).
   Both follow from the plan's rules but are listed here for the flow diagram.
4. **Plan section 2, second visual check of detections.** The check of 50 detections was done by an AI model (Claude, Anthropic)
   that was not blinded to the detected time. The author repeated it blind on 31 December 2026, after the results
   were known: a step was marked in 39 of 50 detections, all within 2.2 min of the detected time.
