# Reproduction guide

## Rebuild the portfolio figure without patient data

From the repository root, install the existing requirements, then run:

```powershell
python -m pip install -r requirements.txt
python docs/plot_summary.py
```

This reads only `docs/summary/recalibration.csv` and recreates `docs/figures/recalibration-overview.png`. The two original study figures are exported from saved research outputs; regenerating them requires the analysis outputs below.

## Re-run the research analysis

The following is the original research pipeline. Full extraction and training require separately obtained VitalDB recordings, internet access, substantial compute and storage, and pilot-stage outputs. The portfolio update verified the displayed summaries from saved results and did not rerun this pipeline end to end.

Before the confirmatory cohort step, `results/prelim/cohort_prelim.csv` must exist because `build_cohort_full.py` excludes those pilot cases. See the feasibility/pilot scripts, including `extract_prelim.py`. Create required output folders before running scripts that assume they exist. The original pipeline table is a stage map, not an unattended one-command workflow.

## Contents

| File | Purpose |
|---|---|
| `ANALYSIS_PLAN.md` | Original analysis plan with locally recorded timestamp |
| `ANALYSIS_PLAN.sha256` | SHA-256 hash of the plan and the time it was recorded (2026-10-03T14:21:47-04:00) |
| `DEVIATIONS.md` | Deviations from the plan |
| `scripts/` | All analysis code (see pipeline below) |

Verify file integrity with `sha256sum ANALYSIS_PLAN.md` (expected `02a6786068eb0898a41bc423d03b1f91cfe7c28e642313bbadfda44a57353676`).

## Data

The repository includes aggregate presentation summaries only. Source signals and clinical records are downloaded separately from the public VitalDB API
(`api.vitaldb.net`) by the scripts. Use of VitalDB is subject to its data use agreement; please cite
Lee H-C et al., "VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients," *Sci Data* 9, 279 (2022).

## Pipeline

Run all commands from the repository root. `N` is the number of parallel worker processes.

| Step | Command | Output |
|---|---|---|
| 1. Case and track lists, signal availability | `python scripts/fetch_data.py` | `data/` |
| 2. Offline insufflation detection | `python scripts/detect_insufflation.py` | `results/feasibility/` |
| 3. Cohorts and model-development set | `python scripts/build_cohort_full.py` | `results/full/cohort.csv`, `devset.csv` |
| 4. Visual check of detections | `python scripts/validate_confirmatory.py` | `results/full/validation50_*.png` |
| 5. Signal extraction | `python scripts/extract_full.py cohort N`, `... dev N`, `... devmap N` | `results/full/beats`, `wave`, `dev`, `dev_map` |
| 6. Model training (M1, M2, M2-MAP) | `python scripts/models.py train m1`, `... train m2`, `... train m2 results/full/dev_map _map` | `results/full/*.pt` |
| 7. Primary analysis | `python scripts/analyze_full.py bins`, then `... stats` | `results/full/` |
| 8. Real-time ventilator detector | `python scripts/online_detector.py load`, then `python scripts/online_detector.py` | `results/online/` |
| 9. Post hoc analyses | `c1_trigger_comparison.py`, `c1_delay_sensitivity.py`, `c2_event_aware_baseline.py`, `c3_tracking_metrics.py`, `c4_cuff_error_model.py`, `c4_cuff_initialised.py`, `c5_confounders.py load` then `c5_confounders.py`, `c6_pleth_artifacts.py`, `c7_map.py infer` | `results/c1_online`, `results/c2` ... `results/c7` |
| 10. Figures | `figures.py`, `fig_triggers_final.py`, `c1_figure.py`, `flow_diagram.py` | `figures/` |

`extract_prelim.py`, `analyze_prelim.py`, `probe_*.py` and `validate_detection.py` belong to the feasibility and pilot
stage (75 pilot cases, excluded from all confirmatory analyses); `extract_full.py` reuses functions from `extract_prelim.py`.

## Environment

Python 3.12 with the packages in `requirements.txt` (recorded research environment). Model training used
PyTorch with CUDA on a single consumer GPU; CPU training is possible but slower; exact numerical replication can depend on software and hardware determinism.

## License

Code: MIT (see `../LICENSE`). The VitalDB data are not covered by this license.
