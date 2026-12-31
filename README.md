# PPG blood pressure tracking between recorded cuff readings

Code, analysis plan, and aggregate results for:

> Fatih B. Inan. *Photoplethysmography for Blood Pressure Monitoring Between Recorded Cuff Readings During Laparoscopic and Robotic Surgery.* Manuscript, 2026.

The study is a retrospective analysis of the open [VitalDB](https://vitaldb.net/) database. It asks whether finger photoplethysmography (PPG) improves systolic blood pressure (SBP) estimates between recorded cuff readings, and how much calibration with arterial-line values changes the apparent accuracy.

## Main results

SBP mean absolute error, 1 to 15 min after insufflation, 177 operations:

| Estimator | Recorded cuff (mmHg) | Simultaneous arterial value (mmHg) |
|---|---:|---:|
| Last value held | 21.6 | 18.8 |
| Model without PPG | 15.0 | 14.4 |
| PPG network | 14.8 | 11.1 |
| Recalibrated PPG model | 12.2 | 10.3 |

- PPG helped only after recalibration (2.7 mmHg lower error than the model without PPG, 95% CI 1.6 to 3.9).
- Calibration with arterial values made the PPG network look more accurate than it was with recorded cuffs.
- A ventilator cue for insufflation added little to the timing of recalibration.

The recorded-cuff analyses are exploratory and come from one center. This work does not validate a device.

## Contents

| Path | Contents |
|---|---|
| `ANALYSIS_PLAN.md`, `ANALYSIS_PLAN.sha256` | First-stage plan and its time-stamped hash |
| `DEVIATIONS.md` | Deviations from the plan |
| `scripts/` | First stage: data download, insufflation detection, signal extraction, PPG network, primary analysis |
| `second_stage/protocol/` | Second-stage protocol, written after the first-stage results were known |
| `second_stage/analysis/` | Recorded-cuff estimation, calibration source, simulated cuff error, recalibration timing, figures |
| `second_stage/timing_replays/` | Alternative timing replays (Table S4) |
| `second_stage/results/` | Aggregate results reported in the paper |
| `docs/` | [First-stage overview](docs/first_stage_overview.md), methods, results, and reproduction guide |
| `pilot_caseids.csv` | VitalDB case numbers of the 75 pilot operations, which were excluded |

## Reproduce

No patient-level data are included. The scripts download the recordings from VitalDB.

1. Install the packages in `requirements.txt` (Python 3.12).
2. Copy `pilot_caseids.csv` to `results/prelim/cohort_prelim.csv`, then run the first stage as described in [docs/reproduce.md](docs/reproduce.md) through the real-time detector and `scripts/c4_cuff_error_model.py`. This creates `data/` and `results/`.
3. Run the second stage from the repository root:

```bash
python second_stage/analysis/real_cuff_checks.py main
python second_stage/analysis/real_cuff_checks.py seeds
python second_stage/analysis/sex_subgroup.py
python second_stage/analysis/detection_review.py   # needs the blinded review: see human_review/
python second_stage/analysis/tables.py
python second_stage/analysis/cuff_vs_arterial_anchor.py
python second_stage/analysis/arterial_anchor_network_vs_noppg.py
python second_stage/analysis/contextual_recalibration.py --out second_stage/results/timing
python second_stage/analysis/cuff_error_simulation.py prep
python second_stage/analysis/cuff_error_simulation.py sd 5      # repeat for 0, 3.1, 7.5, 10, 15, 20
python second_stage/analysis/cuff_error_simulation.py merge
python second_stage/analysis/agreement_and_example.py
python second_stage/analysis/make_figures.py
python second_stage/analysis/make_flow_figure.py
```

Results of network training can differ slightly between computers and between CPU and GPU.

## Use of AI tools

A large language model (Claude, Anthropic) was used under the author's direction to write code and run analyses.

## Data and license

VitalDB: Lee H-C, et al. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. Sci Data. 2022;9:279. https://doi.org/10.1038/s41597-022-01411-5. The data have their own terms of use.

Code: [MIT license](LICENSE).
