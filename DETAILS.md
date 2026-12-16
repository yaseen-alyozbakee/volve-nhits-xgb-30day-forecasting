# Hybrid 6: retrospective Volve research

Read `reports/SUMMARY_AR.md` for the concise Arabic findings and `reports/REPORT_AR.md` for detailed evidence and acceptance decisions. All reported numbers are executed results. The project forecasts the **next 30 calendar-day oil volumes** (`BORE_OIL_VOL`, Sm³ for each day), with separate day-30 and cumulative-30 scoring. No 60-day claim is made unless the explicit 30-day acceptance criteria pass.

## Run

Python 3.12.10 was used with the exact package versions in `requirements.txt`. The observed GPU environment was PyTorch **2.11.0+cu128**, CUDA enabled, NVIDIA GeForce RTX 5060 Laptop GPU. Models also support CPU inference. Bitwise reproducibility is expected only with identical hardware/software; finite-precision CPU/GPU differences are possible.

The existing environment can run the copied project without changing either original project:

```powershell
Set-Location 'C:\Users\PC\Desktop\Hybrid6_Research_Final'
$researchPython = 'C:\Users\PC\Desktop\المشروع الاول\Volve_Oil_Forecasting\.venv\Scripts\python.exe'
& $researchPython -X utf8 run.py all
& $researchPython -X utf8 src/summarize.py
& $researchPython -X utf8 src/verify_results.py
& $researchPython -X utf8 src/final_audit.py
& $researchPython -X utf8 src/write_report.py
& $researchPython -X utf8 src/inference.py --well F12 --origin 2016-03-31 --output results/example_forecast.csv
```

For an independent environment, create a Python 3.12 virtual environment, install the matching PyTorch build appropriate for the machine using [official PyTorch installation instructions](https://pytorch.org/get-started/locally/), and `python -m pip install -r requirements.txt`. No imports or model dependencies point to the previous research directories. The raw workbook copy is included; its SHA-256 is `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`.

`run.py` stages are `prepare`, `screen`, `refine`, `freeze`, `evaluate`, and `all`. Completed model fits and predictions are cached. `all` resumes identical work; it does not represent an independent fresh replication. For a fresh replication, copy `run.py`, `src/`, `requirements.txt`, `config/protocol.json`, and the workbook into a new project with empty `models`, `logs`, `results`, and `figures` directories, then run the same commands. Changes to data, features, or selection rules require a new research directory and new frozen configuration. Do not relabel a revised analysis as an untouched test.

For deployed predictions, pass `--model` with the selected name recorded in `config/frozen_selection.json`: supported names are `NHiTS_XGB`, `NHiTS`, `NHiTS_Persistence`, `Ridge_XGB`, `Ridge`, `XGBoost`, `Historical_mean`, or `Persistence`. The default is the requested N-HiTS + XGBoost hybrid. `--workbook` can supply a workbook with the same daily schema. Final models require origins at or after 2015-12-31 and 180 calendar days of usable preceding observations; no future target values are required for inference. Forecast dates beyond the data endpoint are supported, but no true values or evaluation claim is available there.

## Protocol and interpretation

See `config/protocol.json`, `results/split_manifest.csv`, `results/protocol_review.md`, and `reports/prior_audit.md`. Three wells are trained independently. Each origin issues all 30 days directly after origin-day values become available. Models are fixed within validation folds and throughout both confirmation periods. Later origins use observations available by that later day. Parameters never update using confirmation targets.

The prior studies had already inspected Volve, including 2015–2016. Thus this is **retrospective confirmation/development, not a pristine test**. Model/configuration/seed ensemble/correction/blending choices use only 2015 validation. The selection is saved and hashed before forecasting the 2016 confirmation periods. Full target windows cannot cross period boundaries. The 29 omitted origins around each boundary are intentional.

Missing dates are calendar gaps, not zero production. Oil history is forward-filled causally for at most seven days, and all models use the same eligibility: 180 usable days, observed origin, and all 30 observed target days. Longer missing-history gaps invalidate affected windows. No evaluation target is imputed. There is no use of actual future operating hours, pressures, choke or temperature. Historical operating variables are observed by the origin under the assumed day-end reporting schedule; this ignores real-world measurement publication latency, which the workbook does not specify.

N-HiTS uses only oil history. XGBoost uses historical oil/operating summaries, lead, and base forecast. Neural normalization uses each historical window only. Ridge learns median imputation and scaling from its fitting windows only; XGBoost uses native missing-value handling. All predictions are constrained nonnegative. A three-seed mean (11,29,47) defines both base OOF residual-training forecasts and final inference. OOF fits train only before each held-out target period. Neural training uses fixed steps; no held-out OOF outcomes choose early stopping.

The code implements a compact, custom-trained univariate N-HiTS core following [Nixtla's implementation](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nhits.py). See `src/NHITS_IMPLEMENTATION.md` for fidelity and deliberate trainer differences. It is not the installed NeuralForecast package. Previous30 comparison reuses the recovered TCN–GRU architecture with documented preprocessing/protocol adaptations; it is not an exact replication of the old split.

The predefined validation objective equally weights wells and periods and averages normalized RMSE and MAE: `0.5 * (RMSE / persistence_RMSE + MAE / persistence_MAE)`. Eighteen neural configurations are screened on F12; two are shortlisted for three-seed multiwell refinement. Standalone models are tuned separately. A zero-correction validation ablation was added before freezing to avoid attributing persistence blending to XGBoost. A single alternative is a validation-weighted Ridge/XGBoost ensemble.

Paired uncertainty resamples consecutive calendar-origin blocks within a period, with 60-day primary blocks and 30/90-day sensitivity. The periods have 92 and 111 overlapping origins, so effective block counts are low. Intervals are descriptive, conditional on fitted models, and do not establish a prospective generalization guarantee or include training-data uncertainty.

## Inspectable outputs

- `config/`: full search families, shortlist, protocol, immutable selected settings and SHA-256.
- `logs/`: append-only experiment starts/completions/failures, console logs and neural optimization histories.
- `models/`: neural checkpoints, tree/linear/preprocessing artifacts and previous-hybrid checkpoints.
- `data/`: workbook copy, calendar data, common-window manifests and prepared-array cache.
- `results/forecasts.csv.gz`: well, period, model, origin, target date, lead, observed volume, prediction, descriptive condition.
- `results/residual_oof_forecasts.csv.gz`: temporal ensemble forecasts used for final correction training.
- `results/metrics.csv` and `metrics_independent.csv`: daily/full/lead/cumulative metrics computed independently.
- `results/*validation*.csv`, `neural_screen.csv`, `neural_shortlist.csv`, `seed_variability.csv`: complete rankings, ablations and seed results.
- `results/paired_uncertainty.csv`, `acceptance.csv`, `condition_metrics.csv`, and `macro_metrics.csv`: individual acceptance and uncertainty evidence.
- `results/reload_causality_checks.json`: checkpoint reload and future-data mutation verification.
- `figures/`: representative forecast paths and lead-specific error curves.
- `reports/`: Arabic findings, prior-methodology audit and workbook units reconciliation.

The workbook and earlier project/results are never overwritten. A copy of the previous user's request may be retained in `reports/request.txt` for traceability. No literature search was repeated.
