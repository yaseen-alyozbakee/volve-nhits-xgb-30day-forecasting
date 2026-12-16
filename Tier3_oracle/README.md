# Hybrid 6 with actual future operating information

This is the user-requested retrospective **Oracle** follow-up to `Hybrid6_Research_Final`. The trained hybrid receives actual operating measurements from each of the next 30 calendar dates. Its accuracy is conditional on those supplied measurements. It does not establish accuracy from information available at forecast issuance, or from imperfect future operating plans.

Read `reports/RESULTS_AR.md` for the actual Arabic results and acceptance decisions. The primary configuration, selected on 2015 validation before scoring this experiment on 2016, is N04 N-HiTS plus an XGBoost residual corrector using all nine future operating channels. It improves pooled per-well errors over the original hybrid, but **does not achieve consistent acceptance across wells and periods**. The original research files are preserved separately.

## What was trained

The existing N04 N-HiTS checkpoints and temporal out-of-fold predictions are retained, using the mean of seeds 11, 29 and 47 throughout. The custom N-HiTS core is documented in `src/NHITS_IMPLEMENTATION.md`. Its neural weights are not retrained in this follow-up. The XGBoost residual correctors are retrained with either no future information (control), future hours only, or all nine operating channels. Standalone XGBoost receives the same future inputs for fair comparisons.

The selected full-operations corrector uses depth 4, 500 trees, learning rate 0.03, regularization 50, minimum child weight 20, recency 365 days, and seed 11. It applies the full learned correction and then blends 75% corrected N-HiTS with 25% persistence. A validation-selected rule forces zero production when the supplied future hours are zero. A source exception to the hours-zero rule was retained in training and evaluation.

Future inputs: `ON_STREAM_HRS`, `AVG_CHOKE_SIZE_P`, `AVG_WHP_P`, `AVG_WHT_P`, `AVG_DOWNHOLE_PRESSURE`, `AVG_DOWNHOLE_TEMPERATURE`, `AVG_DP_TUBING`, `AVG_ANNULUS_PRESS`, `DP_CHOKE_SIZE`. Missing future operating values are retained with missing flags and XGBoost's native handling. Future oil, gas, water and injected-water volumes are excluded. Same-day future pressure and temperature measurements may indirectly reveal production state; this is one reason these results are Oracle results.

## Reproduce the delivered experiment

Python 3.12.10 and the pinned versions in `requirements.txt` were used, with PyTorch 2.11.0+cu128 and an RTX 5060 Laptop GPU. XGBoost runs on CPU. CPU neural inference is also supported. No runtime imports point to another research project.

```powershell
Set-Location 'C:\Users\PC\Desktop\Hybrid6_Future_Operations_Oracle'
$oraclePython = 'C:\Users\PC\Desktop\المشروع الاول\Volve_Oil_Forecasting\.venv\Scripts\python.exe'
& $oraclePython -X utf8 oracle.py all
& $oraclePython -X utf8 report.py
& $oraclePython -X utf8 src/package_manifest.py --verify
```

Stages are `prepare`, `select`, `evaluate`, and `all`. `prepare` audits the included source and prepares scenario arrays in memory; the supplied historical arrays are loaded from `data/prepared.joblib`. `all` resumes cached completed fits. It does not claim a fresh independent replication. Regenerating reports may change compressed-file bytes or rendered metadata; regenerate the manifest after intentional changes.

For a fresh **tree-training** replication, copy this project to a new directory, retain the included source, data and frozen neural references, and empty the new directory's `results/cache` and `logs` before running `oracle.py all`. Do not modify the existing delivered evidence. The final tree models will be overwritten in that new directory. This repeats the follow-up on the fixed prior neural ensemble. `src/neural.py` also includes its training functions; the complete prior architecture-search campaign remains in the original research project and is not rerun here.

For an independent environment, install a suitable PyTorch build and the versions in `requirements.txt`. GPU and CPU floating-point results can differ slightly; the recorded maximum reload difference was below 0.00002 Sm³.

## Make a conditional prediction

The interface **requires an explicit future operating scenario file**. It never silently reads future operations from the history workbook.

```powershell
& $oraclePython -X utf8 infer.py --well F12 --origin 2016-03-31 --future-operations results/actual_future_operating_inputs.csv.gz --group operations --output results/my_conditional_prediction.csv
```

The scenario CSV must contain `target_date` and all nine allowed operating columns for `--group operations`; `--group hours` only requires `ON_STREAM_HRS`. Provide exactly the 30 daily dates following the origin. Optional `well` and `origin` columns are used to filter a combined file. The supplied example is measured future data from the retrospective evaluation, not a prospective operating plan. Use `--workbook` to supply a history workbook with the original daily schema. History requires an observed origin and 180 usable calendar days; missing oil history is forward-filled for at most seven days. Final models require origins on or after 2015-12-31. The function truncates historical inputs at the origin before creating features.

## Time splits and evidence

Each well is trained independently. Residual targets use prior temporal OOF ensemble forecasts: June–September 2014, October–December 2014, January–June 2015, and July–December 2015. Validation only uses earlier donor folds. Hyperparameters, feature-group choice, correction and blending weights, and the zero-hours gate are selected on the two 2015 periods with equal weights for wells and periods. The frozen selection hash is `b12646d451ebe2c875849ea2c4b03dc4906a59a1383c12a2a9979f1b9f9ea007`.

All final fits stop at 2015-12-31; no parameters are updated using 2016 targets. Each later origin can use newly observed history through that origin. Confirmation target periods are 2016-01-01 through 2016-04-30 and 2016-05-01 through 2016-09-17. Windows stay entirely within each period: 92 and 111 origins per well, identical to the original research. Observed zero production is retained; unavailable targets are never filled. These periods were already inspected previously, so this is a retrospective development/confirmation experiment, not an untouched test.

The oil target is `BORE_OIL_VOL`, daily volume in Sm³. Full-horizon daily errors, individual leads 1/7/15/30, and cumulative 30-day production are scored separately. Macro scores are unweighted means of well scores. Paired uncertainty uses 2,000 moving-block resamples, primary block length 60 daily origins and sensitivity at 30/90. These intervals are descriptive because the periods are short and nonstationary; they do not include training uncertainty.

## Files

- `config/`: protocol, search settings and immutable frozen selection.
- `models/`: 45 retained neural checkpoints and 15 newly trained final tree models.
- `reference/`: prior frozen choice, forecasts, OOF ensemble arrays and neural seed results.
- `data/`: workbook and prepared history arrays. Workbook SHA-256: `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`.
- `logs/`: 150 completed tree fits, validation and confirmation, and execution logs.
- `results/comparison_forecasts.csv.gz`: 237,510 scored rows across 13 models/ablations, with well, origin, target date, lead, observed, predicted and scenario.
- `results/actual_future_operating_inputs.csv.gz`: actual supplied future covariates; no future production volumes.
- `results/metrics.csv`, `metrics_independent.csv`, `macro_metrics.csv`: separately checked metric calculations.
- `results/acceptance.csv`, `condition_metrics.csv`, `paired_uncertainty.csv`: complete acceptance, descriptive operating-condition and uncertainty results.
- `results/validation_grid.csv`, `validation_ranking.csv`, `standalone_validation.csv`, `standalone_ranking.csv`: all validation choices.
- `results/verification.json`, `inference_checks.json`: truth and coverage checks, checkpoint reload and future-production mutation checks.
- `reports/RESULTS_AR.md`, `figures/`: Arabic findings and forecast comparisons.

No 60-day performance claim is made. The user-authorized use of future operating measurements changes the information set; comparisons with origin-only models quantify the benefit of that added information, not a deployable forecasting advantage.

<!-- RESEARCH_FIGURES_START -->

## Research figures and comparison tables

Read `reports/HYBRID6_VISUAL_REPORT_AR.pdf` or `reports/VISUAL_APPENDIX_AR.md`. The existing Arabic report also embeds all ten new figure families. Figures are exported to `figures/publication/` as 300-dpi PNG, vector PDF and SVG. Exact chart tables are in `results/visual_tables/`. This package compares the original frozen `NHiTS_XGB` with `Oracle_operations_hybrid`; the later retuned causal control is not silently substituted for the original.

`build_research_figures.py` uses the research Python environment and recomputes metrics from saved predictions, checking the independent metrics. `build_visual_report.py` uses the bundled Codex Python environment with ReportLab and local Arabic text dependencies in `report_support/`. Re-running these scripts changes report artifacts only and never trains or selects models. Optional report-only dependencies are listed in `requirements-report.txt`; they do not change the trained-model environment. Fonts use Windows Arial. The PDF uses large landscape pages for readable scientific plates.

The figure catalog identifies source tables. `results/visual_pack_verification.json` stores hashes, cohort checks and numerical validation; `results/visual_report_pages.json` identifies PDF pages. Descriptive intervals are not prediction bands or evidence of significance. The final source/model hashes are preserved.

