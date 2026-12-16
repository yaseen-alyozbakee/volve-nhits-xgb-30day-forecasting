# N-HiTS-XGB: Thirty-Day Oil Production Forecasting (Volve Field)

N-HiTS neural forecaster with an XGBoost residual correction, blended with persistence.

Part of my M.Sc. thesis *Predicting Oil Production Using Hybrid Machine Learning Methods* (Petroleum Reservoir Engineering, Iran University of Science and Technology, 2026). The thesis document itself is not published here; this repository contains the code only.

## Overview
Forecasts the next 30 calendar days of oil volume for three Volve wells trained independently. A compact univariate N-HiTS core gives the base forecast, XGBoost corrects its residuals using historical oil and operating summaries, and the result is blended with persistence. Selection is fixed on 2015 validation and hashed before the 2016 confirmation periods are forecast. The `Tier3_oracle/` folder holds a separate run that uses recorded future operating data, as an upper bound rather than a forecast.

## Data
Daily production data from the **Equinor Volve open dataset** (2018 release, `Volve production data.xlsx`, sheet *Daily Production Data*). Download it from Equinor's data-sharing page (https://www.equinor.com/energy/volve-data-sharing) and use it under Equinor's licence terms. The raw data, trained models and outputs are not included in this repository.

## Project structure
Run stages with `run.py` (`prepare`, `screen`, `refine`, `freeze`, `evaluate`, `all`). Full protocol and interpretation are in `DETAILS.md`, `prior_audit.md` and `config/`.

## Results
See `DETAILS.md` for the protocol and the scripts in `src/` (`summarize.py`, `verify_results.py`, `final_audit.py`) to regenerate the results.

## How to run
```bash
python -m venv .venv
pip install -r requirements.txt   # install the PyTorch build that matches your machine first
python run.py all
```

## Tech stack
Python, PyTorch (N-HiTS), XGBoost, scikit-learn, pandas

## About
This repository is one of a series of seven forecasting projects on the Volve field: five hybrid models I developed and two published models I reproduced.

Author: **Yaseen Nashwan Al-Yozbakee**, Petroleum Engineer (M.Sc. Reservoir Engineering, IUST).
