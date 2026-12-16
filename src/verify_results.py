"""Independent saved-output audit; never imports the training/data metric code.

Run: python src/verify_results.py
Before forecasts exist: python src/verify_results.py --units-only
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

WELLS = {"F12": "NO 15/9-F-12 H", "F11": "NO 15/9-F-11 H", "F14": "NO 15/9-F-14 H"}
EXPECTED_PERIODS = {
    "oof1": ("2014-06-01", "2014-09-30"),
    "oof2": ("2014-10-01", "2014-12-31"),
    "val1": ("2015-01-01", "2015-06-30"),
    "val2": ("2015-07-01", "2015-12-31"),
    "confirmation1": ("2016-01-01", "2016-04-30"),
    "confirmation2": ("2016-05-01", "2016-09-17"),
}
METRICS = ("RMSE", "MAE", "R2")


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scores(actual, forecast):
    """Deliberately independent plain-NumPy implementation."""
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    p = np.asarray(forecast, dtype=np.float64).reshape(-1)
    require(len(a) == len(p) and len(a) > 0, "Invalid metric inputs")
    delta = np.subtract(p, a)
    squared_error = np.dot(delta, delta)
    centered = a - np.mean(a)
    total_variation = np.dot(centered, centered)
    return {"RMSE": float(np.sqrt(squared_error / len(a))),
            "MAE": float(np.abs(delta).sum() / len(a)),
            "R2": float(1.0 - squared_error / total_variation) if total_variation > 1e-12 else np.nan}


def units_audit(root, workbook, raw):
    header = pd.read_excel(workbook, sheet_name="Monthly Production Data", header=None, nrows=2)
    oil_column = header.iloc[0].tolist().index("Oil")
    unit = str(header.iloc[1, oil_column]).strip()
    require(unit == "Sm3", f"Unexpected monthly oil unit: {unit}")
    monthly = pd.read_excel(workbook, sheet_name="Monthly Production Data", skiprows=[1])
    daily = raw.loc[raw.WELL_BORE_CODE.isin(WELLS.values())].copy()
    daily["Year"] = daily.DATEPRD.dt.year
    daily["Month"] = daily.DATEPRD.dt.month
    sums = daily.groupby(["NPD_WELL_BORE_CODE", "Year", "Month"], as_index=False).agg(
        daily_oil_sum=("BORE_OIL_VOL", "sum"), observed_days=("BORE_OIL_VOL", "count"))
    joined = sums.merge(monthly, how="left", left_on=["NPD_WELL_BORE_CODE", "Year", "Month"],
                        right_on=["NPDCode", "Year", "Month"], validate="one_to_one")
    require(joined.Oil.notna().all(), "Daily months lack matching monthly oil entries")
    joined["difference"] = joined.daily_oil_sum - joined.Oil
    require(np.allclose(joined.daily_oil_sum, joined.Oil, rtol=0, atol=1e-7),
            "Daily sums disagree with monthly oil volumes; unit inference unresolved")
    columns = ["Wellbore name", "NPD_WELL_BORE_CODE", "Year", "Month", "observed_days", "daily_oil_sum", "Oil", "difference"]
    joined[columns].to_csv(root / "results/units_monthly_reconciliation.csv", index=False)
    counts = joined.groupby("Wellbore name").size()
    lines = ["# Target-unit audit", "", "The `Monthly Production Data` sheet labels `Oil` as `Sm3` in Excel row 2.",
             f"Summed daily `BORE_OIL_VOL` agrees with the monthly oil column in all {len(joined)} matched well-months for F12, F11, and F14.",
             f"Maximum absolute discrepancy: {joined.difference.abs().max():.12g} Sm3 (floating-point rounding).", "",
             "| Well | Matched months |", "|---|---:|"]
    lines += [f"| {well} | {count} |" for well, count in counts.items()]
    lines += ["", "This corroborates daily `BORE_OIL_VOL` as oil volume accumulated over the calendar day, in standard cubic metres (Sm3). No conversion was applied. A 30-day cumulative forecast is the sum of those daily volumes, also in Sm3. Daily observations are not an instantaneous flow rate or an on-stream-hours-normalized rate.",
              "", "Monthly agreement does not prove that absent daily rows were observed zeros; missing calendar dates remain unknown and are excluded as targets.",
              "", f"Workbook SHA256: `{sha256(workbook)}`", ""]
    (root / "reports/units_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return {"unit": unit, "matched_well_months": int(len(joined)), "max_absolute_difference": float(joined.difference.abs().max())}


def protocol_audit(root):
    path = root / "config/protocol.json"
    p = json.loads(path.read_text(encoding="utf-8"))
    require(p["horizon_calendar_days"] == 30 and p["target"] == "BORE_OIL_VOL", "Protocol target/horizon changed")
    require(p["final_train_cutoff"] == "2015-12-31", "Final training cutoff changed")
    for field, names in [("oof", ["oof1", "oof2"]), ("validation", ["val1", "val2"]),
                         ("confirmation", ["confirmation1", "confirmation2"])]:
        require(p[field] == [list(EXPECTED_PERIODS[n]) for n in names], f"Frozen {field} boundary mismatch")
    return p


def eligible_origins(raw, well, period):
    q = raw.loc[raw.WELL_BORE_CODE.eq(WELLS[well])].set_index("DATEPRD").BORE_OIL_VOL.sort_index().asfreq("D")
    require(not q.index.duplicated().any(), f"Duplicate source dates: {well}")
    history = q.ffill(limit=7)
    start, end = map(pd.Timestamp, EXPECTED_PERIODS[period])
    eligible = []
    for offset in range(179, len(q) - 30):
        if q.index[offset + 1] < start or q.index[offset + 30] > end:
            continue
        if pd.notna(q.iloc[offset]) and history.iloc[offset - 179:offset + 1].notna().all() and q.iloc[offset + 1:offset + 31].notna().all():
            eligible.append(q.index[offset])
    return set(eligible)


def forecast_audit(root, forecasts, raw):
    required = {"well", "period", "model", "origin", "target_date", "lead", "observed", "predicted", "condition"}
    require(required.issubset(forecasts), f"Missing columns: {required - set(forecasts)}")
    require(len(forecasts) > 0, "Forecast table is empty")
    require(forecasts[list(required)].notna().all().all(), "Null forecast metadata/value")
    require(set(forecasts.well) == set(WELLS), "Forecast table must contain exactly F12, F11, F14")
    require(set(forecasts.period).issubset(EXPECTED_PERIODS), "Unknown period names")
    if forecasts.period.str.startswith("confirmation").any():
        require({"confirmation1", "confirmation2"}.issubset(set(forecasts.period)), "Missing confirmation period")
    for column in ["origin", "target_date"]:
        forecasts[column] = pd.to_datetime(forecasts[column], errors="raise")
        require(forecasts[column].eq(forecasts[column].dt.normalize()).all(), f"Non-calendar timestamp: {column}")
    for column in ["observed", "predicted", "lead"]:
        forecasts[column] = pd.to_numeric(forecasts[column], errors="raise")
        require(np.isfinite(forecasts[column]).all(), f"Nonfinite {column}")
    require(forecasts.lead.isin(range(1, 31)).all(), "Leads must be integer days 1..30")
    require(forecasts.predicted.ge(0).all(), "Negative production prediction")
    require(forecasts.observed.ge(0).all(), "Negative observed production")
    require(forecasts.target_date.eq(forecasts.origin + pd.to_timedelta(forecasts.lead, unit="D")).all(), "Target date is not origin + lead")
    key = ["well", "period", "model", "origin", "lead"]
    require(not forecasts.duplicated(key).any(), "Duplicate forecast key")
    require(not forecasts.duplicated(["well", "model", "origin", "lead"]).any(), "Same issued forecast repeated between periods")
    sizes = forecasts.groupby(["well", "period", "model", "origin"]).size()
    require(sizes.eq(30).all(), "Each origin/model must have exactly 30 unique leads")
    require(forecasts.groupby(["well", "period", "origin", "lead"])["observed"].nunique().eq(1).all(), "Observed truth differs between models")
    require(forecasts.groupby(["well", "period", "origin"]).condition.nunique().eq(1).all(), "Condition differs between leads/models")
    rows = []
    all_models = set(forecasts.model)
    all_periods = set(forecasts.period)
    require(set(zip(forecasts.well, forecasts.period)) == {(w, p) for w in WELLS for p in all_periods},
            "Missing well-period evaluation cell")
    for (well, period), cell in forecasts.groupby(["well", "period"], sort=True):
        require(set(cell.model) == all_models, f"Missing comparator model in {well}/{period}")
        start, end = map(pd.Timestamp, EXPECTED_PERIODS[period])
        require(cell.target_date.between(start, end).all(), f"Target crosses {well}/{period} boundary")
        expected = eligible_origins(raw, well, period)
        for model, g in cell.groupby("model"):
            actual = set(g.origin)
            require(actual == expected, f"Origins mismatch {well}/{period}/{model}: missing={len(expected-actual)}, extra={len(actual-expected)}")
        rows.append({"well": well, "period": period, "origins": len(expected), "models": int(cell.model.nunique())})
    source = raw.loc[raw.WELL_BORE_CODE.isin(WELLS.values()), ["WELL_BORE_CODE", "DATEPRD", "BORE_OIL_VOL"]].copy()
    require(not source.duplicated(["WELL_BORE_CODE", "DATEPRD"]).any(), "Duplicate raw well/date")
    source["well"] = source.WELL_BORE_CODE.map({v: k for k, v in WELLS.items()})
    joined = forecasts.merge(source[["well", "DATEPRD", "BORE_OIL_VOL"]], how="left",
                             left_on=["well", "target_date"], right_on=["well", "DATEPRD"], validate="many_to_one")
    require(joined.BORE_OIL_VOL.notna().all(), "An evaluation target is unavailable in raw workbook")
    require(np.allclose(joined.observed, joined.BORE_OIL_VOL, rtol=0, atol=1e-7), "Forecast truth disagrees with raw workbook")
    raw_zero = joined.BORE_OIL_VOL.eq(0)
    require(joined.loc[raw_zero, "observed"].eq(0).all(), "Observed zero was altered")
    origin_values = source.set_index(["well", "DATEPRD"]).BORE_OIL_VOL
    # Reconstruct the declared truth-based condition labels independently.
    for (well, period, origin), g in forecasts.drop_duplicates(["well", "period", "origin", "lead"]).groupby(["well", "period", "origin"]):
        values = g.sort_values("lead").observed.to_numpy()
        level = float(origin_values.loc[(well, origin)])
        require(np.isfinite(level), "Unavailable origin oil observation")
        if np.all(values == 0):
            expected_condition = "shutdown"
        elif level == 0 and np.any(values > 0):
            expected_condition = "restart"
        elif np.any(np.diff(np.r_[level, values] > 0)) or abs(values.mean() - level) / max(level, 50) > .5:
            expected_condition = "transition"
        else:
            expected_condition = "normal"
        require(g.condition.eq(expected_condition).all(), f"Incorrect operating condition for {well}/{period}/{origin}")
    persistence = forecasts.loc[forecasts.model.eq("Persistence")]
    if len(persistence):
        expected_persistence = [origin_values.loc[(w, o)] for w, o in zip(persistence.well, persistence.origin)]
        require(np.allclose(persistence.predicted, expected_persistence, rtol=0, atol=1e-7), "Persistence does not repeat the observed origin")
    return {"rows": int(len(forecasts)), "raw_zero_target_rows": int(raw_zero.sum()), "coverage": rows}


def recompute_metrics(forecasts):
    result = []
    for (well, model), group in forecasts.groupby(["well", "model"], sort=True):
        cells = [(period, g) for period, g in group.groupby("period", sort=True)] + [("ALL", group)]
        for period, g in cells:
            for scope, part in [("full", g)] + [(f"day{lead}", g.loc[g.lead.eq(lead)]) for lead in [1, 7, 15, 30]]:
                result.append({"well": well, "period": period, "model": model, "scope": scope,
                               "n_predictions": len(part), "n_origins": part.origin.nunique(), **scores(part.observed, part.predicted)})
            totals = g.groupby("origin", sort=True)[["observed", "predicted"]].sum()
            result.append({"well": well, "period": period, "model": model, "scope": "cumulative30",
                           "n_predictions": len(totals), "n_origins": len(totals), **scores(totals.observed, totals.predicted)})
    return pd.DataFrame(result)


def compare_metrics(root, independent):
    path = root / "results/metrics.csv"
    if not path.exists():
        return {"status": "not_available", "message": "metrics.csv absent; independent table saved for subsequent comparison"}
    reported = pd.read_csv(path)
    keys = ["well", "period", "model", "scope"]
    require(set(keys + list(METRICS)).issubset(reported), "Reported metrics schema incomplete")
    # Macro rows are aggregates, not raw forecast groups; compare all individual-well rows.
    reported = reported.loc[reported.well.isin(WELLS)].copy()
    reported["scope"] = reported.scope.replace({"all": "full", "all_days": "full", "cumulative": "cumulative30", "total30": "cumulative30", "cumulative_30": "cumulative30"})
    reported["period"] = reported.period.replace({"all": "ALL", "overall": "ALL"})
    require(not reported.duplicated(keys).any(), "Duplicate reported metric key")
    comparison = independent.merge(reported[keys + list(METRICS)], on=keys, suffixes=("_independent", "_reported"), how="outer", indicator=True)
    require(comparison._merge.eq("both").all(), "Reported/independent metric keys do not match")
    maximum = {}
    for metric in METRICS:
        a, b = comparison[f"{metric}_independent"].to_numpy(), comparison[f"{metric}_reported"].to_numpy()
        require(np.allclose(a, b, atol=1e-6, rtol=2e-8, equal_nan=True), f"Independent {metric} mismatch")
        difference = np.abs(a - b)
        maximum[metric] = float(np.nanmax(difference)) if np.isfinite(difference).any() else None
    return {"status": "passed", "matched_rows": len(comparison), "max_absolute_difference": maximum}


def artifacts_audit(root, workbook, forecasts):
    if not forecasts.period.str.startswith("confirmation").any():
        return {"status": "not_applicable"}
    frozen_path = root / "config/frozen_selection.json"
    require(frozen_path.exists(), "Confirmation lacks frozen selection")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    selection = frozen["selection"]
    digest = hashlib.sha256(json.dumps(selection, sort_keys=True, default=str).encode()).hexdigest()
    require(digest == frozen["sha256"], "Frozen configuration hash mismatch")
    require(selection["protocol_sha256"] == sha256(root / "config/protocol.json"), "Protocol changed after freeze")
    require(selection["source_sha256"] == sha256(workbook), "Workbook differs from frozen source")
    for relative, expected in frozen.get("source_code_sha256", {}).items():
        require(sha256(root / relative) == expected, f"Frozen source changed: {relative}")
    import torch
    import joblib
    checked = []
    for well in sorted(forecasts.well.unique()):
        checkpoints = list((root / "models").glob(f"{well}_*_2015-12-31_*.pt"))
        require(len(checkpoints) >= 3, f"Missing final three-seed checkpoints for {well}")
        for path in checkpoints:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            metadata = checkpoint["metadata"]
            require(metadata["cutoff"] == "2015-12-31", f"Checkpoint final cutoff mismatch: {path.name}")
            require(pd.Timestamp(metadata["max_training_target"]) <= pd.Timestamp("2015-12-31"), f"Future training targets: {path.name}")
            require(metadata["data_sha256"] == sha256(workbook), f"Checkpoint data hash mismatch: {path.name}")
            checked.append(path.name)
        for name in ["correction", "Ridge", "XGBoost"]:
            path = root / f"models/{well}_{name}.joblib"
            require(path.exists(), f"Missing final fitted artifact {path.name}")
            artifact = joblib.load(path)
            require(artifact["cutoff"] == "2015-12-31", f"Final cutoff mismatch: {path.name}")
            if name == "correction":
                require(set(artifact["donors"]) == {"oof1", "oof2", "val1", "val2"}, "Unexpected final residual donors")
            checked.append(path.name)
    return {"status": "passed", "frozen_sha256": digest, "final_artifacts_checked": checked,
            "limitation": "Persisted fit metadata and configuration hashes corroborate cutoffs; this is not an independent reconstruction of optimizer inputs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--units-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "results").mkdir(exist_ok=True)
    (root / "reports").mkdir(exist_ok=True)
    workbook = args.workbook or root / "data/Volve production data.xlsx"
    raw = pd.read_excel(workbook, sheet_name="Daily Production Data")
    raw["DATEPRD"] = pd.to_datetime(raw.DATEPRD)
    audit = {"verifier": "independent pandas/NumPy computation; no training/data imports", "source_sha256": sha256(workbook)}
    try:
        protocol_audit(root)
        audit["units"] = units_audit(root, workbook, raw)
        if not args.units_only:
            forecast_path = args.forecasts or root / "results/forecasts.csv.gz"
            require(forecast_path.exists(), f"Forecast file not found: {forecast_path}")
            forecasts = pd.read_csv(forecast_path)
            audit["forecast_sha256"] = sha256(forecast_path)
            audit["forecast_checks"] = forecast_audit(root, forecasts, raw)
            metrics = recompute_metrics(forecasts)
            metrics.to_csv(root / "results/metrics_independent.csv", index=False, float_format="%.15g")
            audit["metric_comparison"] = compare_metrics(root, metrics)
            audit["artifacts"] = artifacts_audit(root, workbook, forecasts)
        audit["status"] = "passed_units_only" if args.units_only else "passed"
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        (root / "results/independent_verification.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        raise
    filename = "units_verification.json" if args.units_only else "independent_verification.json"
    (root / "results" / filename).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
