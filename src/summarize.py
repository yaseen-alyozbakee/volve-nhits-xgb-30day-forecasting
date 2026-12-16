"""Independent descriptive scoring, paired temporal uncertainty and figures.

Run after evaluation: python src/summarize.py --root <delivery-folder>
No fitting, tuning, simulation, or selection from confirmation outcomes occurs.
RMSE/MAE/R2 use sklearn. ALL combines observed forecast pairs descriptively;
moving-block uncertainty is computed separately within each well and period.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SCOPES = ("full", "day1", "day7", "day15", "day30", "cumulative30")
CONDITIONS = ("normal", "shutdown", "restart", "transition")
SEED = 20261008
BLOCK_LENGTHS = (60, 30, 90)
HORIZON = 30
COLORS = {
    "NHiTS_XGB": "#1767A6", "Persistence": "#666666", "NHiTS": "#D58A16",
    "XGBoost": "#A94164", "Ridge_XGB": "#694B96", "Ridge": "#728A32",
    "Historical_mean": "#929029", "Previous30_retrained": "#248784",
    "NHiTS_Persistence": "#BF6630",
}
STYLES = {"NHiTS_XGB": "-", "Persistence": ":", "NHiTS": "--", "XGBoost": "-.",
          "Ridge_XGB": "-", "Ridge": "--", "Historical_mean": ":", "Previous30_retrained": "-."}
STYLES["NHiTS_Persistence"] = "--"
LABELS = {"NHiTS_XGB": "N-HiTS + XGBoost", "NHiTS": "N-HiTS", "Ridge_XGB": "Ridge + XGBoost",
          "Historical_mean": "Historical mean", "Previous30_retrained": "Previous 30-day hybrid"}
LABELS["NHiTS_Persistence"] = "N-HiTS + persistence"


def score(y, prediction):
    """R2 is undefined for constant truth; retain NaN rather than force zero."""
    y, prediction = np.asarray(y, float).ravel(), np.asarray(prediction, float).ravel()
    if not len(y):
        return dict(RMSE=np.nan, MAE=np.nan, R2=np.nan)
    return dict(RMSE=float(np.sqrt(mean_squared_error(y, prediction))),
                MAE=float(mean_absolute_error(y, prediction)),
                R2=float(r2_score(y, prediction, force_finite=False)) if len(y) > 1 and np.ptp(y) > 0 else np.nan)


def _scope_arrays(y, prediction, scope):
    if scope == "full":
        return y, prediction
    if scope == "cumulative30":
        return y.sum(axis=1, keepdims=True), prediction.sum(axis=1, keepdims=True)
    lead = int(scope[3:]) - 1
    return y[:, lead:lead + 1], prediction[:, lead:lead + 1]


def _matrices(group):
    """Exact origin/lead alignment; input must already be one model and period."""
    group = group.sort_values(["origin", "lead"])
    origins = pd.DatetimeIndex(group.origin.unique()).sort_values()
    truth = group.pivot(index="origin", columns="lead", values="observed").reindex(index=origins, columns=range(1, 31))
    predictions = group.pivot(index="origin", columns="lead", values="predicted").reindex(index=origins, columns=range(1, 31))
    if truth.isna().any().any() or predictions.isna().any().any():
        raise ValueError("Incomplete origin horizon encountered")
    return origins, truth.to_numpy(float), predictions.to_numpy(float)


def read_forecasts(path):
    frame = pd.read_csv(path, parse_dates=["origin", "target_date"])
    required = {"well", "period", "model", "origin", "target_date", "lead", "observed", "predicted", "condition"}
    if not required.issubset(frame.columns):
        raise ValueError("Missing forecast fields: " + str(sorted(required - set(frame.columns))))
    keys = ["well", "period", "model", "origin", "lead"]
    if frame.empty or frame.duplicated(keys).any():
        raise ValueError("Empty forecasts or duplicated forecast keys")
    if not np.isfinite(frame[["observed", "predicted"]].to_numpy()).all():
        raise ValueError("Forecasts contain non-finite observed/predicted values")
    if not frame.lead.isin(range(1, 31)).all() or not (frame.target_date == frame.origin + pd.to_timedelta(frame.lead, unit="D")).all():
        raise ValueError("Invalid lead or target-date alignment")
    if not frame.condition.isin(CONDITIONS).all():
        raise ValueError("Unknown truth-based condition label")
    counts = frame.groupby(keys[:-1], observed=True).size()
    if not counts.eq(HORIZON).all():
        raise ValueError("Each origin/model must contain exactly 30 leads")
    if not frame.groupby(keys[:-1], observed=True).condition.nunique().eq(1).all():
        raise ValueError("Condition changes across a single origin's horizon")
    # Verify identical evaluation support, observations and labels for every model.
    for (well, period), group in frame.groupby(["well", "period"], sort=True):
        reference = None
        for model, part in group.groupby("model", sort=True):
            comparable = part.sort_values(["origin", "lead"])[["origin", "lead", "observed", "condition"]].reset_index(drop=True)
            if reference is None:
                reference = comparable
            elif not comparable.equals(reference):
                raise ValueError(f"Model support/truth differs for {well}/{period}/{model}")
    return frame


def metric_tables(frame):
    rows, condition_rows = [], []
    for well, well_frame in frame.groupby("well", sort=True):
        periods = list(well_frame.period.unique()) + ["ALL"]
        for period in periods:
            period_frame = well_frame if period == "ALL" else well_frame.loc[well_frame.period.eq(period)]
            for model, group in period_frame.groupby("model", sort=True):
                origins, y, pred = _matrices(group)
                origin_conditions = group.groupby("origin").condition.first().reindex(origins).to_numpy()
                for scope in SCOPES:
                    ys, ps = _scope_arrays(y, pred, scope)
                    rows.append(dict(well=well, period=period, model=model, scope=scope,
                                     **score(ys, ps), n_origins=len(origins), n_predictions=ys.size))
                    for condition in CONDITIONS:
                        take = origin_conditions == condition
                        condition_rows.append(dict(well=well, period=period, model=model, scope=scope, condition=condition,
                                                   **score(ys[take], ps[take]), n_origins=int(take.sum()),
                                                   n_predictions=int(take.sum() * ys.shape[1])))
    metrics = pd.DataFrame(rows)
    macro = metrics.groupby(["period", "model", "scope"], sort=True).agg(
        RMSE=("RMSE", "mean"), MAE=("MAE", "mean"), R2=("R2", "mean"),
        n_wells=("well", "nunique"), n_wells_R2_defined=("R2", "count"),
        n_origins=("n_origins", "sum"), n_predictions=("n_predictions", "sum")).reset_index()
    macro["weighting"] = "equal-weight mean of per-well metrics; R2 averages defined values only"
    return metrics, macro, pd.DataFrame(condition_rows)


def component_selection(root, selection):
    primary = selection["strongest_primary_component"]
    baseline = pd.read_csv(root / "results/baseline_validation.csv")
    # Use frozen winning baseline configurations, never confirmation rankings.
    objectives = {}
    for kind, model in [("ridge", "Ridge"), ("xgb", "XGBoost")]:
        config = selection["baseline_names"][kind]
        subset = baseline.loc[baseline.config.eq(config)]
        if subset.empty:
            raise ValueError(f"Frozen baseline {config} absent from validation evidence")
        if subset.duplicated(["well", "period"]).any():
            raise ValueError("Duplicate baseline-validation cells")
        objectives[model] = float(subset.objective.mean())
    alternative = min(objectives, key=lambda model: (objectives[model], model))
    return {"NHiTS_XGB": primary, "Ridge_XGB": alternative}, objectives


def _gain(model_error, reference_error):
    return 100.0 * (1.0 - model_error / reference_error) if reference_error > 0 else np.nan


def acceptance_table(metrics, macro, components):
    rows = []
    combined = pd.concat([metrics, macro.assign(well="MACRO")], ignore_index=True)
    for (well, period), group in combined.groupby(["well", "period"], sort=True):
        lookup = group.set_index(["model", "scope"])
        for hybrid, component in components.items():
            if (hybrid, "full") not in lookup.index:
                continue
            hybrid_full, persistence, standalone = [lookup.loc[(m, "full")] for m in (hybrid, "Persistence", component)]
            day30 = lookup.loc[(hybrid, "day30")]
            rmse_gain, mae_gain = _gain(hybrid_full.RMSE, persistence.RMSE), _gain(hybrid_full.MAE, persistence.MAE)
            tests = dict(RMSE_gain_at_least_10pct=bool(rmse_gain >= 10),
                         MAE_gain_at_least_5pct=bool(mae_gain >= 5),
                         RMSE_better_than_component=bool(hybrid_full.RMSE < standalone.RMSE),
                         MAE_better_than_component=bool(hybrid_full.MAE < standalone.MAE),
                         day30_R2_positive=bool(day30.R2 > 0))
            rows.append(dict(well=well, period=period, model=hybrid, strongest_component=component,
                             RMSE=float(hybrid_full.RMSE), MAE=float(hybrid_full.MAE),
                             persistence_RMSE=float(persistence.RMSE), persistence_MAE=float(persistence.MAE),
                             RMSE_gain_pct=rmse_gain, MAE_gain_pct=mae_gain,
                             component_RMSE=float(standalone.RMSE), component_MAE=float(standalone.MAE),
                             day30_R2=float(day30.R2), **tests, allpass=all(tests.values())))
    return pd.DataFrame(rows)


def _block_starts(origins, length):
    """Non-circular moving blocks; never bridge a missing origin/calendar day."""
    days = origins.to_numpy(dtype="datetime64[D]").astype(np.int64)
    if len(days) < length:
        return np.empty(0, dtype=int)
    # Strictly sorted unique days means equal span implies all interior days exist.
    candidates = np.arange(len(days) - length + 1)
    return candidates[(days[candidates + length - 1] - days[candidates]) == length - 1]


def _replicate_metrics(y, prediction, index):
    """Batched bootstrap metrics from per-origin sufficient statistics."""
    error = prediction - y
    origin_mse, origin_mae = np.square(error).mean(axis=1), np.abs(error).mean(axis=1)
    mse = origin_mse[index].mean(axis=1)
    mae = origin_mae[index].mean(axis=1)
    truth_mean = y.mean(axis=1)[index].mean(axis=1)
    truth_second_moment = np.square(y).mean(axis=1)[index].mean(axis=1)
    variance = np.maximum(truth_second_moment - np.square(truth_mean), 0)
    nonconstant = y.max(axis=1)[index].max(axis=1) > y.min(axis=1)[index].min(axis=1)
    r2 = np.full_like(mse, np.nan)
    np.divide(mse, variance, out=r2, where=(variance > 1e-12) & nonconstant)
    r2 = 1 - r2
    return {"RMSE": np.sqrt(mse), "MAE": mae, "R2": r2}


def paired_uncertainty(frame, components, repetitions=2000):
    """Percentile 95% CIs, paired conditional on fixed trained model predictions.

    Each bootstrap draw concatenates ceil(n/block) independently sampled moving
    blocks and truncates to n origins. Whole horizon rows remain together. The
    same origin draw is used for model and comparator. No IID horizon resampling.
    A period shorter than a block, or with no eligible contiguous block, yields
    no interval rather than silently using shorter or cross-period blocks.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for (well, period), group in frame.groupby(["well", "period"], sort=True):
        arrays = {model: _matrices(g) for model, g in group.groupby("model", sort=True)}
        for length in BLOCK_LENGTHS:
            origins = arrays["Persistence"][0]
            starts = _block_starts(origins, length)
            n = len(origins)
            coverage = np.zeros(n, dtype=bool)
            for start in starts:
                coverage[start:start + length] = True
            caveats = []
            if n / length < 2:
                caveats.append("fewer than two nominal blocks; interval has weak temporal information")
            if not len(starts):
                caveats.append("CI unavailable: no complete contiguous calendar block")
            elif not coverage.all():
                caveats.append("CI unavailable: some origins cannot belong to a full contiguous calendar block")
            usable = bool(len(starts) and coverage.all())
            if usable:
                chosen = rng.choice(starts, size=(repetitions, math.ceil(n / length)), replace=True)
                sampled = (chosen[:, :, None] + np.arange(length)).reshape(repetitions, -1)[:, :n]
            for hybrid, strongest in components.items():
                if hybrid not in arrays:
                    continue
                _, truth, predictions = arrays[hybrid]
                for comparator in ["Persistence", strongest]:
                    _, cy, cp = arrays[comparator]
                    if not np.array_equal(cy, truth):
                        raise ValueError("Paired truth mismatch")
                    for scope in SCOPES:
                        y, p = _scope_arrays(truth, predictions, scope)
                        _, c = _scope_arrays(truth, cp, scope)
                        pm, cm = score(y, p), score(y, c)
                        draws_p = _replicate_metrics(y, p, sampled) if usable else None
                        draws_c = _replicate_metrics(y, c, sampled) if usable else None
                        for metric in ("RMSE", "MAE", "R2"):
                            lower, upper, gain_lower, gain_upper = (np.nan,) * 4
                            defined, gain_defined = 0, 0
                            if usable:
                                difference = draws_p[metric] - draws_c[metric]
                                finite = np.isfinite(difference)
                                defined = int(finite.sum())
                                if defined:
                                    lower, upper = np.quantile(difference[finite], [.025, .975])
                                if metric != "R2":
                                    take = draws_c[metric] > 0
                                    gain_defined = int(take.sum())
                                    if take.any():
                                        gain_lower, gain_upper = np.quantile(100 * (1 - draws_p[metric][take] / draws_c[metric][take]), [.025, .975])
                            rows.append(dict(well=well, period=period, model=hybrid, comparator=comparator,
                                             scope=scope, metric=metric, model_value=pm[metric], comparator_value=cm[metric],
                                             difference=pm[metric] - cm[metric], ci95_lower=lower, ci95_upper=upper,
                                             gain_pct=_gain(pm[metric], cm[metric]) if metric != "R2" else np.nan,
                                             gain_ci95_lower=gain_lower, gain_ci95_upper=gain_upper,
                                             block_days=length, primary_block=length == 60, n_origins=n,
                                             nominal_blocks=n / length, candidate_blocks=len(starts),
                                             repetitions=repetitions, defined_replicates=defined, seed=SEED,
                                             gain_defined_replicates=gain_defined,
                                             confidence_level=.95, ci_available=usable and defined > 0,
                                             favorable_difference="positive" if metric == "R2" else "negative",
                                             caveat="; ".join(caveats),
                                             uncertainty_scope="paired temporal sampling; conditional on fitted models; no training uncertainty"))
    return pd.DataFrame(rows)


def make_figures(frame, paired, root, components, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BBBBBB", "axes.labelcolor": "#262B31",
                         "text.color": "#262B31", "xtick.color": "#4C5157", "ytick.color": "#4C5157",
                         "grid.color": "#E1E4E7", "grid.linewidth": .6,
                         "savefig.facecolor": "white", "pdf.fonttype": 42})
    folder = root / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    wells = sorted(frame.well.unique())
    selected_family = selection.get("selected_family", "NHiTS_XGB")
    main_models = [m for m in COLORS if m in set(frame.model)]
    lead_rows, chosen_rows = [], []

    def finish(fig, stem):
        fig.savefig(folder / (stem + ".png"), dpi=220, bbox_inches="tight")
        fig.savefig(folder / (stem + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    for period in [*sorted(frame.period.unique()), "ALL"]:
        data = frame if period == "ALL" else frame.loc[frame.period.eq(period)]
        fig, axes = plt.subplots(1, len(wells), figsize=(14, 4.8), squeeze=False)
        for ax, well in zip(axes[0], wells):
            sub = data.loc[data.well.eq(well)]
            for model in main_models:
                mf = sub.loc[sub.model.eq(model)]
                curve = []
                for lead, group in mf.groupby("lead", sort=True):
                    result = score(group.observed, group.predicted)
                    curve.append((lead, result["RMSE"]))
                    lead_rows.append(dict(well=well, period=period, model=model, lead=lead, **result,
                                          n_origins=group.origin.nunique()))
                if curve:
                    xx, yy = zip(*curve)
                    ax.plot(xx, yy, color=COLORS[model], linestyle=STYLES[model], linewidth=1.8,
                            label=LABELS.get(model, model))
            ax.set_title(f"{well}  |  {sub.origin.nunique()} origins", loc="left", weight="bold")
            ax.set(xlim=(1, 30), ylim=(0, None), xlabel="Forecast lead (calendar days)")
            ax.set_xticks([1, 7, 15, 21, 30]); ax.grid(axis="y")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[0, 0].set_ylabel("Daily-volume RMSE (Sm³)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93), ncol=4, frameon=False)
        fig.suptitle(f"30-day forecasting error by lead — {period}", x=.055, ha="left", fontsize=15, weight="bold")
        fig.text(.055, .02, "Source: frozen-model forecasts. Each well has its own vertical scale. Overlapping horizons are descriptive pairs, not independent samples.", fontsize=9)
        fig.subplots_adjust(left=.065, right=.985, top=.73, bottom=.16, wspace=.26)
        finish(fig, f"lead_rmse_{period}")

    representative_models = list(dict.fromkeys(["NHiTS_XGB", "Persistence", components["NHiTS_XGB"], "Ridge_XGB", selected_family, "Previous30_retrained"]))
    representative_models = [m for m in representative_models if m in set(frame.model)]
    periods = sorted(frame.period.unique())
    for well in wells:
        data = frame.loc[frame.well.eq(well)]
        fig, axes = plt.subplots(len(periods), 3, figsize=(14, 3.2 * len(periods) + 1.5), squeeze=False, sharey=True)
        for row, period in enumerate(periods):
            sub = data.loc[data.period.eq(period)]
            origins = sorted(sub.origin.unique())
            for col, (position, index) in enumerate(zip(("first", "middle", "last"), (0, len(origins) // 2, len(origins) - 1))):
                origin = origins[index]
                ax = axes[row, col]
                one = sub.loc[sub.origin.eq(origin)]
                actual = one.loc[one.model.eq("Persistence")].sort_values("lead")
                ax.plot(actual.lead, actual.observed, color="#16191C", linewidth=2.1, marker="o", markersize=2.5,
                        markevery=3, label="Observed")
                for model in representative_models:
                    m = one.loc[one.model.eq(model)].sort_values("lead")
                    ax.plot(m.lead, m.predicted, color=COLORS[model], linestyle=STYLES[model], linewidth=1.7,
                            label=LABELS.get(model, model))
                chosen_rows.append(dict(well=well, period=period, position=position, origin=str(pd.Timestamp(origin).date()),
                                        condition=str(actual.condition.iloc[0]), selection_rule="first/middle/last chronological eligible origin"))
                ax.set_title(f"{period} · {position}\nOrigin {pd.Timestamp(origin):%Y-%m-%d}", loc="left", fontsize=10)
                ax.set(xlim=(1, 30), ylim=(0, None), xlabel="Forecast lead (days)")
                ax.set_xticks([1, 7, 15, 21, 30]); ax.grid(axis="y")
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                if col == 0:
                    ax.set_ylabel("Daily oil volume (Sm³)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .925), ncol=3, frameon=False)
        fig.suptitle(f"{well} — predetermined representative 30-day forecasts", x=.065, ha="left", fontsize=15, weight="bold")
        fig.text(.065, .02, "First, middle and last eligible origins in each period; selected by chronology, never by forecast accuracy. Shared vertical scale within each well.", fontsize=9)
        fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.1, hspace=.48, wspace=.18)
        finish(fig, f"representative_forecasts_{well}")

    # Keep the explicit residual-strength comparison visible even if selection
    # ultimately deploys a no-residual model. No confirmation-based ranking.
    stage_names = {
        "NHiTS_primary_base": "Primary neural base",
        "NHiTS_XGB_full": "Full residual correction (λ = 1)",
        "NHiTS_XGB_no_persistence_blend": "Selected residual strength",
        "NHiTS_no_correction_matched_blend": "Same persistence blend; no correction",
        "NHiTS_XGB": "Primary hybrid + selected blend",
        "NHiTS_Persistence": "Separately tuned neural + persistence",
    }
    stages = [m for m in stage_names if m in set(frame.model)]
    if stages:
        fig, axes = plt.subplots(1, len(wells), figsize=(15.5, 5.6), squeeze=False, sharey=True)
        for ax, well in zip(axes[0], wells):
            data = frame.loc[frame.well.eq(well)]
            for i, model in enumerate(stages):
                group = data.loc[data.model.eq(model)]
                rmse = score(group["observed"], group["predicted"])["RMSE"]
                ax.barh(i, rmse, height=.57, color="#1767A6" if model == "NHiTS_XGB" else "#B4C8D8")
                ax.annotate(f"{rmse:,.1f}", (rmse, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
            ax.set_title(well, loc="left", weight="bold")
            ax.set_yticks(range(len(stages)), [stage_names[m] for m in stages])
            ax.set_ylim(len(stages) - .5, -.5); ax.set_xlabel("Daily-volume RMSE (Sm³)")
            ax.set_xlim(0, ax.get_xlim()[1] * 1.23); ax.grid(axis="x"); ax.set_axisbelow(True)
        fig.suptitle("Residual-correction and blending ablations — both confirmation periods", x=.025, ha="left", fontsize=15, weight="bold")
        primary = selection.get("primary", {})
        fig.text(.025, .035, f"Validation-frozen primary residual strength λ = {primary.get('strength', 'see selection')}; persistence weight = {primary.get('persistence_weight', 'see selection')}.\nFixed stage order; all forecast pairs included. Horizontal scales vary by well. This comparison does not alter the selected model.", fontsize=9)
        fig.subplots_adjust(left=.235, right=.98, top=.81, bottom=.22, wspace=.19)
        finish(fig, "ablation_rmse_ALL")

    uncertainty = paired.loc[paired.block_days.eq(60) & paired.scope.eq("full") & paired.metric.eq("RMSE") & paired.comparator.eq("Persistence")]
    groups = sorted(set(zip(uncertainty.well, uncertainty.period)))
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for mi, model in enumerate(["NHiTS_XGB", "Ridge_XGB"]):
        for gi, (well, period) in enumerate(groups):
            sub = uncertainty.loc[uncertainty.model.eq(model) & uncertainty.well.eq(well) & uncertainty.period.eq(period)]
            if sub.empty:
                continue
            record = sub.iloc[0]
            y = gi + (-.12 if mi == 0 else .12)
            ax.scatter([record.gain_pct], [y], color=COLORS[model], s=34, marker="o" if mi == 0 else "s",
                       label=LABELS[model] if gi == 0 else None, zorder=3)
            if record.ci_available and np.isfinite(record.gain_ci95_lower):
                ax.plot([record.gain_ci95_lower, record.gain_ci95_upper], [y, y], color=COLORS[model], linewidth=1.5)
                ax.plot([record.gain_ci95_lower, record.gain_ci95_lower], [y-.045, y+.045], color=COLORS[model])
                ax.plot([record.gain_ci95_upper, record.gain_ci95_upper], [y-.045, y+.045], color=COLORS[model])
    ax.axvline(0, color="#555555", linewidth=1)
    ax.axvline(10, color="#9A9A9A", linestyle="--", linewidth=1, label="10% RMSE acceptance threshold")
    ax.set_yticks(range(len(groups)), [f"{w} · {p}" for w, p in groups]); ax.invert_yaxis()
    ax.set_xlabel("RMSE reduction versus persistence (%) · positive favors the hybrid")
    ax.set_title("Paired 95% intervals for full-horizon RMSE gains", loc="left", fontsize=15, weight="bold", pad=40)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=3, frameon=False, fontsize=9)
    ax.grid(axis="x"); ax.xaxis.set_major_locator(MaxNLocator(8))
    n_replicates = int(paired.repetitions.iloc[0])
    fig.text(.03, .025, f"{n_replicates:,} paired moving-block replicates; 60 calendar-day blocks. Short confirmation periods contain fewer than two nominal blocks;\nintervals are conditional on fitted models and contain weak temporal information. No interval implies no eligible complete blocks.", fontsize=9)
    fig.subplots_adjust(left=.23, right=.97, top=.8, bottom=.19)
    finish(fig, "paired_rmse_gain")
    pd.DataFrame(lead_rows).to_csv(root / "results/lead_metrics.csv", index=False)
    pd.DataFrame(chosen_rows).to_csv(root / "results/representative_origins.csv", index=False)


def summarize(root, repetitions=2000, figures=True):
    root = Path(root).resolve()
    forecast_path = root / "results/forecasts.csv.gz"
    frozen_path = root / "config/frozen_selection.json"
    frame = read_forecasts(forecast_path)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    selection = frozen.get("selection", frozen)
    if "selection" in frozen and "sha256" in frozen:
        computed = hashlib.sha256(json.dumps(selection, sort_keys=True, default=str).encode()).hexdigest()
        if computed != frozen["sha256"]:
            raise ValueError("Frozen selection content hash does not match recorded hash")
    components, alternative_validation = component_selection(root, selection)
    metrics, macro, conditions = metric_tables(frame)
    acceptance = acceptance_table(metrics, macro, components)
    paired = paired_uncertainty(frame, components, repetitions)
    for name, data in [("metrics", metrics), ("macro_metrics", macro), ("condition_metrics", conditions),
                       ("acceptance", acceptance), ("paired_uncertainty", paired)]:
        data.to_csv(root / f"results/{name}.csv", index=False, float_format="%.12g")
    if figures:
        make_figures(frame, paired, root, components, selection)
    strict = {}
    for model in components:
        cells = acceptance.loc[acceptance.model.eq(model) & ~acceptance.well.eq("MACRO") & ~acceptance.period.eq("ALL")]
        strict[model] = bool(len(cells) and cells.allpass.all())
    manifest = {
        "forecasts_sha256": hashlib.sha256(forecast_path.read_bytes()).hexdigest(),
        "frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "scopes": list(SCOPES), "strongest_components_from_validation": components,
        "alternative_component_validation_objectives": alternative_validation,
        "bootstrap_seed": SEED, "bootstrap_repetitions": repetitions, "block_days_primary_sensitivity": list(BLOCK_LENGTHS),
        "bootstrap": "paired non-circular moving contiguous calendar blocks within each well/period; concatenate blocks and truncate to original n; percentile 95% CIs",
        "bootstrap_caveat": "Short periods and fewer than two nominal blocks provide weak temporal information; no training uncertainty or untouched-test claim. ALL-period bootstrap is intentionally absent.",
        "metrics": "sklearn metrics; full flattens origin-by-lead pairs, selected days use one pair/origin, cumulative30 sums 30 daily volumes separately per origin",
        "r2": "NaN when observed values are constant; macro R2 averages defined wells only and reports their count",
        "macro_weighting": "equal mean of per-well metrics, never pooled-volume weighting",
        "conditions": "truth-based descriptive labels supplied by evaluation; not model inputs; absent condition cells retained with zero counts and undefined metrics",
        "daily_unit": "Sm3 daily oil volume", "cumulative_unit": "Sm3 over 30 days",
        "representative_selection": "first, middle and last chronological eligible origin per well/period",
        "strict_all_well_period_acceptance": strict,
    }
    (root / "results/summary_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be positive")
    result = summarize(args.root, repetitions=args.bootstrap_reps, figures=not args.no_figures)
    print(json.dumps(result, indent=2))
