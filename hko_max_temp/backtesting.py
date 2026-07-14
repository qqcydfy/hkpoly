from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .modeling import (
    ModelKind,
    ModelVariant,
    make_estimator,
    select_feature_columns,
)


@dataclass(slots=True)
class BacktestResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    stratified_metrics: pd.DataFrame
    reliability: pd.DataFrame
    rain_gate: dict
    acceptance: dict


def _point_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "n": int(len(error)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "within_0_3": float(np.mean(np.abs(error) <= 0.3)),
        "within_0_5": float(np.mean(np.abs(error) <= 0.5)),
        "within_1_0": float(np.mean(np.abs(error) <= 1.0)),
    }


def _pinball(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> np.ndarray:
    error = actual - predicted
    return np.maximum(quantile * error, (quantile - 1.0) * error)


def _crps_ensemble(samples: np.ndarray, actual: float) -> float:
    values = np.sort(np.asarray(samples, dtype=float))
    n = len(values)
    if n == 0:
        return np.nan
    first = np.mean(np.abs(values - actual))
    coefficients = 2 * np.arange(1, n + 1) - n - 1
    half_pairwise = float(np.sum(coefficients * values) / (n * n))
    return float(first - half_pairwise)


def _brier_thresholds(samples: np.ndarray, actual: float) -> float:
    thresholds = np.arange(10.0, 38.1, 1.0)
    probabilities = np.array([np.mean(samples <= threshold) for threshold in thresholds])
    outcomes = (actual <= thresholds).astype(float)
    return float(np.mean(np.square(probabilities - outcomes)))


def _initial_calibration_residuals(
    training: pd.DataFrame,
    feature_names: list[str],
    model_kind: ModelKind,
) -> np.ndarray:
    ordered = training.sort_values("date")
    calibration_size = min(120, max(30, len(ordered) // 4))
    base = ordered.iloc[:-calibration_size]
    calibration = ordered.iloc[-calibration_size:]
    if len(base) < 180:
        base = ordered
        calibration = ordered.iloc[-min(90, len(ordered)) :]
    estimator = make_estimator(model_kind)
    estimator.fit(base[feature_names], base["remaining_warming_c"].clip(lower=0))
    remaining = np.clip(estimator.predict(calibration[feature_names]), 0, None)
    predicted = calibration["sofar_max_c_last"].to_numpy(dtype=float) + remaining
    return calibration["actual_max_c"].to_numpy(dtype=float) - predicted


def walk_forward_predictions(
    snapshots: pd.DataFrame,
    *,
    variant: ModelVariant,
    model_kind: ModelKind,
    start_year: int,
    training_start_year: int | None = None,
    require_rain: bool = False,
    variant_label: str | None = None,
) -> pd.DataFrame:
    """Monthly expanding-window predictions with strictly prior training data."""
    results: list[pd.DataFrame] = []
    for cutoff in sorted(snapshots["cutoff"].astype(str).str.zfill(4).unique()):
        subset = snapshots[
            (snapshots["cutoff"].astype(str).str.zfill(4) == cutoff)
            & snapshots["actual_max_c"].notna()
            & snapshots["remaining_warming_c"].notna()
            & snapshots["sofar_max_c_last"].notna()
        ].copy()
        if require_rain:
            subset = subset[~subset["rain_missing"].fillna(True).astype(bool)]
        test_months = sorted(
            {
                (int(date.year), int(date.month))
                for date in subset.loc[subset["date"].dt.year >= start_year, "date"]
            }
        )
        residual_pool: list[float] = []
        initialized = False
        for year, month in test_months:
            month_start = pd.Timestamp(year, month, 1, tz=subset["date"].dt.tz)
            next_month = month_start + pd.offsets.MonthBegin(1)
            training = subset[subset["date"] < month_start].copy()
            if training_start_year is not None:
                training = training[training["date"].dt.year >= training_start_year]
            testing = subset[(subset["date"] >= month_start) & (subset["date"] < next_month)].copy()
            if len(training) < 300 or testing.empty:
                continue
            feature_names = select_feature_columns(training, variant)
            if not initialized:
                residual_pool.extend(
                    _initial_calibration_residuals(training, feature_names, model_kind).tolist()
                )
                initialized = True
            estimator = make_estimator(model_kind)
            estimator.fit(training[feature_names], training["remaining_warming_c"].clip(lower=0))
            remaining = np.clip(estimator.predict(testing[feature_names]), 0, None)
            sofar = testing["sofar_max_c_last"].to_numpy(dtype=float)
            point = sofar + remaining
            calibration = np.asarray(residual_pool, dtype=float)
            calibration = calibration[np.isfinite(calibration)]
            if calibration.size < 20:
                calibration = np.array([-0.8, -0.5, -0.3, -0.1, 0, 0.1, 0.3, 0.5, 0.8])
            q10, q50, q90 = np.quantile(calibration, [0.1, 0.5, 0.9])
            actual = testing["actual_max_c"].to_numpy(dtype=float)
            p10 = np.maximum(sofar, point + q10)
            p50 = np.maximum(sofar, point + q50)
            p90 = np.maximum(sofar, point + q90)
            ordered = np.sort(np.column_stack([p10, p50, p90]), axis=1)

            fold = testing[
                [
                    "date",
                    "cutoff",
                    "actual_max_c",
                    "official_forecast_c",
                    "sofar_max_c_last",
                ]
            ].copy()
            fold["prediction_c"] = point
            fold["p10_c"] = ordered[:, 0]
            fold["p50_c"] = ordered[:, 1]
            fold["p90_c"] = ordered[:, 2]
            fold["model_kind"] = model_kind
            fold["variant"] = variant_label or variant
            fold["train_rows"] = len(training)
            fold["train_end"] = training["date"].max()
            fold["crps"] = [
                _crps_ensemble(np.maximum(s, pred + calibration), truth)
                for s, pred, truth in zip(sofar, point, actual)
            ]
            fold["brier"] = [
                _brier_thresholds(np.maximum(s, pred + calibration), truth)
                for s, pred, truth in zip(sofar, point, actual)
            ]
            fold["pinball"] = (
                _pinball(actual, ordered[:, 0], 0.1)
                + _pinball(actual, ordered[:, 1], 0.5)
                + _pinball(actual, ordered[:, 2], 0.9)
            ) / 3.0
            for nominal in (0.5, 0.6, 0.7, 0.8, 0.9):
                tail = (1.0 - nominal) / 2.0
                lower_q, upper_q = np.quantile(calibration, [tail, 1.0 - tail])
                lower = np.maximum(sofar, point + lower_q)
                upper = np.maximum(sofar, point + upper_q)
                label = int(nominal * 100)
                fold[f"cover_{label}"] = (actual >= lower) & (actual <= upper)
                fold[f"width_{label}"] = upper - lower
            results.append(fold)
            residual_pool.extend((actual - point).tolist())
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def _baseline_rows(primary: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for variant, column, model_kind in (
        ("baseline_official", "official_forecast_c", "official"),
        ("baseline_sofar", "sofar_max_c_last", "sofar"),
    ):
        part = primary[
            [
                "date",
                "cutoff",
                "actual_max_c",
                "official_forecast_c",
                "sofar_max_c_last",
            ]
        ].copy()
        part["prediction_c"] = part[column]
        part["p10_c"] = np.nan
        part["p50_c"] = np.nan
        part["p90_c"] = np.nan
        part["model_kind"] = model_kind
        part["variant"] = variant
        part["train_rows"] = np.nan
        part["train_end"] = pd.NaT
        part["crps"] = np.nan
        part["brier"] = np.nan
        part["pinball"] = np.nan
        for label in (50, 60, 70, 80, 90):
            part[f"cover_{label}"] = np.nan
            part[f"width_{label}"] = np.nan
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def aggregate_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (variant, model_kind, cutoff), group in predictions.groupby(
        ["variant", "model_kind", "cutoff"], dropna=False
    ):
        actual = group["actual_max_c"].to_numpy(dtype=float)
        predicted = group["prediction_c"].to_numpy(dtype=float)
        row = {
            "variant": variant,
            "model_kind": model_kind,
            "cutoff": str(cutoff).zfill(4),
            **_point_metrics(actual, predicted),
        }
        probabilistic = group["p10_c"].notna()
        if probabilistic.any():
            pg = group[probabilistic]
            row.update(
                interval_80_coverage=float(
                    np.mean(
                        (pg["actual_max_c"] >= pg["p10_c"])
                        & (pg["actual_max_c"] <= pg["p90_c"])
                    )
                ),
                interval_80_width=float(np.mean(pg["p90_c"] - pg["p10_c"])),
                mean_pinball=float(pg["pinball"].mean()),
                crps=float(pg["crps"].mean()),
                brier=float(pg["brier"].mean()),
            )
        else:
            row.update(
                interval_80_coverage=np.nan,
                interval_80_width=np.nan,
                mean_pinball=np.nan,
                crps=np.nan,
                brier=np.nan,
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cutoff", "variant", "model_kind"]).reset_index(drop=True)


def build_stratified_metrics(
    predictions: pd.DataFrame, snapshots: pd.DataFrame
) -> pd.DataFrame:
    primary = predictions[
        (predictions["variant"] == "core") & (predictions["model_kind"] == "hgb")
    ].copy()
    context = snapshots[
        [
            "date",
            "cutoff",
            "rain_any_0_1mm",
            "solar_total_drop_from_30m_max_wm2",
            "remaining_warming_c",
            "official_forecast_c",
            "actual_max_c",
        ]
    ].copy()
    merged = primary.merge(
        context,
        on=["date", "cutoff"],
        how="left",
        suffixes=("", "_context"),
    )
    merged["month_segment"] = merged["date"].dt.month.astype(str).str.zfill(2)
    rain_missing = merged["rain_any_0_1mm"].isna().to_numpy()
    rain_present = (
        merged["rain_any_0_1mm"].fillna(False).astype(bool).to_numpy()
    )
    merged["rain_segment"] = np.select(
        [rain_missing, rain_present], ["missing", "rain"], default="no_rain"
    )
    merged["radiation_segment"] = np.where(
        merged["solar_total_drop_from_30m_max_wm2"] <= -100,
        "sharp_drop",
        "stable",
    )
    official_error = merged["actual_max_c"] - merged["official_forecast_c"]
    merged["official_segment"] = np.select(
        [official_error > 0.5, official_error < -0.5],
        ["official_too_low", "official_too_high"],
        default="within_0_5",
    )
    merged["warming_segment"] = pd.cut(
        merged["remaining_warming_c"],
        bins=[-np.inf, 0.1, 0.5, 1.0, np.inf],
        labels=["le_0_1", "0_1_to_0_5", "0_5_to_1_0", "gt_1_0"],
    ).astype(str)

    rows: list[dict] = []
    for segment_type in (
        "month_segment",
        "rain_segment",
        "radiation_segment",
        "official_segment",
        "warming_segment",
    ):
        for (cutoff, value), group in merged.groupby(["cutoff", segment_type], dropna=False):
            if len(group) < 20:
                continue
            rows.append(
                {
                    "cutoff": str(cutoff).zfill(4),
                    "segment_type": segment_type.replace("_segment", ""),
                    "segment": str(value),
                    **_point_metrics(
                        group["actual_max_c"].to_numpy(dtype=float),
                        group["prediction_c"].to_numpy(dtype=float),
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_reliability(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    probabilistic = predictions[predictions["p10_c"].notna()]
    for (variant, model_kind, cutoff), group in probabilistic.groupby(
        ["variant", "model_kind", "cutoff"]
    ):
        for label in (50, 60, 70, 80, 90):
            coverage = pd.to_numeric(group[f"cover_{label}"], errors="coerce")
            width = pd.to_numeric(group[f"width_{label}"], errors="coerce")
            rows.append(
                {
                    "variant": variant,
                    "model_kind": model_kind,
                    "cutoff": str(cutoff).zfill(4),
                    "nominal_coverage": label / 100.0,
                    "observed_coverage": float(coverage.mean()),
                    "mean_width_c": float(width.mean()),
                    "n": int(coverage.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_rain_gate(predictions: pd.DataFrame) -> dict:
    rain = predictions[
        (predictions["variant"] == "rain_augmented")
        & (predictions["model_kind"] == "hgb")
    ]
    core = predictions[
        (predictions["variant"] == "core_paired_rain_period")
        & (predictions["model_kind"] == "hgb")
    ]
    merged = rain.merge(
        core,
        on=["date", "cutoff", "actual_max_c"],
        suffixes=("_rain", "_core"),
    )
    if merged.empty:
        return {"promoted": False, "reason": "No paired rain-period predictions"}
    aggregate_rain_mae = float(
        np.mean(np.abs(merged["prediction_c_rain"] - merged["actual_max_c"]))
    )
    aggregate_core_mae = float(
        np.mean(np.abs(merged["prediction_c_core"] - merged["actual_max_c"]))
    )
    yearly: dict[str, dict[str, float]] = {}
    no_year_regression = True
    for year, group in merged.groupby(merged["date"].dt.year):
        rain_mae = float(np.mean(np.abs(group["prediction_c_rain"] - group["actual_max_c"])))
        core_mae = float(np.mean(np.abs(group["prediction_c_core"] - group["actual_max_c"])))
        yearly[str(year)] = {"rain_mae": rain_mae, "paired_core_mae": core_mae}
        no_year_regression = no_year_regression and rain_mae <= core_mae + 0.02
    rain_crps = float(merged["crps_rain"].mean())
    core_crps = float(merged["crps_core"].mean())
    promoted = (
        aggregate_rain_mae < aggregate_core_mae
        and rain_crps <= core_crps
        and no_year_regression
    )
    return {
        "promoted": bool(promoted),
        "paired_rows": int(len(merged)),
        "rain_mae": aggregate_rain_mae,
        "paired_core_mae": aggregate_core_mae,
        "rain_crps": rain_crps,
        "paired_core_crps": core_crps,
        "yearly": yearly,
        "rule": "lower aggregate MAE and CRPS, with <=0.02C MAE regression in every year",
    }


def evaluate_acceptance(metrics: pd.DataFrame) -> dict:
    checks: dict[str, dict] = {}
    for cutoff in sorted(metrics["cutoff"].unique()):
        hgb = metrics[
            (metrics["cutoff"] == cutoff)
            & (metrics["variant"] == "core")
            & (metrics["model_kind"] == "hgb")
        ]
        official = metrics[
            (metrics["cutoff"] == cutoff) & (metrics["variant"] == "baseline_official")
        ]
        sofar = metrics[
            (metrics["cutoff"] == cutoff) & (metrics["variant"] == "baseline_sofar")
        ]
        if hgb.empty or official.empty or sofar.empty:
            continue
        model_mae = float(hgb.iloc[0]["mae"])
        baseline_best = min(float(official.iloc[0]["mae"]), float(sofar.iloc[0]["mae"]))
        checks[cutoff] = {
            "model_mae": model_mae,
            "best_baseline_mae": baseline_best,
            "improvement_fraction": 1.0 - model_mae / baseline_best,
            "beats_best_baseline_by_5pct": model_mae <= baseline_best * 0.95,
        }
    final = checks.get("1330", {})
    final_row = metrics[
        (metrics["cutoff"] == "1330")
        & (metrics["variant"] == "core")
        & (metrics["model_kind"] == "hgb")
    ]
    if not final_row.empty:
        row = final_row.iloc[0]
        final.update(
            mae_le_0_40=bool(row["mae"] <= 0.40),
            within_0_5_ge_0_75=bool(row["within_0_5"] >= 0.75),
            interval_coverage_in_range=bool(0.75 <= row["interval_80_coverage"] <= 0.85),
        )
    return {
        "by_cutoff": checks,
        "all_cutoffs_beat_best_baseline_by_5pct": bool(
            checks and all(item["beats_best_baseline_by_5pct"] for item in checks.values())
        ),
        "cutoff_1330": final,
    }


def backtest_snapshot_table(snapshots: pd.DataFrame) -> BacktestResult:
    core_hgb = walk_forward_predictions(
        snapshots, variant="core", model_kind="hgb", start_year=2023
    )
    core_ridge = walk_forward_predictions(
        snapshots, variant="core", model_kind="ridge", start_year=2023
    )
    rain_hgb = walk_forward_predictions(
        snapshots,
        variant="rain_augmented",
        model_kind="hgb",
        start_year=2024,
        training_start_year=2023,
        require_rain=True,
    )
    paired_core = walk_forward_predictions(
        snapshots,
        variant="core",
        model_kind="hgb",
        start_year=2024,
        training_start_year=2023,
        require_rain=True,
        variant_label="core_paired_rain_period",
    )
    baselines = _baseline_rows(core_hgb)
    predictions = pd.concat(
        [core_hgb, core_ridge, rain_hgb, paired_core, baselines],
        ignore_index=True,
        sort=False,
    )
    metrics = aggregate_metrics(predictions)
    rain_gate = evaluate_rain_gate(predictions)
    acceptance = evaluate_acceptance(metrics)
    stratified = build_stratified_metrics(predictions, snapshots)
    reliability = build_reliability(predictions)
    return BacktestResult(
        predictions=predictions,
        metrics=metrics,
        stratified_metrics=stratified,
        reliability=reliability,
        rain_gate=rain_gate,
        acceptance=acceptance,
    )
