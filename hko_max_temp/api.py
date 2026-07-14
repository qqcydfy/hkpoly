from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .backtesting import BacktestResult, backtest_snapshot_table
from .data import TIMEZONE, load_data, normalized_observations
from .features import DEFAULT_CUTOFFS, build_snapshot_table
from .modeling import PredictionRecord, TemperatureModel
from .reporting import (
    write_backtest_report,
    write_quality_report,
    write_reliability_svg,
)


def _write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_snapshot_table(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"cutoff": str}, low_memory=False)
    frame["cutoff"] = frame["cutoff"].astype(str).str.zfill(4)
    for column in ("date", "snapshot_time", "generated_at_core", "generated_at_rain"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.tz_convert(
                TIMEZONE
            )
    for column in frame.columns:
        if column.endswith(("_missing", "_fallback", "_conflict")) or column.startswith(
            "rain_any_"
        ):
            if frame[column].dtype == object:
                frame[column] = frame[column].map(_coerce_optional_bool).astype("boolean")
    return frame


def _coerce_optional_bool(value):
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return pd.NA


def build_snapshots(
    data_root: str | Path,
    cutoffs: Iterable[str] = DEFAULT_CUTOFFS,
    *,
    output_dir: str | Path | None = None,
    write_normalized: bool = True,
) -> pd.DataFrame:
    """Load raw files and build the four leakage-safe daily snapshot tables."""
    loaded = load_data(data_root)
    snapshots = build_snapshot_table(loaded, cutoffs)
    snapshots.attrs["quality"] = loaded.quality
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        snapshots.to_csv(destination / "snapshots.csv.gz", index=False, compression="gzip")
        _write_json(loaded.quality, destination / "data_quality.json")
        write_quality_report(loaded.quality, destination / "data_quality_report.md")
        if write_normalized:
            normalized_observations(loaded).to_csv(
                destination / "normalized_observations.csv.gz",
                index=False,
                compression="gzip",
            )
    return snapshots


def backtest(
    snapshot_table: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path | None = None,
) -> BacktestResult:
    """Run monthly expanding-window core, ridge, and rain-candidate backtests."""
    snapshots = (
        read_snapshot_table(snapshot_table)
        if isinstance(snapshot_table, (str, Path))
        else snapshot_table.copy()
    )
    result = backtest_snapshot_table(snapshots)
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        result.predictions.to_csv(
            destination / "backtest_predictions.csv.gz", index=False, compression="gzip"
        )
        result.metrics.to_csv(destination / "backtest_metrics.csv", index=False)
        result.stratified_metrics.to_csv(
            destination / "stratified_metrics.csv", index=False
        )
        result.reliability.to_csv(destination / "reliability.csv", index=False)
        _write_json(result.rain_gate, destination / "rain_gate.json")
        _write_json(result.acceptance, destination / "acceptance.json")
        write_reliability_svg(result.reliability, destination / "reliability_curve.svg")
        write_backtest_report(result, destination / "backtest_report.md")
    return result


def train_models(
    snapshot_table: pd.DataFrame | str | Path,
    *,
    output_dir: str | Path,
    backtest_predictions: pd.DataFrame | str | Path | None = None,
    rain_gate: dict | str | Path | None = None,
) -> dict:
    snapshots = (
        read_snapshot_table(snapshot_table)
        if isinstance(snapshot_table, (str, Path))
        else snapshot_table.copy()
    )
    if isinstance(backtest_predictions, (str, Path)):
        predictions = pd.read_csv(backtest_predictions, dtype={"cutoff": str})
    elif isinstance(backtest_predictions, pd.DataFrame):
        predictions = backtest_predictions.copy()
    else:
        predictions = pd.DataFrame()
    if isinstance(rain_gate, (str, Path)):
        rain_gate_data = json.loads(Path(rain_gate).read_text(encoding="utf-8"))
    else:
        rain_gate_data = rain_gate or {"promoted": False, "reason": "No rain gate supplied"}

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    max_date = snapshots.loc[snapshots["actual_max_c"].notna(), "date"].max()
    version = f"0.1.0-{max_date.date().isoformat()}"
    manifest: dict[str, Any] = {
        "model_version": version,
        "trained_until": max_date.isoformat(),
        "rain_promoted": bool(rain_gate_data.get("promoted", False)),
        "cutoffs": {},
    }
    for cutoff in sorted(snapshots["cutoff"].astype(str).str.zfill(4).unique()):
        core_residuals = None
        if not predictions.empty:
            selected = predictions[
                (predictions["cutoff"].astype(str).str.zfill(4) == cutoff)
                & (predictions["variant"] == "core")
                & (predictions["model_kind"] == "hgb")
            ]
            if not selected.empty:
                core_residuals = selected["actual_max_c"] - selected["prediction_c"]
        core = TemperatureModel.fit(
            snapshots,
            cutoff=cutoff,
            variant="core",
            model_kind="hgb",
            model_version=version,
            calibration_residuals=core_residuals,
        )
        core_name = f"model_{cutoff}_core.joblib"
        core.save(destination / core_name)
        item: dict[str, Any] = {"core": core_name, "active_variant": "core"}

        rain_rows = snapshots[
            (snapshots["cutoff"].astype(str).str.zfill(4) == cutoff)
            & (snapshots["date"].dt.year >= 2023)
            & ~snapshots["rain_missing"].fillna(True).astype(bool)
        ]
        if len(rain_rows) >= 300:
            rain_residuals = None
            if not predictions.empty:
                selected = predictions[
                    (predictions["cutoff"].astype(str).str.zfill(4) == cutoff)
                    & (predictions["variant"] == "rain_augmented")
                    & (predictions["model_kind"] == "hgb")
                ]
                if not selected.empty:
                    rain_residuals = selected["actual_max_c"] - selected["prediction_c"]
            rain_model = TemperatureModel.fit(
                snapshots,
                cutoff=cutoff,
                variant="rain_augmented",
                model_kind="hgb",
                model_version=version,
                calibration_residuals=rain_residuals,
            )
            rain_name = f"model_{cutoff}_rain_candidate.joblib"
            rain_model.save(destination / rain_name)
            item["rain_candidate"] = rain_name
            if manifest["rain_promoted"]:
                item["active_variant"] = "rain_augmented"
        manifest["cutoffs"][cutoff] = item
    _write_json(manifest, destination / "model_manifest.json")
    return manifest


def predict(
    snapshot: pd.Series | dict[str, Any],
    *,
    model: TemperatureModel | None = None,
    model_dir: str | Path | None = None,
    bin_edges: Iterable[float] | None = None,
) -> PredictionRecord:
    """Predict one snapshot, automatically applying the rain/core deployment gate."""
    row = snapshot if isinstance(snapshot, pd.Series) else pd.Series(snapshot)
    if model is None:
        if model_dir is None:
            raise ValueError("Either model or model_dir must be supplied")
        directory = Path(model_dir)
        manifest = json.loads((directory / "model_manifest.json").read_text(encoding="utf-8"))
        cutoff = str(row["cutoff"]).zfill(4)
        item = manifest["cutoffs"][cutoff]
        use_rain = (
            item.get("active_variant") == "rain_augmented"
            and not bool(row.get("rain_missing", True))
            and "rain_candidate" in item
        )
        artifact = item["rain_candidate"] if use_rain else item["core"]
        model = TemperatureModel.load(directory / artifact)
    return model.predict(row, bin_edges=bin_edges)


VERIFICATION_FIELD_NOTES = {
    "forecast_date": "预测对应的香港本地日期。",
    "snapshot_observation_time": "本次预测所使用的观测快照时刻；不会使用此时刻之后的气象观测。",
    "generated_at": "该快照所需数据实际到齐后可以生成预测的时间。",
    "current_max_c": "截至快照时刻，香港天文台午夜至现时已经录得的最高温；最终预测不会低于此值。",
    "official_forecast_c": "当天中午前可获得的香港天文台官方最高温预报，也是模型基线之一。",
    "point_c": "模型给出的单一最高温预测，四舍五入到0.1°C。",
    "p10_c": "预测分布第10百分位；模型认为最终最高温低于该值的概率约为10%。",
    "p50_c": "预测分布中位数；最终最高温高于或低于该值的概率各约为50%。",
    "p90_c": "预测分布第90百分位；模型认为最终最高温不高于该值的概率约为90%。",
    "interval_80_c": "由P10和P90组成的中央80%预测区间。",
    "temperature_bin_probabilities": "最终最高温落入各区间的模型概率；例如20.0-21.0表示[20.0, 21.0)，各项概率之和约为1。",
    "actual_max_c": "香港天文台最终公布的当日实际最高温；实时预测当天尚未公布时为null。",
    "verification.status": "verified表示已有实际最高温可验证；pending_actual表示真值尚未公布。",
    "verification.evaluation_scope": "out_of_sample表示预测日期晚于模型训练截止日；historical_replay表示最终模型训练期包含该历史日期，不能当作严格样本外成绩。",
    "verification.model_training_end_date": "从模型版本读取的训练数据截止日期。",
    "verification.is_out_of_sample": "是否为训练截止日之后的真正样本外预测。",
    "verification.model_signed_error_c": "模型点预测减实际最高温；正值表示预测偏高，负值表示预测偏低。",
    "verification.model_absolute_error_c": "模型点预测与实际最高温之间的绝对误差。",
    "verification.official_signed_error_c": "官方预报减实际最高温；正值表示官方预报偏高。",
    "verification.official_absolute_error_c": "官方预报与实际最高温之间的绝对误差。",
    "verification.model_improvement_vs_official_abs_error_c": "官方绝对误差减模型绝对误差；正值表示模型优于官方预报。",
    "verification.model_vs_official": "按绝对误差比较模型与官方预报，取better、tie或worse。",
    "verification.within_0_3_c": "模型点预测误差是否不超过0.3°C。",
    "verification.within_0_5_c": "模型点预测误差是否不超过0.5°C。",
    "verification.actual_additional_warming_after_snapshot_c": "实际最终最高温减快照时已录得最高温，用于判断快照后还升温多少。",
    "model_variant": "实际使用的模型版本：core为核心模型，rain_augmented为加入降雨预报的模型。",
    "model_version": "模型版本及训练数据截止日期。",
    "quality_flags": "数据缺失、冲突或可获得时间回退等质量提示；空数组表示没有提示。",
}


def predict_with_verification(
    snapshot: pd.Series | dict[str, Any],
    *,
    model: TemperatureModel | None = None,
    model_dir: str | Path | None = None,
    bin_edges: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Return the normal prediction plus official/actual comparison and notes."""
    row = snapshot if isinstance(snapshot, pd.Series) else pd.Series(snapshot)
    prediction = predict(
        row, model=model, model_dir=model_dir, bin_edges=bin_edges
    ).to_dict()
    official = _optional_float(row.get("official_forecast_c"))
    actual = _optional_float(row.get("actual_max_c"))
    current_max = float(prediction["current_max_c"])
    point = float(prediction["point_c"])
    training_match = re.search(r"(\d{4}-\d{2}-\d{2})$", prediction["model_version"])
    training_end = training_match.group(1) if training_match else None
    forecast_date = prediction["forecast_date"]
    is_out_of_sample = training_end is not None and forecast_date > training_end
    evaluation_scope = (
        "out_of_sample"
        if is_out_of_sample
        else "historical_replay" if training_end is not None else "unknown"
    )

    if actual is None:
        verification = {
            "status": "pending_actual",
            "evaluation_scope": evaluation_scope,
            "model_training_end_date": training_end,
            "is_out_of_sample": bool(is_out_of_sample),
            "model_signed_error_c": None,
            "model_absolute_error_c": None,
            "official_signed_error_c": None,
            "official_absolute_error_c": None,
            "model_improvement_vs_official_abs_error_c": None,
            "model_vs_official": None,
            "within_0_3_c": None,
            "within_0_5_c": None,
            "actual_additional_warming_after_snapshot_c": None,
            "final_max_already_reached_at_snapshot": None,
        }
    else:
        model_signed = round(point - actual, 3)
        model_absolute = round(abs(model_signed), 3)
        official_signed = None if official is None else round(official - actual, 3)
        official_absolute = None if official_signed is None else round(abs(official_signed), 3)
        improvement = (
            None
            if official_absolute is None
            else round(official_absolute - model_absolute, 3)
        )
        if improvement is None:
            comparison = None
        elif improvement > 1e-9:
            comparison = "better"
        elif improvement < -1e-9:
            comparison = "worse"
        else:
            comparison = "tie"
        additional_warming = round(actual - current_max, 3)
        verification = {
            "status": "verified",
            "evaluation_scope": evaluation_scope,
            "model_training_end_date": training_end,
            "is_out_of_sample": bool(is_out_of_sample),
            "model_signed_error_c": model_signed,
            "model_absolute_error_c": model_absolute,
            "official_signed_error_c": official_signed,
            "official_absolute_error_c": official_absolute,
            "model_improvement_vs_official_abs_error_c": improvement,
            "model_vs_official": comparison,
            "within_0_3_c": bool(model_absolute <= 0.3 + 1e-9),
            "within_0_5_c": bool(model_absolute <= 0.5 + 1e-9),
            "actual_additional_warming_after_snapshot_c": additional_warming,
            "final_max_already_reached_at_snapshot": bool(additional_warming <= 0.05),
        }

    prediction["official_forecast_c"] = official
    prediction["actual_max_c"] = actual
    prediction["verification"] = verification
    prediction["field_notes"] = VERIFICATION_FIELD_NOTES
    return prediction


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
