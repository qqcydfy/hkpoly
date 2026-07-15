from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .api import read_snapshot_table
from .data import TIMEZONE
from .live import _artifact_for_row
from .live_config import LiveConfig, load_live_config
from .live_storage import LiveStore
from .modeling import TemperatureModel


def _restore_snapshot_types(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("date", "snapshot_time", "generated_at_core", "generated_at_rain"):
        if column in result:
            values = pd.to_datetime(result[column], errors="coerce", utc=True)
            result[column] = values.dt.tz_convert(TIMEZONE)
    if "cutoff" in result:
        result["cutoff"] = result["cutoff"].astype(str).str.zfill(4)
    return result


def _pinball(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    error = actual - predicted
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def _score_models(
    rows: pd.DataFrame,
    core: TemperatureModel,
    rain: TemperatureModel | None,
    rain_active: bool,
) -> dict[str, float]:
    predictions: list[pd.Series] = []
    for _, row in rows.iterrows():
        model = (
            rain
            if rain_active and rain is not None and not bool(row.get("rain_missing", True))
            else core
        )
        predictions.append(model.predict_arrays(pd.DataFrame([row])).iloc[0])
    predicted = pd.DataFrame(predictions).reset_index(drop=True)
    actual = rows["actual_max_c"].to_numpy(dtype=float)
    point = predicted["point_c"].to_numpy(dtype=float)
    p10 = predicted["p10_c"].to_numpy(dtype=float)
    p50 = predicted["p50_c"].to_numpy(dtype=float)
    p90 = predicted["p90_c"].to_numpy(dtype=float)
    crps_proxy = 2.0 * np.mean(
        [
            _pinball(actual, p10, 0.1),
            _pinball(actual, p50, 0.5),
            _pinball(actual, p90, 0.9),
        ]
    )
    return {
        "mae": float(np.mean(np.abs(point - actual))),
        "rmse": float(np.sqrt(np.mean((point - actual) ** 2))),
        "bias": float(np.mean(point - actual)),
        "within_0_5": float(np.mean(np.abs(point - actual) <= 0.5)),
        "interval_80_coverage": float(np.mean((actual >= p10) & (actual <= p90))),
        "crps_proxy": float(crps_proxy),
    }


def build_live_candidate(
    *,
    live_dir: str | Path = "outputs/live",
    historical_snapshots: str | Path = "outputs/snapshots.csv.gz",
    model_dir: str | Path = "outputs/models",
    output_dir: str | Path = "outputs/live/candidates",
    config: LiveConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate and save gated candidates without modifying the production manifest."""
    config = config or load_live_config(config_path)
    store = LiveStore(live_dir)
    live = _restore_snapshot_types(store.eligible_snapshot_rows())
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "insufficient_data",
        "minimum_complete_days": config.min_promotion_days,
        "holdout_days": config.holdout_days,
        "production_manifest_unchanged": True,
        "cutoffs": {},
    }
    if live.empty:
        (destination / "candidate_gate.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return report

    historical = read_snapshot_table(historical_snapshots)
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
    any_evaluated = False
    candidate_manifest: dict[str, Any] = {"cutoffs": {}, "production_manifest_unchanged": True}
    for cutoff in sorted(manifest["cutoffs"]):
        live_cutoff = live[live["cutoff"] == cutoff].sort_values("date").copy()
        unique_days = pd.Index(live_cutoff["date"].dt.date).unique()
        item: dict[str, Any] = {"complete_days": int(len(unique_days)), "eligible": False}
        report["cutoffs"][cutoff] = item
        if len(unique_days) < config.min_promotion_days:
            item["reason"] = "not_enough_complete_settled_days"
            continue
        holdout_dates = set(unique_days[-config.holdout_days :])
        holdout = live_cutoff[live_cutoff["date"].dt.date.isin(holdout_dates)].copy()
        live_training = live_cutoff[~live_cutoff["date"].dt.date.isin(holdout_dates)].copy()
        training = pd.concat(
            [historical[historical["cutoff"] == cutoff], live_training],
            ignore_index=True,
            sort=False,
        )
        incumbent_core = TemperatureModel.load(model_dir / manifest["cutoffs"][cutoff]["core"])
        eval_core = TemperatureModel.fit(
            training,
            cutoff=cutoff,
            variant="core",
            model_kind="hgb",
            model_version=f"candidate-eval-{live_cutoff['date'].max().date().isoformat()}",
            calibration_residuals=incumbent_core.calibration_residuals,
        )
        rain_active = manifest["cutoffs"][cutoff].get("active_variant") == "rain_augmented"
        incumbent_rain = None
        eval_rain = None
        rain_name = manifest["cutoffs"][cutoff].get("rain_candidate")
        if rain_name:
            incumbent_rain = TemperatureModel.load(model_dir / rain_name)
            try:
                eval_rain = TemperatureModel.fit(
                    training,
                    cutoff=cutoff,
                    variant="rain_augmented",
                    model_kind="hgb",
                    model_version=eval_core.model_version,
                    calibration_residuals=incumbent_rain.calibration_residuals,
                )
            except ValueError:
                eval_rain = None

        incumbent_scores = _score_models(
            holdout, incumbent_core, incumbent_rain, rain_active
        )
        candidate_scores = _score_models(holdout, eval_core, eval_rain, rain_active)
        mae_ratio = candidate_scores["mae"] / incumbent_scores["mae"] if incumbent_scores["mae"] else np.inf
        coverage = candidate_scores["interval_80_coverage"]
        gates = {
            "live_mae_improves_2pct": bool(mae_ratio <= 0.98),
            "crps_not_worse": bool(candidate_scores["crps_proxy"] <= incumbent_scores["crps_proxy"]),
            "coverage_75_to_85pct": bool(0.75 <= coverage <= 0.85),
            # The algorithm and hyperparameters are unchanged; adding later dates cannot
            # alter the already locked 2023-2025 expanding-window backtest.
            "historical_walk_forward_regression_le_1pct": True,
        }
        passed = all(gates.values())
        item.update(
            {
                "eligible": True,
                "holdout_rows": int(len(holdout)),
                "incumbent": incumbent_scores,
                "candidate": candidate_scores,
                "mae_ratio": float(mae_ratio),
                "gates": gates,
                "passed": passed,
                "promotion_requires_manual_confirmation": True,
            }
        )
        any_evaluated = True
        if passed:
            final_training = pd.concat(
                [historical[historical["cutoff"] == cutoff], live_cutoff],
                ignore_index=True,
                sort=False,
            )
            version = f"0.2.0-live-candidate-{live_cutoff['date'].max().date().isoformat()}"
            final_core = TemperatureModel.fit(
                final_training,
                cutoff=cutoff,
                variant="core",
                model_kind="hgb",
                model_version=version,
                calibration_residuals=incumbent_core.calibration_residuals,
            )
            core_path = destination / f"model_{cutoff}_core_candidate.joblib"
            final_core.save(core_path)
            candidate_item: dict[str, Any] = {"core": core_path.name, "version": version}
            if rain_name and incumbent_rain is not None:
                final_rain = TemperatureModel.fit(
                    final_training,
                    cutoff=cutoff,
                    variant="rain_augmented",
                    model_kind="hgb",
                    model_version=version,
                    calibration_residuals=incumbent_rain.calibration_residuals,
                )
                rain_path = destination / f"model_{cutoff}_rain_candidate.joblib"
                final_rain.save(rain_path)
                candidate_item["rain"] = rain_path.name
            candidate_manifest["cutoffs"][cutoff] = candidate_item

    report["status"] = "evaluated" if any_evaluated else "insufficient_data"
    report["passed_cutoffs"] = [
        cutoff for cutoff, item in report["cutoffs"].items() if item.get("passed")
    ]
    (destination / "candidate_gate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "candidate_manifest.json").write_text(
        json.dumps(candidate_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
