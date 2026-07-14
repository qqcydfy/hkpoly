from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ModelKind = Literal["hgb", "ridge"]
ModelVariant = Literal["core", "rain_augmented"]

warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used.*",
    category=UserWarning,
)

NON_FEATURE_COLUMNS = {
    "date",
    "cutoff",
    "snapshot_time",
    "generated_at_core",
    "generated_at_rain",
    "actual_max_c",
    "remaining_warming_c",
    "quality_flags",
}


@dataclass(slots=True)
class PredictionRecord:
    forecast_date: str
    snapshot_observation_time: str
    generated_at: str | None
    current_max_c: float
    point_c: float
    p10_c: float
    p50_c: float
    p90_c: float
    interval_80_c: tuple[float, float]
    temperature_bin_probabilities: dict[str, float]
    model_variant: str
    model_version: str
    quality_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def select_feature_columns(frame: pd.DataFrame, variant: ModelVariant) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        if column in NON_FEATURE_COLUMNS:
            continue
        if variant == "core" and column.startswith("rain_"):
            continue
        if not frame[column].notna().any():
            continue
        boolean_named = column.endswith(("_missing", "_fallback", "_conflict")) or column.startswith(
            "rain_any_"
        )
        if (
            pd.api.types.is_numeric_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
            or boolean_named
        ):
            columns.append(column)
    return columns


def make_estimator(
    kind: ModelKind = "hgb",
    *,
    loss: str = "squared_error",
    quantile: float | None = None,
    random_state: int = 42,
) -> Pipeline:
    if kind == "ridge":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            Ridge(alpha=20.0),
        )
    kwargs: dict[str, Any] = {
        "loss": loss,
        "max_iter": 160,
        "learning_rate": 0.04,
        "max_leaf_nodes": 12,
        "min_samples_leaf": 25,
        "l2_regularization": 2.0,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 12,
        "random_state": random_state,
    }
    if quantile is not None:
        kwargs["quantile"] = quantile
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingRegressor(**kwargs),
    )


def _numeric_matrix(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    matrix = frame.reindex(columns=feature_names).copy()
    for column in matrix.columns:
        values = pd.to_numeric(matrix[column], errors="coerce")
        if pd.api.types.is_extension_array_dtype(values.dtype):
            matrix[column] = values.to_numpy(dtype=float, na_value=np.nan)
        else:
            matrix[column] = values
    return matrix


@dataclass
class TemperatureModel:
    cutoff: str
    variant: ModelVariant
    model_kind: ModelKind
    model_version: str
    feature_names: list[str]
    estimator: Pipeline
    quantile_estimators: dict[float, Pipeline]
    calibration_residuals: np.ndarray
    trained_until: str
    training_rows: int

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        cutoff: str,
        variant: ModelVariant = "core",
        model_kind: ModelKind = "hgb",
        model_version: str = "0.1.0",
        calibration_residuals: Iterable[float] | None = None,
    ) -> "TemperatureModel":
        training = frame[
            (frame["cutoff"].astype(str).str.zfill(4) == cutoff)
            & frame["remaining_warming_c"].notna()
            & frame["sofar_max_c_last"].notna()
        ].copy()
        if variant == "rain_augmented":
            training = training[
                (training["date"].dt.year >= 2023)
                & ~training["rain_missing"].fillna(True).astype(bool)
            ]
        if len(training) < 120:
            raise ValueError(f"Not enough training rows for {cutoff}/{variant}: {len(training)}")

        feature_names = select_feature_columns(training, variant)
        matrix = _numeric_matrix(training, feature_names)
        target = training["remaining_warming_c"].clip(lower=0).to_numpy(dtype=float)
        estimator = make_estimator(model_kind)
        estimator.fit(matrix, target)

        quantile_estimators: dict[float, Pipeline] = {}
        if model_kind == "hgb":
            for quantile in (0.1, 0.5, 0.9):
                quantile_model = make_estimator(
                    "hgb", loss="quantile", quantile=quantile, random_state=42
                )
                quantile_model.fit(matrix, target)
                quantile_estimators[quantile] = quantile_model

        if calibration_residuals is None:
            fitted = np.clip(estimator.predict(matrix), 0, None)
            residuals = target - fitted
        else:
            residuals = np.asarray(list(calibration_residuals), dtype=float)
            residuals = residuals[np.isfinite(residuals)]
        if residuals.size < 30:
            residuals = np.array([-0.8, -0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5, 0.8])

        return cls(
            cutoff=cutoff,
            variant=variant,
            model_kind=model_kind,
            model_version=model_version,
            feature_names=feature_names,
            estimator=estimator,
            quantile_estimators=quantile_estimators,
            calibration_residuals=residuals,
            trained_until=training["date"].max().isoformat(),
            training_rows=int(len(training)),
        )

    def predict_arrays(self, frame: pd.DataFrame) -> pd.DataFrame:
        matrix = _numeric_matrix(frame, self.feature_names)
        sofar = pd.to_numeric(frame["sofar_max_c_last"], errors="coerce").to_numpy(dtype=float)
        remaining = np.clip(self.estimator.predict(matrix), 0, None)
        raw_point = sofar + remaining
        residuals = self.calibration_residuals[np.isfinite(self.calibration_residuals)]
        residual_quantiles = np.quantile(residuals, [0.1, 0.5, 0.9])
        p10 = np.maximum(sofar, raw_point + residual_quantiles[0])
        p50_residual = np.maximum(sofar, raw_point + residual_quantiles[1])
        p90 = np.maximum(sofar, raw_point + residual_quantiles[2])

        if 0.5 in self.quantile_estimators:
            median_remaining = np.clip(
                self.quantile_estimators[0.5].predict(matrix), 0, None
            )
            p50_model = sofar + median_remaining
            p50 = (p50_residual + p50_model) / 2.0
        else:
            p50 = p50_residual

        ordered = np.sort(np.column_stack([p10, p50, p90]), axis=1)
        return pd.DataFrame(
            {
                "point_raw_c": raw_point,
                "point_c": np.round(raw_point, 1),
                "p10_c": ordered[:, 0],
                "p50_c": ordered[:, 1],
                "p90_c": ordered[:, 2],
            },
            index=frame.index,
        )

    def predict(
        self,
        snapshot: pd.Series | dict[str, Any],
        bin_edges: Iterable[float] | None = None,
    ) -> PredictionRecord:
        row = snapshot if isinstance(snapshot, pd.Series) else pd.Series(snapshot)
        frame = pd.DataFrame([row])
        predictions = self.predict_arrays(frame).iloc[0]
        sofar = float(row["sofar_max_c_last"])
        point_raw = float(predictions["point_raw_c"])
        if bin_edges is None:
            center = float(predictions["point_c"])
            bin_edges = np.arange(np.floor(center) - 3, np.ceil(center) + 4, 1.0)
        edges = np.asarray(sorted(set(float(value) for value in bin_edges)), dtype=float)
        if edges.size < 2:
            raise ValueError("At least two distinct bin edges are required")
        samples = np.maximum(sofar, point_raw + self.calibration_residuals)
        probabilities = _bin_probabilities(samples, edges)
        quality_value = row.get("quality_flags", "")
        quality = (
            []
            if pd.isna(quality_value)
            else [item for item in str(quality_value).split("|") if item]
        )
        generated_column = "generated_at_rain" if self.variant == "rain_augmented" else "generated_at_core"
        generated = row.get(generated_column)
        generated_text = None if pd.isna(generated) else pd.Timestamp(generated).isoformat()
        date = pd.Timestamp(row["date"])
        snapshot_time = pd.Timestamp(row["snapshot_time"])
        return PredictionRecord(
            forecast_date=date.date().isoformat(),
            snapshot_observation_time=snapshot_time.isoformat(),
            generated_at=generated_text,
            current_max_c=round(sofar, 1),
            point_c=float(predictions["point_c"]),
            p10_c=round(float(predictions["p10_c"]), 2),
            p50_c=round(float(predictions["p50_c"]), 2),
            p90_c=round(float(predictions["p90_c"]), 2),
            interval_80_c=(
                round(float(predictions["p10_c"]), 2),
                round(float(predictions["p90_c"]), 2),
            ),
            temperature_bin_probabilities=probabilities,
            model_variant=self.variant,
            model_version=self.model_version,
            quality_flags=quality,
        )

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TemperatureModel":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"Artifact at {path} is not a TemperatureModel")
        return model


def _bin_probabilities(samples: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    samples = np.asarray(samples, dtype=float)
    probabilities: dict[str, float] = {}
    probabilities[f"<{edges[0]:.1f}"] = float(np.mean(samples < edges[0]))
    for left, right in zip(edges[:-1], edges[1:]):
        label = f"{left:.1f}-{right:.1f}"
        probabilities[label] = float(np.mean((samples >= left) & (samples < right)))
    probabilities[f">={edges[-1]:.1f}"] = float(np.mean(samples >= edges[-1]))
    total = sum(probabilities.values())
    if total > 0:
        probabilities = {key: round(value / total, 6) for key, value in probabilities.items()}
    return probabilities
