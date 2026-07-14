from __future__ import annotations

import numpy as np
import pandas as pd

from hko_max_temp.backtesting import build_stratified_metrics, walk_forward_predictions
from hko_max_temp.data import TIMEZONE


def test_monthly_walk_forward_uses_only_prior_training_dates():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-01", periods=500, freq="D", tz=TIMEZONE)
    sofar = 26 + np.sin(np.arange(500) / 25) + rng.normal(0, 0.2, 500)
    warming = np.clip(0.4 + rng.normal(0, 0.15, 500), 0, None)
    frame = pd.DataFrame(
        {
            "date": dates,
            "cutoff": "1330",
            "actual_max_c": sofar + warming,
            "official_forecast_c": np.round(sofar + 0.7),
            "sofar_max_c_last": sofar,
            "remaining_warming_c": warming,
            "temperature_c_last": sofar - 0.1,
            "rain_missing": False,
            "rain_h30_mean_mm": 0.0,
            "quality_flags": "",
        }
    )
    predictions = walk_forward_predictions(
        frame, variant="core", model_kind="ridge", start_year=2023
    )
    assert not predictions.empty
    assert (predictions["train_end"] < predictions["date"].dt.normalize()).all()
    assert (predictions["prediction_c"] >= predictions["sofar_max_c_last"]).all()


def test_stratification_accepts_nullable_rain_flags():
    dates = pd.date_range("2023-01-01", periods=25, freq="D", tz=TIMEZONE)
    predictions = pd.DataFrame(
        {
            "date": dates,
            "cutoff": "1330",
            "actual_max_c": 30.0,
            "official_forecast_c": 30.0,
            "prediction_c": 30.1,
            "variant": "core",
            "model_kind": "hgb",
        }
    )
    snapshots = pd.DataFrame(
        {
            "date": dates,
            "cutoff": "1330",
            "rain_any_0_1mm": pd.Series([pd.NA] * 25, dtype="boolean"),
            "solar_total_drop_from_30m_max_wm2": -20.0,
            "remaining_warming_c": 0.3,
            "official_forecast_c": 30.0,
            "actual_max_c": 30.0,
        }
    )
    result = build_stratified_metrics(predictions, snapshots)
    assert "missing" in set(result.loc[result["segment_type"] == "rain", "segment"])
