from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hko_max_temp.api import predict_with_verification
from hko_max_temp.data import TIMEZONE
from hko_max_temp.modeling import TemperatureModel


def synthetic_snapshots(rows: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=rows, freq="D", tz=TIMEZONE)
    sofar = 25 + 5 * np.sin(np.arange(rows) / 30) + rng.normal(0, 0.3, rows)
    remaining = np.clip(0.5 - rng.normal(0, 0.2, rows), 0, None)
    frame = pd.DataFrame(
        {
            "date": dates,
            "cutoff": "1330",
            "snapshot_time": dates + pd.Timedelta(hours=13, minutes=30),
            "generated_at_core": dates + pd.Timedelta(hours=13, minutes=40),
            "generated_at_rain": dates + pd.Timedelta(hours=13, minutes=45),
            "official_forecast_c": np.round(sofar + 0.8),
            "sofar_max_c_last": sofar,
            "temperature_c_last": sofar - 0.1,
            "rain_missing": False,
            "rain_h30_mean_mm": 0.0,
            "actual_max_c": sofar + remaining,
            "remaining_warming_c": remaining,
            "quality_flags": "",
        }
    )
    return frame


def test_prediction_is_bounded_by_observed_max_and_bins_sum_to_one():
    frame = synthetic_snapshots()
    model = TemperatureModel.fit(
        frame,
        cutoff="1330",
        variant="core",
        model_version="0.1.0-2023-06-29",
    )
    row = frame.iloc[-1].copy()
    row["sofar_max_c_last"] = 35.0
    row["quality_flags"] = np.nan
    record = model.predict(row, bin_edges=[33, 34, 35, 36, 37])
    assert record.point_c >= 35.0
    assert record.p10_c >= 35.0
    assert record.p10_c <= record.p50_c <= record.p90_c
    assert sum(record.temperature_bin_probabilities.values()) == pytest.approx(1.0)
    assert record.quality_flags == []

    row["actual_max_c"] = 35.2
    row["official_forecast_c"] = 35.5
    verified = predict_with_verification(
        row, model=model, bin_edges=[33, 34, 35, 36, 37]
    )
    assert verified["official_forecast_c"] == 35.5
    assert verified["actual_max_c"] == 35.2
    assert verified["verification"]["status"] == "verified"
    assert verified["verification"]["evaluation_scope"] == "historical_replay"
    assert verified["verification"]["is_out_of_sample"] is False
    assert verified["verification"]["model_signed_error_c"] == pytest.approx(
        round(verified["point_c"] - 35.2, 3)
    )
    assert "point_c" in verified["field_notes"]

    pending_row = row.copy()
    pending_row["actual_max_c"] = np.nan
    pending = predict_with_verification(pending_row, model=model)
    assert pending["verification"]["status"] == "pending_actual"
    assert pending["verification"]["model_absolute_error_c"] is None
