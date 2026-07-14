from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hko_max_temp.data import LoadedData, TIMEZONE
from hko_max_temp.features import build_snapshot_table


def ts(text: str) -> pd.Timestamp:
    return pd.to_datetime(text).tz_localize(TIMEZONE)


def series_frame(times, **values):
    frame = pd.DataFrame({"event_time": [ts(value) for value in times], **values})
    frame["available_time"] = frame["event_time"] + pd.Timedelta(minutes=10)
    frame["availability_fallback"] = False
    frame["availability_delay_min"] = 10.0
    frame["conflict"] = False
    return frame


def test_snapshot_never_uses_observation_after_cutoff_and_reconstructs_rain():
    times = ["2025-07-01 11:50", "2025-07-01 12:00", "2025-07-01 12:10"]
    series = {
        "sofar": series_frame(times, sofar_max_c=[30.0, 30.2, 30.5], sofar_min_c=[27, 27, 27]),
        "temperature": series_frame(times, temperature_c=[29.8, 30.1, 30.4]),
        "humidity": series_frame(times, relative_humidity_pct=[70, 68, 66]),
        "solar": series_frame(
            times,
            solar_total_wm2=[500, 550, 600],
            solar_direct_wm2=[300, 350, 400],
            solar_diffuse_wm2=[200, 200, 200],
        ),
        "pressure": series_frame(times, sea_level_pressure_hpa=[1008.0, 1007.9, 1007.8]),
    }
    rain_rows = []
    for issue, amount in [("2025-07-01 12:00", 0.2), ("2025-07-01 12:12", 9.0)]:
        for horizon in (30, 60, 90, 120):
            for lon in (114.163, 114.182):
                rain_rows.append(
                    {
                        "event_time": ts(issue),
                        "forecast_end": ts(issue) + pd.Timedelta(minutes=horizon),
                        "available_time": ts(issue) + pd.Timedelta(minutes=15),
                        "availability_fallback": False,
                        "availability_delay_min": 15.0,
                        "latitude": 22.304,
                        "longitude": lon,
                        "rain_mm": amount,
                        "conflict": False,
                    }
                )
    daily = pd.DataFrame(
        {
            "date": [ts("2025-07-01 00:00")],
            "actual_max_c": [31.0],
            "official_forecast_c": [31.0],
        }
    )
    loaded = LoadedData(series=series, rain=pd.DataFrame(rain_rows), daily=daily, quality={})
    snapshots = build_snapshot_table(loaded, ["1200"])
    row = snapshots.iloc[0]
    assert row["sofar_max_c_last"] == 30.2
    assert row["temperature_c_last"] == 30.1
    assert row["remaining_warming_c"] == pytest.approx(0.8)
    assert row["rain_h30_mean_mm"] == 0.2
    assert row["rain_update_age_min"] == 0
    assert row["generated_at_core"] == ts("2025-07-01 12:10")
