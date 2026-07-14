from __future__ import annotations

import pandas as pd

from hko_max_temp.data import (
    TIMEZONE,
    _read_file_series,
    _safe_float,
    infer_available_time,
    parse_hk_timestamp,
)


def test_content_time_is_authoritative_and_filename_only_sets_availability():
    event = parse_hk_timestamp("202501011200")
    available, fallback, delay = infer_available_time(
        "20250101-1215-latest_1min_temperature_sc.csv", event, 10
    )
    assert event.hour == 12 and event.minute == 0
    assert str(event.tz) == TIMEZONE
    assert available == parse_hk_timestamp("202501011215")
    assert fallback is False
    assert delay == 15


def test_implausible_filename_time_uses_conservative_fallback():
    event = parse_hk_timestamp("202501011200")
    available, fallback, delay = infer_available_time(
        "20260101-1200-latest_1min_temperature_sc.csv", event, 10
    )
    assert available == event + pd.Timedelta(minutes=10)
    assert fallback is True
    assert delay == 10


def test_partial_source_row_keeps_available_variables(tmp_path):
    month = tmp_path / "solar" / "202501"
    month.mkdir(parents=True)
    path = month / "20250101-1210-latest_1min_solar_sc.csv"
    path.write_text(
        "time,station,total,direct,diffuse\n202501011200,King's Park,500,-,200\n",
        encoding="utf-8",
    )
    frame, quality = _read_file_series(
        tmp_path,
        "solar",
        ["total", "direct", "diffuse"],
        [2, 3, 4],
        10,
    )
    assert len(frame) == 1
    assert frame.iloc[0]["total"] == 500
    assert pd.isna(frame.iloc[0]["direct"])
    assert frame.iloc[0]["diffuse"] == 200
    assert quality["missing_values"]["direct"] == 1


def test_quality_suffix_and_duplicated_decimal_are_repaired():
    assert _safe_float("16.6*") == 16.6
    assert _safe_float("743.0.0") == 743.0
