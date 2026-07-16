from __future__ import annotations

from datetime import date

import pandas as pd

from hko_max_temp.dashboard import (
    _polymarket_date_mode,
    _predictions_for_date,
    _temperature_probability_table,
)


def test_predictions_for_date_filters_calendar_selection():
    predictions = pd.DataFrame(
        {
            "forecast_date": ["2026-07-14", "2026-07-15", "2026-07-15"],
            "cutoff": ["1330", "1200", "1230"],
        }
    )

    selected = _predictions_for_date(predictions, date(2026, 7, 15))

    assert selected["cutoff"].tolist() == ["1200", "1230"]
    assert len(_predictions_for_date(predictions, date(2026, 7, 16))) == 0


def test_temperature_probability_table_expands_prediction_json():
    predictions = pd.DataFrame(
        {
            "cutoff": ["1200"],
            "mode": ["full_collector"],
            "run_kind": ["shadow"],
            "prediction_json": [
                '{"temperature_bin_probabilities":{"28.0-29.0":0.25,"29.0-30.0":0.75}}'
            ],
        }
    )
    table = _temperature_probability_table(predictions)
    assert table.loc[0, "28.0-29.0"] == 25.0
    assert table.loc[0, "29.0-30.0"] == 75.0


def test_polymarket_date_mode_limits_live_and_historical_queries():
    today = date(2026, 7, 16)
    assert _polymarket_date_mode(date(2026, 7, 16), today) == "live"
    assert _polymarket_date_mode(date(2026, 7, 18), today) == "live"
    assert _polymarket_date_mode(date(2026, 7, 15), today) == "settlement"
    assert _polymarket_date_mode(date(2026, 7, 13), today) == "settlement"
    assert _polymarket_date_mode(date(2026, 7, 12), today) == "unavailable"
