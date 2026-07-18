from __future__ import annotations

import json

import pandas as pd
import pytest

from hko_max_temp.data import TIMEZONE
from hko_max_temp.live import (
    build_live_snapshot,
    cutoff_data_gaps,
    run_collector,
    run_live_prediction,
    select_live_cutoff,
)
from hko_max_temp.live_config import LiveConfig
from hko_max_temp.live_sources import (
    ParsedLiveData,
    RemoteResponse,
    parse_actual_json,
    parse_forecast_json,
    parse_rain_csv,
    parse_station_csv,
)
from hko_max_temp.live_storage import LiveStore


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=TIMEZONE)


def response(source: str, content: str, at: str = "2025-01-15 12:45") -> RemoteResponse:
    return RemoteResponse(
        source=source,
        url=f"https://example.test/{source}",
        fetched_at=ts(at),
        status_code=200,
        headers={"content-type": "text/plain"},
        content=content.encode("utf-8-sig"),
    )


def test_select_live_cutoff_nearest_and_midpoint_goes_later():
    assert select_live_cutoff(ts("2025-01-15 12:25")) == "1230"
    assert select_live_cutoff(ts("2025-01-15 12:37")) == "1230"
    assert select_live_cutoff(ts("2025-01-15 12:15")) == "1230"
    with pytest.raises(ValueError):
        select_live_cutoff(ts("2025-01-15 11:59"))


def test_live_parsers_extract_training_stations_grids_and_daily_context():
    config = LiveConfig()
    temperature = parse_station_csv(
        "temperature",
        response(
            "temperature",
            "Date time,Automatic Weather Station,Air Temperature(degree Celsius)\n"
            "202501151230,King's Park,20.0\n"
            "202501151230,HK Observatory,21.3*\n",
        ),
        config,
    )
    assert temperature.iloc[0]["temperature_c"] == 21.3

    rain_text = "Update time,End time,Latitude,Longitude,Rainfall(mm)\n"
    for end, amount in (("1300", 0.1), ("1330", 0.2), ("1400", 0.3), ("1430", 0.4)):
        rain_text += f"202501151230,20250115{end},22.304,114.163,{amount}\n"
        rain_text += f"202501151230,20250115{end},22.304,114.182,{amount}\n"
        rain_text += f"202501151230,20250115{end},22.500,114.500,99\n"
    rain = parse_rain_csv(response("rain", rain_text), config)
    assert len(rain) == 8
    assert set(rain["longitude"]) == {114.163, 114.182}

    forecast_payload = {
        "updateTime": "2025-01-15T11:30:00+08:00",
        "weatherForecast": [
            {"forecastDate": "20250115", "forecastMaxtemp": {"value": 22, "unit": "C"}}
        ],
    }
    forecast = parse_forecast_json(
        response("forecast", json.dumps(forecast_payload)),
    )
    assert forecast[0]["official_forecast_c"] == 22

    actual_payload = {
        "fields": ["Year", "Month", "Day", "Value", "Data Completeness"],
        "data": [[2025, 1, 14, "21.7*", "C"]],
    }
    actual = parse_actual_json(response("actual", json.dumps(actual_payload)))
    assert actual[0]["actual_max_c"] == 21.7
    assert parse_actual_json(
        response(
            "actual",
            json.dumps(
                {
                    "fields": ["年/Year", "月/Month", "日/Day", "數值/Value"],
                    "data": [],
                },
                ensure_ascii=False,
            ),
        )
    ) == []


def _series(source: str, times: list[str], values: list[tuple[float, ...]]) -> pd.DataFrame:
    columns = {
        "temperature": ["temperature_c"],
        "sofar": ["sofar_max_c", "sofar_min_c"],
        "humidity": ["relative_humidity_pct"],
        "pressure": ["sea_level_pressure_hpa"],
        "solar": ["solar_total_wm2", "solar_direct_wm2", "solar_diffuse_wm2"],
    }[source]
    rows = []
    for value_time, value_tuple in zip(times, values):
        event = ts(value_time)
        rows.append(
            {
                "event_time": event,
                "available_time": event + pd.Timedelta(minutes=10),
                "availability_fallback": False,
                "availability_delay_min": 10.0,
                "conflict": False,
                **dict(zip(columns, value_tuple)),
            }
        )
    return pd.DataFrame(rows)


def test_live_snapshot_uses_no_observation_after_cutoff(tmp_path):
    store = LiveStore(tmp_path / "live")
    observations = {
        "temperature": _series(
            "temperature",
            ["2025-01-15 11:30", "2025-01-15 12:00", "2025-01-15 12:30", "2025-01-15 12:31"],
            [(20.0,), (20.5,), (21.0,), (99.0,)],
        ),
        "sofar": _series(
            "sofar",
            ["2025-01-15 12:00", "2025-01-15 12:30", "2025-01-15 12:31"],
            [(20.5, 15.0), (21.1, 15.0), (99.0, 15.0)],
        ),
        "humidity": _series("humidity", ["2025-01-15 12:00", "2025-01-15 12:30"], [(70.0,), (65.0,)]),
        "pressure": _series("pressure", ["2025-01-15 12:00", "2025-01-15 12:30"], [(1012.0,), (1011.5,)]),
        "solar": _series("solar", ["2025-01-15 12:00", "2025-01-15 12:30"], [(500.0, 300.0, 200.0), (600.0, 400.0, 200.0)]),
    }
    store.store_parsed(
        ParsedLiveData(
            observations=observations,
            forecasts=[
                {
                    "date": ts("2025-01-15 00:00"),
                    "official_forecast_c": 22.0,
                    "update_time": ts("2025-01-15 11:30"),
                    "available_time": ts("2025-01-15 11:31"),
                }
            ],
            actuals=[
                {
                    "date": ts("2025-01-14 00:00"),
                    "actual_max_c": 21.7,
                    "available_time": ts("2025-01-15 01:30"),
                }
            ],
        )
    )
    snapshot = build_live_snapshot(
        store,
        ts("2025-01-15 12:45"),
        "1230",
        mode="full_collector",
        started_at=None,
        config=LiveConfig(),
    )
    assert snapshot.row["temperature_c_last"] == 21.0
    assert snapshot.row["sofar_max_c_last"] == 21.1
    assert snapshot.row["official_forecast_c"] == 22.0
    assert snapshot.training_eligible
    assert cutoff_data_gaps(
        store,
        ts("2025-01-15 12:45"),
        "1230",
        mode="full_collector",
        started_at=None,
    ) == []
    assert set(
        cutoff_data_gaps(
            store,
            ts("2025-01-15 13:00"),
            "1300",
            mode="full_collector",
            started_at=None,
        )
    ) == {"temperature", "sofar", "humidity", "pressure", "solar"}


def test_repeated_identical_observation_is_not_a_conflict(tmp_path):
    store = LiveStore(tmp_path / "live")
    first = _series("temperature", ["2025-01-15 12:30"], [(21.0,)])
    second = first.copy()
    second["available_time"] = second["available_time"] + pd.Timedelta(minutes=2)
    second["availability_delay_min"] = 12.0
    store.store_parsed(ParsedLiveData(observations={"temperature": first}))
    store.store_parsed(ParsedLiveData(observations={"temperature": second}))
    loaded = store.load_observations(ts("2025-01-15 12:45"), ts("2025-01-15 12:30"))
    assert not bool(loaded["temperature"].iloc[0]["conflict"])
    click_loaded = store.load_observations(
        ts("2025-01-15 12:45"),
        ts("2025-01-15 12:30"),
        available_since=ts("2025-01-15 12:41"),
    )
    assert len(click_loaded["temperature"]) == 1
    assert click_loaded["temperature"].iloc[0]["available_time"] == ts("2025-01-15 12:42")


def test_forecast_for_cutoff_uses_latest_prior_day_issue_without_future_revision(tmp_path):
    store = LiveStore(tmp_path / "live")
    store.store_parsed(
        ParsedLiveData(
            forecasts=[
                {
                    "date": ts("2025-01-15 00:00"),
                    "official_forecast_c": 22.0,
                    "update_time": ts("2025-01-14 11:30"),
                    "available_time": ts("2025-01-14 11:31"),
                },
                {
                    "date": ts("2025-01-15 00:00"),
                    "official_forecast_c": 23.0,
                    "update_time": ts("2025-01-15 12:05"),
                    "available_time": ts("2025-01-15 12:06"),
                },
            ]
        )
    )

    assert store.load_forecast_for_cutoff(
        ts("2025-01-15 00:00"), ts("2025-01-15 12:00")
    ) == 22.0


class FakeFetcher:
    def __init__(self):
        self.payloads = {
            "temperature": "Date time,Automatic Weather Station,Air Temperature(degree Celsius)\n202501151230,HK Observatory,21.0\n",
            "humidity": "Date time,Automatic Weather Station,Relative Humidity(percent)\n202501151230,HK Observatory,65\n",
            "pressure": "Date time,Automatic Weather Station,Mean Sea Level Pressure(hPa)\n202501151230,HK Observatory,1011.5\n",
            "solar": "Date time,Automatic Weather Station,Global Solar Radiation(watt/square meter),Direct Solar Radiation(watt/square meter),Diffuse Radiation(watt/square meter)\n202501151230,King's Park,600,400,200\n",
            "sofar": "Date time,Automatic Weather Station,Maximum Air Temperature Since Midnight(degree Celsius),Minimum Air Temperature Since Midnight(degree Celsius)\n202501151230,HK Observatory,21.1,15.0\n",
        }
        rain = "Update time,End time,Latitude,Longitude,Rainfall(mm)\n"
        for end in ("1300", "1330", "1400", "1430"):
            for longitude in (114.163, 114.182):
                rain += f"202501151230,20250115{end},22.304,{longitude},0.0\n"
        self.payloads["rain"] = rain
        self.payloads["forecast"] = json.dumps(
            {
                "updateTime": "2025-01-15T11:30:00+08:00",
                "weatherForecast": [
                    {"forecastDate": "20250115", "forecastMaxtemp": {"value": 22}}
                ],
            }
        )
        self.payloads["actual"] = json.dumps(
            {"fields": ["Year", "Month", "Day", "Value"], "data": [[2025, 1, 14, 21.7]]}
        )

    def get(self, source, url, *, fetched_at, params=None):
        return response(source, self.payloads[source], fetched_at.strftime("%Y-%m-%d %H:%M"))


def test_end_to_end_late_click_outputs_click_only(tmp_path):
    now = ts("2025-01-15 12:45")
    result = run_live_prediction(
        live_dir=tmp_path / "live",
        model_dir="outputs/models",
        config=LiveConfig(),
        started_at=ts("2025-01-15 12:37"),
        fetcher=FakeFetcher(),
        now_fn=lambda: now,
        wait=False,
    )
    assert result["status"] == "completed"
    assert result["target_cutoff"] == "1230"
    assert set(result["predictions"]) == {"click_only"}
    assert result["predictions"]["click_only"]["point_c"] >= 21.1


def test_manual_prediction_runs_as_soon_as_cutoff_content_is_ready(tmp_path):
    now = ts("2025-01-15 12:31")
    result = run_live_prediction(
        live_dir=tmp_path / "live",
        model_dir="outputs/models",
        config=LiveConfig(),
        started_at=now,
        fetcher=FakeFetcher(),
        now_fn=lambda: now,
        wait=True,
    )
    assert result["status"] == "completed"
    assert result["target_cutoff"] == "1230"
    assert "click_only" in result["predictions"]


def test_collector_locks_ready_shadow_cutoffs(tmp_path):
    live_dir = tmp_path / "live"
    store = LiveStore(live_dir)
    observations = {
        "temperature": _series(
            "temperature",
            ["2025-01-15 11:30", "2025-01-15 12:00", "2025-01-15 12:30"],
            [(20.0,), (20.5,), (21.0,)],
        ),
        "sofar": _series(
            "sofar",
            ["2025-01-15 12:00", "2025-01-15 12:30"],
            [(20.5, 15.0), (21.1, 15.0)],
        ),
        "humidity": _series("humidity", ["2025-01-15 12:00", "2025-01-15 12:30"], [(70.0,), (65.0,)]),
        "pressure": _series("pressure", ["2025-01-15 12:00", "2025-01-15 12:30"], [(1012.0,), (1011.5,)]),
        "solar": _series("solar", ["2025-01-15 12:00", "2025-01-15 12:30"], [(500.0, 300.0, 200.0), (600.0, 400.0, 200.0)]),
    }
    store.store_parsed(ParsedLiveData(observations=observations))
    now = ts("2025-01-15 12:45")
    result = run_collector(
        live_dir=live_dir,
        model_dir="outputs/models",
        config=LiveConfig(),
        fetcher=FakeFetcher(),
        now_fn=lambda: now,
        once=True,
    )
    assert result["generated_cutoffs"] == ["1200", "1230"]
    predictions = store.predictions()
    assert set(predictions["cutoff"]) == {"1200", "1230"}
    assert set(predictions["mode"]) == {"full_collector"}
