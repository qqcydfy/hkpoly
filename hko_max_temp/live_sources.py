from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from .data import TIMEZONE, parse_hk_timestamp
from .live_config import LiveConfig


@dataclass(slots=True)
class RemoteResponse:
    source: str
    url: str
    fetched_at: pd.Timestamp
    status_code: int | None
    headers: dict[str, str]
    content: bytes
    error: str | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass(slots=True)
class ParsedLiveData:
    observations: dict[str, pd.DataFrame] = field(default_factory=dict)
    forecasts: list[dict[str, Any]] = field(default_factory=list)
    actuals: list[dict[str, Any]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class HttpFetcher:
    def __init__(self, timeout_seconds: int = 20, session: requests.Session | None = None):
        self.timeout_seconds = timeout_seconds
        self.session = session
        self.headers = {"User-Agent": "hko-max-temp-paper-live/0.2 (+local research)"}
        if self.session is not None:
            self.session.headers.update(self.headers)

    def get(
        self,
        source: str,
        url: str,
        *,
        fetched_at: pd.Timestamp,
        params: dict[str, Any] | None = None,
    ) -> RemoteResponse:
        try:
            if self.session is None:
                response = requests.get(
                    url,
                    params=params,
                    timeout=self.timeout_seconds,
                    headers=self.headers,
                )
            else:
                response = self.session.get(url, params=params, timeout=self.timeout_seconds)
            response.raise_for_status()
            return RemoteResponse(
                source=source,
                url=response.url,
                fetched_at=fetched_at,
                status_code=response.status_code,
                headers={str(key): str(value) for key, value in response.headers.items()},
                content=response.content,
            )
        except requests.RequestException as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            return RemoteResponse(
                source=source,
                url=url,
                fetched_at=fetched_at,
                status_code=status,
                headers={},
                content=b"",
                error=f"{type(error).__name__}: {error}",
            )


def _float(value: Any) -> float:
    text = str(value).strip().rstrip("*")
    if text in {"", "-", "--", "N/A", "NA", "M", "/", "null", "None"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _decode_csv(content: bytes) -> list[list[str]]:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "big5", "cp950"):
        try:
            text = content.decode(encoding)
            return list(csv.reader(io.StringIO(text)))
        except (UnicodeDecodeError, csv.Error) as error:
            last_error = error
    raise ValueError(f"Unable to decode CSV response: {last_error}")


def _metadata(fetched_at: pd.Timestamp) -> dict[str, Any]:
    return {
        "available_time": fetched_at,
        "availability_fallback": False,
        "availability_delay_min": np.nan,
        "conflict": False,
    }


def parse_station_csv(
    source: str,
    response: RemoteResponse,
    config: LiveConfig,
) -> pd.DataFrame:
    rows = _decode_csv(response.content)
    if len(rows) < 2:
        raise ValueError("CSV response contains no data rows")
    station = config.solar_station if source == "solar" else config.hko_station
    value_columns = {
        "temperature": ("temperature_c",),
        "humidity": ("relative_humidity_pct",),
        "pressure": ("sea_level_pressure_hpa",),
        "solar": (
            "solar_total_wm2",
            "solar_direct_wm2",
            "solar_diffuse_wm2",
        ),
        "sofar": ("sofar_max_c", "sofar_min_c"),
    }[source]
    parsed: list[dict[str, Any]] = []
    for row in rows[1:]:
        if len(row) < 2 or row[1].strip() != station:
            continue
        try:
            event_time = parse_hk_timestamp(row[0])
        except (TypeError, ValueError):
            continue
        values = {name: _float(row[index + 2]) for index, name in enumerate(value_columns)}
        parsed.append(
            {
                "event_time": event_time,
                **_metadata(response.fetched_at),
                **values,
            }
        )
    if not parsed:
        raise ValueError(f"Station {station!r} was not present in {source} response")
    frame = pd.DataFrame(parsed).sort_values("event_time").drop_duplicates("event_time")
    frame["availability_delay_min"] = (
        (frame["available_time"] - frame["event_time"]).dt.total_seconds() / 60.0
    )
    return frame.reset_index(drop=True)


def parse_rain_csv(response: RemoteResponse, config: LiveConfig) -> pd.DataFrame:
    rows = _decode_csv(response.content)
    parsed: list[dict[str, Any]] = []
    for row in rows[1:]:
        if len(row) < 5:
            continue
        try:
            event_time = parse_hk_timestamp(row[0])
            forecast_end = parse_hk_timestamp(row[1])
            latitude = float(row[2])
            longitude = float(row[3])
            rain_mm = _float(row[4])
        except (TypeError, ValueError):
            continue
        selected = any(
            abs(latitude - expected_lat) <= 0.0005
            and abs(longitude - expected_lon) <= 0.0005
            for expected_lat, expected_lon in config.rain_grid_points
        )
        if not selected:
            continue
        parsed.append(
            {
                "event_time": event_time,
                "forecast_end": forecast_end,
                "latitude": latitude,
                "longitude": longitude,
                "rain_mm": rain_mm,
                **_metadata(response.fetched_at),
            }
        )
    if not parsed:
        raise ValueError("Rain response did not contain the configured HKO grid points")
    frame = pd.DataFrame(parsed)
    frame["availability_delay_min"] = (
        (frame["available_time"] - frame["event_time"]).dt.total_seconds() / 60.0
    )
    return frame.sort_values(
        ["event_time", "forecast_end", "latitude", "longitude"]
    ).reset_index(drop=True)


def parse_forecast_json(response: RemoteResponse) -> list[dict[str, Any]]:
    payload = json.loads(response.content.decode("utf-8-sig"))
    update_value = payload.get("updateTime") or payload.get("update_time")
    update_time = pd.to_datetime(update_value, errors="coerce")
    if pd.isna(update_time):
        update_time = response.fetched_at
    elif update_time.tzinfo is None:
        update_time = update_time.tz_localize(TIMEZONE)
    else:
        update_time = update_time.tz_convert(TIMEZONE)
    output: list[dict[str, Any]] = []
    for item in payload.get("weatherForecast", []):
        date_value = str(item.get("forecastDate", ""))
        try:
            date = pd.to_datetime(date_value, format="%Y%m%d").tz_localize(TIMEZONE)
        except (TypeError, ValueError):
            continue
        maximum = item.get("forecastMaxtemp", {})
        value = maximum.get("value") if isinstance(maximum, dict) else maximum
        numeric = _float(value)
        if not np.isfinite(numeric):
            continue
        output.append(
            {
                "date": date,
                "official_forecast_c": numeric,
                "update_time": update_time,
                "available_time": response.fetched_at,
            }
        )
    if not output:
        raise ValueError("Forecast JSON did not contain forecastMaxtemp records")
    return output


def parse_actual_json(response: RemoteResponse) -> list[dict[str, Any]]:
    payload = json.loads(response.content.decode("utf-8-sig"))
    fields = [str(item).strip().lower() for item in payload.get("fields", [])]
    data = payload.get("data", [])
    output: list[dict[str, Any]] = []
    for row in data:
        if not isinstance(row, (list, tuple)) or len(row) < 4:
            continue
        try:
            if fields:
                year_index = next((i for i, value in enumerate(fields) if "year" in value), 0)
                month_index = next((i for i, value in enumerate(fields) if "month" in value), 1)
                day_index = next((i for i, value in enumerate(fields) if "day" in value), 2)
                value_index = next(
                    (i for i, value in enumerate(fields) if "value" in value or "temperature" in value),
                    3,
                )
            else:
                year_index, month_index, day_index, value_index = 0, 1, 2, 3
            date = pd.Timestamp(
                int(row[year_index]), int(row[month_index]), int(row[day_index]), tz=TIMEZONE
            )
            value = _float(row[value_index])
        except (TypeError, ValueError, IndexError):
            continue
        if np.isfinite(value):
            output.append(
                {
                    "date": date,
                    "actual_max_c": value,
                    "available_time": response.fetched_at,
                }
            )
    return output


def fetch_live_responses(
    config: LiveConfig,
    fetcher: HttpFetcher,
    fetched_at: pd.Timestamp,
    *,
    include_actual: bool = False,
) -> list[RemoteResponse]:
    jobs: list[tuple[str, str, dict[str, Any] | None]] = [
        (source, config.source_urls[source], None)
        for source in ("temperature", "humidity", "pressure", "solar", "sofar", "rain", "forecast")
    ]
    if include_actual:
        jobs.append(
            (
                "actual",
                config.source_urls["actual"],
                {
                    "dataType": "CLMMAXT",
                    "lang": "en",
                    "rformat": "json",
                    "station": "HKO",
                    "year": fetched_at.year,
                    "month": fetched_at.month,
                },
            )
        )
        if fetched_at.day <= 2:
            previous = fetched_at - pd.DateOffset(months=1)
            jobs.append(
                (
                    "actual",
                    config.source_urls["actual"],
                    {
                        "dataType": "CLMMAXT",
                        "lang": "en",
                        "rformat": "json",
                        "station": "HKO",
                        "year": previous.year,
                        "month": previous.month,
                    },
                )
            )
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as executor:
        futures = [
            executor.submit(
                fetcher.get,
                source,
                url,
                fetched_at=fetched_at,
                params=params,
            )
            for source, url, params in jobs
        ]
        return [future.result() for future in futures]


def parse_live_responses(
    responses: Iterable[RemoteResponse], config: LiveConfig
) -> ParsedLiveData:
    parsed = ParsedLiveData()
    for response in responses:
        if response.error:
            parsed.errors[response.source] = response.error
            continue
        try:
            if response.source in {"temperature", "humidity", "pressure", "solar", "sofar"}:
                frame = parse_station_csv(response.source, response, config)
                previous = parsed.observations.get(response.source)
                parsed.observations[response.source] = (
                    frame if previous is None else pd.concat([previous, frame], ignore_index=True)
                )
            elif response.source == "rain":
                frame = parse_rain_csv(response, config)
                previous = parsed.observations.get("rain")
                parsed.observations["rain"] = (
                    frame if previous is None else pd.concat([previous, frame], ignore_index=True)
                )
            elif response.source == "forecast":
                parsed.forecasts.extend(parse_forecast_json(response))
            elif response.source == "actual":
                parsed.actuals.extend(parse_actual_json(response))
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            parsed.errors[response.source] = f"{type(error).__name__}: {error}"
    return parsed
