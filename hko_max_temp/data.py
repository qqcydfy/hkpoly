from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

TIMEZONE = "Asia/Hong_Kong"
_FILENAME_TIME = re.compile(r"(?P<date>\d{8})-(?P<time>\d{4})-")
_NUMERIC_PREFIX = re.compile(r"^[\s]*([-+]?\d+(?:\.\d+)?)")


@dataclass(slots=True)
class LoadedData:
    series: dict[str, pd.DataFrame]
    rain: pd.DataFrame
    daily: pd.DataFrame
    quality: dict[str, dict]


def parse_hk_timestamp(value: str) -> pd.Timestamp:
    """Parse a YYYYmmddHHMM content timestamp as Hong Kong local time."""
    value = str(value).strip().lstrip("\ufeff")
    if not re.fullmatch(r"\d{12}", value):
        raise ValueError(f"Invalid content timestamp: {value!r}")
    return pd.to_datetime(value, format="%Y%m%d%H%M").tz_localize(TIMEZONE)


def parse_hk_date(value: str) -> pd.Timestamp:
    value = str(value).strip().lstrip("\ufeff")
    return pd.to_datetime(value, format="%Y%m%d").tz_localize(TIMEZONE)


def infer_available_time(
    file_name: str,
    event_time: pd.Timestamp,
    fallback_delay_min: int,
    max_valid_delay_min: int = 60,
) -> tuple[pd.Timestamp, bool, float]:
    """Infer capture time without ever replacing the content/event timestamp.

    File-name timestamps are accepted only as an availability proxy when they
    occur between zero and ``max_valid_delay_min`` minutes after event time.
    Otherwise a conservative source-specific fallback delay is used.
    """
    match = _FILENAME_TIME.search(Path(file_name).name)
    if match:
        try:
            captured = parse_hk_timestamp(match.group("date") + match.group("time"))
            delay = (captured - event_time).total_seconds() / 60.0
            if 0 <= delay <= max_valid_delay_min:
                return captured, False, delay
        except (TypeError, ValueError):
            pass
    available = event_time + timedelta(minutes=fallback_delay_min)
    return available, True, float(fallback_delay_min)


def _first_data_row(path: Path) -> list[str] | None:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            return next(reader, None)
    except (OSError, csv.Error):
        return None


def _deduplicate_series(frame: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.sort_values(["event_time", "available_time"])
    conflict = frame.groupby("event_time")[value_columns].nunique(dropna=True).max(axis=1) > 1
    aggregations: dict[str, str] = {column: "mean" for column in value_columns}
    aggregations.update(
        available_time="min",
        availability_fallback="max",
        availability_delay_min="min",
    )
    result = frame.groupby("event_time", as_index=False).agg(aggregations)
    result["conflict"] = result["event_time"].map(conflict).fillna(False).astype(bool)
    return result.sort_values("event_time").reset_index(drop=True)


def _read_file_series(
    root: Path,
    directory: str,
    value_columns: list[str],
    value_positions: list[int],
    fallback_delay_min: int,
) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    files = sorted((root / directory).glob("*/*.csv"))
    bad_rows = 0
    repaired_numeric_values = 0
    for path in files:
        row = _first_data_row(path)
        if not row:
            bad_rows += 1
            continue
        try:
            event_time = parse_hk_timestamp(row[0])
            values = {}
            for name, position in zip(value_columns, value_positions):
                raw_value = row[position] if position < len(row) else ""
                parsed_value, repaired = _parse_float_with_flag(raw_value)
                values[name] = parsed_value
                repaired_numeric_values += int(repaired)
            available_time, fallback, delay = infer_available_time(
                path.name, event_time, fallback_delay_min
            )
        except (IndexError, TypeError, ValueError):
            bad_rows += 1
            continue
        rows.append(
            {
                "event_time": event_time,
                "available_time": available_time,
                "availability_fallback": fallback,
                "availability_delay_min": delay,
                **values,
            }
        )
    raw = pd.DataFrame(rows)
    frame = _deduplicate_series(raw, value_columns)
    quality = _series_quality(frame, len(files), len(rows), bad_rows)
    quality["missing_values"] = {
        column: int(frame[column].isna().sum()) for column in value_columns
    }
    quality["repaired_numeric_values"] = int(repaired_numeric_values)
    return frame, quality


def _safe_float(value: str) -> float:
    return _parse_float_with_flag(value)[0]


def _parse_float_with_flag(value: str) -> tuple[float, bool]:
    text = str(value).strip()
    if text in {"", "-", "--", "N/A", "NA", "null", "None"}:
        return np.nan, False
    try:
        return float(text), False
    except ValueError:
        match = _NUMERIC_PREFIX.match(text)
        if not match:
            raise
        return float(match.group(1)), True


def _read_temperature(root: Path) -> tuple[pd.DataFrame, dict]:
    path = root / "nowtemp_selected" / "observatory_temperature_all.csv"
    raw = pd.read_csv(path, dtype={"date_time": str}, encoding="utf-8-sig")
    rows: list[dict] = []
    bad_rows = 0
    for item in raw.itertuples(index=False):
        try:
            event_time = parse_hk_timestamp(item.date_time)
            value = float(item.temperature_c)
            available_time, fallback, delay = infer_available_time(
                str(item.source_file), event_time, 10
            )
        except (TypeError, ValueError):
            bad_rows += 1
            continue
        rows.append(
            {
                "event_time": event_time,
                "available_time": available_time,
                "availability_fallback": fallback,
                "availability_delay_min": delay,
                "temperature_c": value,
            }
        )
    frame = _deduplicate_series(pd.DataFrame(rows), ["temperature_c"])
    quality = _series_quality(frame, len(raw), len(rows), bad_rows)
    return frame, quality


def _read_rain(root: Path) -> tuple[pd.DataFrame, dict]:
    files = sorted((root / "rainfcselect").glob("*/*.csv"))
    rows: list[dict] = []
    bad_rows = 0
    for path in files:
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                reader = csv.reader(handle)
                next(reader, None)
                for row in reader:
                    try:
                        event_time = parse_hk_timestamp(row[0])
                        forecast_end = parse_hk_timestamp(row[1])
                        available_time, fallback, delay = infer_available_time(
                            path.name, event_time, 15
                        )
                        rows.append(
                            {
                                "event_time": event_time,
                                "forecast_end": forecast_end,
                                "available_time": available_time,
                                "availability_fallback": fallback,
                                "availability_delay_min": delay,
                                "latitude": float(row[2]),
                                "longitude": float(row[3]),
                                "rain_mm": float(row[4]),
                            }
                        )
                    except (IndexError, TypeError, ValueError):
                        bad_rows += 1
        except OSError:
            bad_rows += 1
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw, {"input_files": len(files), "bad_rows": bad_rows, "rows": 0}
    keys = ["event_time", "forecast_end", "latitude", "longitude"]
    conflict = raw.groupby(keys)["rain_mm"].nunique(dropna=False) > 1
    rain = (
        raw.groupby(keys, as_index=False)
        .agg(
            rain_mm=("rain_mm", "mean"),
            available_time=("available_time", "min"),
            availability_fallback=("availability_fallback", "max"),
            availability_delay_min=("availability_delay_min", "min"),
        )
        .sort_values(["event_time", "forecast_end", "latitude", "longitude"])
        .reset_index(drop=True)
    )
    rain["conflict"] = [bool(conflict.get(tuple(row), False)) for row in rain[keys].itertuples(index=False, name=None)]
    quality = _series_quality(rain, len(files), len(rows), bad_rows, event_column="event_time")
    quality["unique_grid_points"] = int(rain[["latitude", "longitude"]].drop_duplicates().shape[0])
    return rain, quality


def _series_quality(
    frame: pd.DataFrame,
    input_files: int,
    raw_rows: int,
    bad_rows: int,
    event_column: str = "event_time",
) -> dict:
    if frame.empty:
        return {
            "input_files": input_files,
            "raw_rows": raw_rows,
            "rows": 0,
            "bad_rows": bad_rows,
        }
    event = frame[event_column]
    return {
        "input_files": int(input_files),
        "raw_rows": int(raw_rows),
        "rows": int(len(frame)),
        "bad_rows": int(bad_rows),
        "days": int(event.dt.normalize().nunique()),
        "event_min": event.min().isoformat(),
        "event_max": event.max().isoformat(),
        "conflict_rows": int(frame.get("conflict", pd.Series(False, index=frame.index)).sum()),
        "availability_fallback_rows": int(
            frame.get("availability_fallback", pd.Series(False, index=frame.index)).sum()
        ),
        "median_availability_delay_min": float(frame["availability_delay_min"].median()),
    }


def _read_daily(root: Path) -> pd.DataFrame:
    forecast = pd.read_csv(
        root / "daily_max_temperature_forecast.csv",
        dtype={"forecast_date": str},
        encoding="utf-8-sig",
    )
    forecast["date"] = forecast["forecast_date"].map(parse_hk_date)
    forecast["official_forecast_c"] = pd.to_numeric(
        forecast["max_temperature_c"], errors="coerce"
    )

    actual_rows: list[tuple[pd.Timestamp, float]] = []
    with (root / "CLMMAXT_HKO_2022_2025.csv").open(
        "r", encoding="utf-8-sig", errors="replace", newline=""
    ) as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            try:
                date = pd.Timestamp(int(row[0]), int(row[1]), int(row[2]), tz=TIMEZONE)
                actual_rows.append((date, float(row[3])))
            except (IndexError, TypeError, ValueError):
                continue
    actual = pd.DataFrame(actual_rows, columns=["date", "actual_max_c"])
    daily = actual.merge(
        forecast[["date", "official_forecast_c"]], on="date", how="outer", validate="one_to_one"
    ).sort_values("date")
    return daily.reset_index(drop=True)


def _missing_days(frame: pd.DataFrame, start: str, end: str) -> list[str]:
    if frame.empty:
        return []
    observed = set(frame["event_time"].dt.strftime("%Y%m%d"))
    expected = pd.date_range(start, end, freq="D", tz=TIMEZONE)
    return [date.strftime("%Y%m%d") for date in expected if date.strftime("%Y%m%d") not in observed]


def load_data(data_root: str | Path) -> LoadedData:
    """Load and normalize every source using content timestamps as event time."""
    root = Path(data_root)
    series: dict[str, pd.DataFrame] = {}
    quality: dict[str, dict] = {}

    specs = {
        "sofar": ("sofarmaxtemp_selected", ["sofar_max_c", "sofar_min_c"], [2, 3], 10),
        "humidity": ("shidu_selected", ["relative_humidity_pct"], [2], 10),
        "solar": (
            "sunrad_selected",
            ["solar_total_wm2", "solar_direct_wm2", "solar_diffuse_wm2"],
            [2, 3, 4],
            10,
        ),
        "pressure": ("qiya_selected", ["sea_level_pressure_hpa"], [2], 10),
    }
    for name, (directory, columns, positions, delay) in specs.items():
        series[name], quality[name] = _read_file_series(
            root, directory, columns, positions, delay
        )
    series["temperature"], quality["temperature"] = _read_temperature(root)
    rain, quality["rain"] = _read_rain(root)
    daily = _read_daily(root)

    for name, frame in series.items():
        quality[name]["missing_days"] = _missing_days(frame, "2022-01-01", "2025-12-31")
    quality["rain"]["missing_days"] = _missing_days(rain, "2023-01-01", "2025-12-31")
    quality["daily"] = {
        "rows": int(len(daily)),
        "actual_missing": int(daily["actual_max_c"].isna().sum()),
        "official_forecast_missing": int(daily["official_forecast_c"].isna().sum()),
        "date_min": daily["date"].min().isoformat(),
        "date_max": daily["date"].max().isoformat(),
    }
    return LoadedData(series=series, rain=rain, daily=daily, quality=quality)


def normalized_observations(data: LoadedData) -> pd.DataFrame:
    """Return a source-independent long table for audit/export."""
    rows: list[pd.DataFrame] = []
    stations = {
        "sofar": "Hong Kong Observatory",
        "temperature": "Hong Kong Observatory",
        "humidity": "Hong Kong Observatory",
        "pressure": "Hong Kong Observatory",
        "solar": "King's Park",
    }
    metadata = {
        "event_time",
        "available_time",
        "availability_fallback",
        "availability_delay_min",
        "conflict",
    }
    for source, frame in data.series.items():
        value_columns = [column for column in frame.columns if column not in metadata]
        for variable in value_columns:
            part = frame[
                [
                    "event_time",
                    "available_time",
                    "availability_fallback",
                    "availability_delay_min",
                    "conflict",
                    variable,
                ]
            ].rename(columns={variable: "value"})
            part["source"] = source
            part["station"] = stations[source]
            part["variable"] = variable
            rows.append(part)
    if not data.rain.empty:
        rain = data.rain.copy()
        rain["source"] = "rain"
        rain["station"] = rain.apply(
            lambda row: f"grid:{row['latitude']:.3f},{row['longitude']:.3f}", axis=1
        )
        rain["variable"] = "rain_mm"
        rain = rain.rename(columns={"rain_mm": "value"})
        rows.append(
            rain[
                [
                    "event_time",
                    "available_time",
                    "availability_fallback",
                    "availability_delay_min",
                    "conflict",
                    "value",
                    "source",
                    "station",
                    "variable",
                    "forecast_end",
                ]
            ]
        )
    result = pd.concat(rows, ignore_index=True, sort=False)
    result["timezone"] = TIMEZONE
    return result.sort_values(["event_time", "source", "variable"]).reset_index(drop=True)
