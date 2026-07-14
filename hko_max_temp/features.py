from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .data import LoadedData, TIMEZONE

DEFAULT_CUTOFFS = ("1200", "1230", "1300", "1330")
WINDOWS_MIN = (10, 20, 30, 60)


def _snapshot_time(date: pd.Timestamp, cutoff: str) -> pd.Timestamp:
    if len(cutoff) != 4 or not cutoff.isdigit():
        raise ValueError(f"Cutoff must be HHMM, got {cutoff!r}")
    return date.normalize() + pd.Timedelta(hours=int(cutoff[:2]), minutes=int(cutoff[2:]))


def _group_by_date(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    if frame.empty:
        return {}
    dates = frame["event_time"].dt.normalize()
    return {date: group for date, group in frame.groupby(dates, sort=False)}


def _linear_slope_per_10m(times_ns: np.ndarray, values: np.ndarray) -> float:
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return np.nan
    valid_times = times_ns[valid]
    x = (valid_times - valid_times[0]) / (60.0 * 1_000_000_000.0)
    if np.ptp(x) == 0:
        return np.nan
    y = values[valid]
    return float(np.polyfit(x, y, 1)[0] * 10.0)


def _series_features(
    group: pd.DataFrame | None,
    snapshot: pd.Timestamp,
    value_columns: list[str],
    source: str,
) -> tuple[dict[str, float | bool | pd.Timestamp], pd.Timestamp | None, list[str]]:
    output: dict[str, float | bool | pd.Timestamp] = {}
    flags: list[str] = []
    if group is None:
        for column in value_columns:
            output[f"{column}_last"] = np.nan
        output[f"{source}_missing"] = True
        flags.append(f"missing_{source}")
        return output, None, flags

    event_ns = pd.DatetimeIndex(group["event_time"]).as_unit("ns").asi8
    snapshot_ns = snapshot.value
    end = int(np.searchsorted(event_ns, snapshot_ns, side="right"))
    if end == 0:
        for column in value_columns:
            output[f"{column}_last"] = np.nan
        output[f"{source}_missing"] = True
        flags.append(f"missing_{source}")
        return output, None, flags

    observed = group.iloc[:end]
    observed_ns = event_ns[:end]
    latest = observed.iloc[-1]
    output[f"{source}_missing"] = False
    output[f"{source}_age_min"] = float(
        (snapshot - latest["event_time"]).total_seconds() / 60.0
    )
    output[f"{source}_availability_delay_min"] = float(latest["availability_delay_min"])
    output[f"{source}_availability_fallback"] = bool(latest["availability_fallback"])
    output[f"{source}_conflict"] = bool(observed["conflict"].any())
    if output[f"{source}_availability_fallback"]:
        flags.append(f"fallback_availability_{source}")
    if output[f"{source}_conflict"]:
        flags.append(f"conflict_{source}")

    for column in value_columns:
        values = pd.to_numeric(observed[column], errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(values)
        finite_indices = np.flatnonzero(finite_mask)
        finite_values = values[finite_mask]
        if finite_indices.size:
            last_valid_index = int(finite_indices[-1])
            output[f"{column}_last"] = float(values[last_valid_index])
            output[f"{column}_age_min"] = float(
                (snapshot_ns - observed_ns[last_valid_index]) / (60.0 * 1_000_000_000.0)
            )
        else:
            output[f"{column}_last"] = np.nan
            output[f"{column}_age_min"] = np.nan
        output[f"{column}_mean"] = (
            float(np.mean(finite_values)) if finite_values.size else np.nan
        )
        output[f"{column}_max"] = (
            float(np.max(finite_values)) if finite_values.size else np.nan
        )
        output[f"{column}_min"] = (
            float(np.min(finite_values)) if finite_values.size else np.nan
        )
        for window in WINDOWS_MIN:
            start_ns = snapshot_ns - window * 60 * 1_000_000_000
            begin = int(np.searchsorted(observed_ns, start_ns, side="left"))
            recent_values = values[begin:]
            recent_ns = observed_ns[begin:]
            recent_valid = np.isfinite(recent_values)
            recent_values = recent_values[recent_valid]
            recent_ns = recent_ns[recent_valid]
            suffix = f"{window}m"
            if recent_values.size >= 2:
                output[f"{column}_delta_{suffix}"] = float(
                    recent_values[-1] - recent_values[0]
                )
                output[f"{column}_slope_per_10m_{suffix}"] = _linear_slope_per_10m(
                    recent_ns, recent_values
                )
                output[f"{column}_std_{suffix}"] = float(np.std(recent_values, ddof=0))
            else:
                output[f"{column}_delta_{suffix}"] = np.nan
                output[f"{column}_slope_per_10m_{suffix}"] = np.nan
                output[f"{column}_std_{suffix}"] = np.nan

    return output, latest["available_time"], flags


def _solar_integral(group: pd.DataFrame | None, snapshot: pd.Timestamp) -> tuple[float, float]:
    if group is None:
        return np.nan, np.nan
    start = snapshot.normalize() + pd.Timedelta(hours=12)
    event_ns = pd.DatetimeIndex(group["event_time"]).as_unit("ns").asi8
    begin = int(np.searchsorted(event_ns, start.value, side="left"))
    end = int(np.searchsorted(event_ns, snapshot.value, side="right"))
    recent_ns = event_ns[begin:end]
    values = pd.to_numeric(
        group["solar_total_wm2"].iloc[begin:end], errors="coerce"
    ).to_numpy(dtype=float)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        integral = np.nan
    else:
        seconds = (recent_ns[valid] - recent_ns[valid][0]) / 1_000_000_000.0
        integral = float(np.trapezoid(values[valid], seconds) / 3600.0)
    last_30_start = snapshot.value - 30 * 60 * 1_000_000_000
    last_30_begin = int(np.searchsorted(recent_ns, last_30_start, side="left"))
    last_30 = values[last_30_begin:]
    last_30 = last_30[np.isfinite(last_30)]
    if len(last_30) == 0:
        drop = np.nan
    else:
        last_value = float(last_30[-1])
        drop = float(last_value - np.max(last_30))
    return integral, drop


def _rain_features(
    group: pd.DataFrame | None, snapshot: pd.Timestamp
) -> tuple[dict[str, float | bool], pd.Timestamp | None, list[str]]:
    output: dict[str, float | bool] = {}
    if group is None:
        output["rain_missing"] = True
        return output, None, ["missing_rain"]
    available_issues = group[group["event_time"] <= snapshot]
    if available_issues.empty:
        output["rain_missing"] = True
        return output, None, ["missing_rain"]

    latest_issue = available_issues["event_time"].max()
    issue = available_issues[available_issues["event_time"] == latest_issue].copy()
    issue["horizon_min"] = (
        (issue["forecast_end"] - issue["event_time"]).dt.total_seconds() / 60.0
    ).round().astype(int)
    output["rain_missing"] = False
    output["rain_update_age_min"] = float((snapshot - latest_issue).total_seconds() / 60.0)
    output["rain_availability_delay_min"] = float(issue["availability_delay_min"].min())
    output["rain_availability_fallback"] = bool(issue["availability_fallback"].any())
    output["rain_conflict"] = bool(issue["conflict"].any())

    for horizon in (30, 60, 90, 120):
        values = issue.loc[issue["horizon_min"] == horizon, "rain_mm"]
        output[f"rain_h{horizon}_mean_mm"] = float(values.mean()) if not values.empty else np.nan
        output[f"rain_h{horizon}_max_mm"] = float(values.max()) if not values.empty else np.nan

    per_grid = issue.groupby(["latitude", "longitude"])["rain_mm"].sum()
    output["rain_2h_mean_grid_total_mm"] = float(per_grid.mean())
    output["rain_2h_max_grid_total_mm"] = float(per_grid.max())
    output["rain_peak_halfhour_mm"] = float(issue["rain_mm"].max())
    output["rain_grid_spread_mm"] = float(per_grid.max() - per_grid.min())
    output["rain_any_0_1mm"] = bool(output["rain_2h_max_grid_total_mm"] >= 0.1)
    output["rain_any_1mm"] = bool(output["rain_2h_max_grid_total_mm"] >= 1.0)
    horizon_max = issue.groupby("horizon_min")["rain_mm"].max().sort_index()
    for threshold in (0.1, 1.0):
        candidates = horizon_max[horizon_max >= threshold]
        label = str(threshold).replace(".", "_")
        output[f"rain_first_ge_{label}mm_min"] = (
            float(candidates.index.min()) if not candidates.empty else np.nan
        )

    flags: list[str] = []
    if output["rain_availability_fallback"]:
        flags.append("fallback_availability_rain")
    if output["rain_conflict"]:
        flags.append("conflict_rain")
    return output, issue["available_time"].min(), flags


def _daily_with_lags(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.sort_values("date").copy()
    error = frame["actual_max_c"] - frame["official_forecast_c"]
    frame["previous_actual_max_c"] = frame["actual_max_c"].shift(1)
    frame["official_error_lag1_c"] = error.shift(1)
    frame["official_error_rolling_7d_c"] = error.shift(1).rolling(7, min_periods=3).mean()
    frame["official_error_rolling_30d_c"] = error.shift(1).rolling(30, min_periods=10).mean()
    frame["actual_max_rolling_7d_c"] = (
        frame["actual_max_c"].shift(1).rolling(7, min_periods=3).mean()
    )
    return frame


def build_snapshot_table(
    data: LoadedData,
    cutoffs: Iterable[str] = DEFAULT_CUTOFFS,
) -> pd.DataFrame:
    """Build one leakage-safe feature row per date and observation cutoff."""
    cutoffs = tuple(cutoffs)
    daily = _daily_with_lags(data.daily)
    grouped = {name: _group_by_date(frame) for name, frame in data.series.items()}
    rain_grouped = _group_by_date(data.rain)
    specs = {
        "sofar": ["sofar_max_c", "sofar_min_c"],
        "temperature": ["temperature_c"],
        "humidity": ["relative_humidity_pct"],
        "solar": ["solar_total_wm2", "solar_direct_wm2", "solar_diffuse_wm2"],
        "pressure": ["sea_level_pressure_hpa"],
    }

    rows: list[dict] = []
    for daily_row in daily.itertuples(index=False):
        date = daily_row.date
        daily_values = daily_row._asdict()
        for cutoff in cutoffs:
            snapshot = _snapshot_time(date, cutoff)
            row: dict = {
                "date": date,
                "cutoff": cutoff,
                "snapshot_time": snapshot,
                "official_forecast_c": daily_values["official_forecast_c"],
                "actual_max_c": daily_values["actual_max_c"],
                "previous_actual_max_c": daily_values["previous_actual_max_c"],
                "official_error_lag1_c": daily_values["official_error_lag1_c"],
                "official_error_rolling_7d_c": daily_values[
                    "official_error_rolling_7d_c"
                ],
                "official_error_rolling_30d_c": daily_values[
                    "official_error_rolling_30d_c"
                ],
                "actual_max_rolling_7d_c": daily_values["actual_max_rolling_7d_c"],
                "day_of_year_sin": np.sin(2 * np.pi * date.dayofyear / 365.25),
                "day_of_year_cos": np.cos(2 * np.pi * date.dayofyear / 365.25),
                "month": date.month,
            }
            core_available: list[pd.Timestamp] = []
            flags: list[str] = []
            for source, value_columns in specs.items():
                features, available, source_flags = _series_features(
                    grouped[source].get(date), snapshot, value_columns, source
                )
                row.update(features)
                if available is not None:
                    core_available.append(available)
                flags.extend(source_flags)

            integral, radiation_drop = _solar_integral(grouped["solar"].get(date), snapshot)
            row["solar_total_integral_since_1200_whm2"] = integral
            row["solar_total_drop_from_30m_max_wm2"] = radiation_drop
            row["temperature_acceleration_20m_vs_60m"] = (
                row.get("temperature_c_slope_per_10m_20m", np.nan)
                - row.get("temperature_c_slope_per_10m_60m", np.nan)
            )

            temperature = row.get("temperature_c_last", np.nan)
            humidity = row.get("relative_humidity_pct_last", np.nan)
            if pd.notna(temperature) and pd.notna(humidity) and humidity > 0:
                rh = float(np.clip(humidity, 0.1, 100.0))
                gamma = np.log(rh / 100.0) + 17.625 * temperature / (243.04 + temperature)
                row["dew_point_c"] = 243.04 * gamma / (17.625 - gamma)
                saturation_kpa = 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))
                row["vapor_pressure_deficit_kpa"] = saturation_kpa * (1.0 - rh / 100.0)
            else:
                row["dew_point_c"] = np.nan
                row["vapor_pressure_deficit_kpa"] = np.nan

            rain_features, rain_available, rain_flags = _rain_features(
                rain_grouped.get(date), snapshot
            )
            row.update(rain_features)
            flags.extend(rain_flags)
            row["generated_at_core"] = (
                max([snapshot, *core_available]) if core_available else snapshot
            )
            all_available = core_available + ([rain_available] if rain_available is not None else [])
            row["generated_at_rain"] = (
                max([snapshot, *all_available]) if all_available else snapshot
            )
            row["official_gap_to_sofar_c"] = (
                row["official_forecast_c"] - row.get("sofar_max_c_last", np.nan)
            )
            row["temperature_gap_to_sofar_c"] = (
                row.get("sofar_max_c_last", np.nan) - row.get("temperature_c_last", np.nan)
            )
            row["remaining_warming_c"] = (
                row["actual_max_c"] - row.get("sofar_max_c_last", np.nan)
            )
            row["quality_flags"] = "|".join(sorted(set(flags)))
            rows.append(row)

    result = pd.DataFrame(rows).sort_values(["date", "cutoff"]).reset_index(drop=True)
    return result
