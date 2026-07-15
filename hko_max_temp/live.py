from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .api import predict
from .data import LoadedData, TIMEZONE
from .features import build_snapshot_table
from .live_config import LiveConfig, load_live_config
from .live_sources import HttpFetcher, ParsedLiveData, fetch_live_responses, parse_live_responses
from .live_storage import LiveStore


SOURCE_STARTS = {
    "temperature": "1130",
    "humidity": "1200",
    "pressure": "1200",
    "solar": "1200",
    "sofar": "1200",
    "rain": "1145",
}
CRITICAL_SOURCES = ("sofar", "temperature")


@dataclass(slots=True)
class LiveSnapshot:
    row: pd.Series
    training_eligible: bool
    critical_errors: list[str]


def hk_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TIMEZONE)


def cutoff_timestamp(date: pd.Timestamp, cutoff: str) -> pd.Timestamp:
    cutoff = str(cutoff).zfill(4)
    return date.normalize() + pd.Timedelta(
        hours=int(cutoff[:2]), minutes=int(cutoff[2:])
    )


def select_live_cutoff(started_at: pd.Timestamp, cutoffs: tuple[str, ...] = ("1200", "1230", "1300", "1330")) -> str:
    """Select nearest cutoff; exact midpoint ties go to the later cutoff."""
    timestamp = pd.Timestamp(started_at)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)
    first = cutoff_timestamp(timestamp, cutoffs[0])
    last = cutoff_timestamp(timestamp, cutoffs[-1])
    if timestamp < first or timestamp > last:
        raise ValueError("Live prediction can only be started from 12:00 through 13:30 Hong Kong time")
    candidates = [(abs((cutoff_timestamp(timestamp, item) - timestamp).total_seconds()), index, item) for index, item in enumerate(cutoffs)]
    minimum = min(distance for distance, _, _ in candidates)
    tied = [item for distance, _, item in candidates if distance == minimum]
    return tied[-1]


def collect_once(
    store: LiveStore,
    config: LiveConfig,
    *,
    fetched_at: pd.Timestamp | None = None,
    fetcher: HttpFetcher | None = None,
    include_actual: bool = False,
) -> ParsedLiveData:
    fetched_at = fetched_at or hk_now()
    fetcher = fetcher or HttpFetcher(config.request_timeout_seconds)
    responses = fetch_live_responses(
        config, fetcher, fetched_at, include_actual=include_actual
    )
    raw_ids: dict[str, int] = {}
    for response in responses:
        raw_ids[response.source] = store.record_response(response)
    parsed = parse_live_responses(responses, config)
    store.store_parsed(parsed, raw_ids)
    return parsed


def _empty_series(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=["event_time", "available_time", "availability_fallback", "availability_delay_min", "conflict", *columns])


def _complete_rain_issues(rain: pd.DataFrame, config: LiveConfig) -> pd.DataFrame:
    if rain.empty:
        return rain
    output: list[pd.DataFrame] = []
    expected_points = {
        (round(latitude, 3), round(longitude, 3)) for latitude, longitude in config.rain_grid_points
    }
    for _, issue in rain.groupby("event_time", sort=False):
        issue = issue.copy()
        horizons = set(
            ((issue["forecast_end"] - issue["event_time"]).dt.total_seconds() / 60.0)
            .round()
            .astype(int)
        )
        points = {
            (round(float(row.latitude), 3), round(float(row.longitude), 3))
            for row in issue.itertuples()
        }
        counts = issue.groupby(["forecast_end", "latitude", "longitude"]).size()
        if {30, 60, 90, 120}.issubset(horizons) and expected_points.issubset(points) and len(counts) >= 8:
            output.append(issue)
    if not output:
        return rain.iloc[0:0].copy()
    return pd.concat(output, ignore_index=True).sort_values(["event_time", "forecast_end"])


def build_live_snapshot(
    store: LiveStore,
    date: pd.Timestamp,
    cutoff: str,
    *,
    mode: str,
    started_at: pd.Timestamp | None,
    config: LiveConfig,
    source_errors: dict[str, str] | None = None,
) -> LiveSnapshot:
    date = pd.Timestamp(date)
    if date.tzinfo is None:
        date = date.tz_localize(TIMEZONE)
    else:
        date = date.tz_convert(TIMEZONE)
    snapshot_time = cutoff_timestamp(date, cutoff)
    available_since = started_at if mode == "click_only" else None
    observations = store.load_observations(
        date, snapshot_time, available_since=available_since
    )

    columns = {
        "sofar": ["sofar_max_c", "sofar_min_c"],
        "temperature": ["temperature_c"],
        "humidity": ["relative_humidity_pct"],
        "pressure": ["sea_level_pressure_hpa"],
        "solar": ["solar_total_wm2", "solar_direct_wm2", "solar_diffuse_wm2"],
    }
    series: dict[str, pd.DataFrame] = {}
    coverage_flags: list[str] = []
    for source, value_columns in columns.items():
        frame = observations.get(source, _empty_series(value_columns)).copy()
        source_start = cutoff_timestamp(date, SOURCE_STARTS[source])
        if not frame.empty:
            frame = frame[frame["event_time"] >= source_start].copy()
        series[source] = frame
        if mode == "full_collector":
            if frame.empty or frame["event_time"].min() > source_start + pd.Timedelta(minutes=15):
                coverage_flags.append(f"incomplete_history_{source}")

    rain = observations.get("rain", _empty_series(["forecast_end", "latitude", "longitude", "rain_mm"])).copy()
    if not rain.empty:
        rain = rain[rain["event_time"] >= cutoff_timestamp(date, SOURCE_STARTS["rain"])]
        rain = _complete_rain_issues(rain, config)
        if not rain.empty:
            latest_issue = rain["event_time"].max()
            if (snapshot_time - latest_issue).total_seconds() / 60.0 > config.rain_max_age_minutes:
                rain = rain.iloc[0:0].copy()

    daily = store.load_daily(date, days=45)
    safe_forecast = store.load_forecast_for_cutoff(date, snapshot_time)
    current_mask = daily["date"].dt.normalize() == date.normalize()
    daily.loc[current_mask, "official_forecast_c"] = (
        np.nan if safe_forecast is None else safe_forecast
    )
    # Truth is always absent when an immutable live snapshot is formed.
    daily.loc[current_mask, "actual_max_c"] = np.nan
    loaded = LoadedData(series=series, rain=rain, daily=daily, quality={})
    table = build_snapshot_table(loaded, [str(cutoff).zfill(4)])
    row = table[table["date"].dt.normalize() == date.normalize()].iloc[-1].copy()

    flags = [item for item in str(row.get("quality_flags", "")).split("|") if item]
    flags.append(f"live_mode_{mode}")
    flags.extend(coverage_flags)
    for source, error in (source_errors or {}).items():
        flags.append(f"fetch_error_{source}:{error[:80]}")

    critical: list[str] = []
    if pd.isna(row.get("official_forecast_c")):
        critical.append("missing_official_forecast")
    for source, value_column in (("sofar", "sofar_max_c_last"), ("temperature", "temperature_c_last")):
        if pd.isna(row.get(value_column)):
            critical.append(f"missing_{source}")
            continue
        age = row.get(f"{value_column[:-5]}_age_min")
        if pd.notna(age) and float(age) > config.core_max_age_minutes:
            critical.append(f"stale_{source}_{float(age):.0f}m")
    if bool(row.get("rain_missing", True)):
        flags.append("rain_core_fallback")
    flags.extend(critical)
    row["quality_flags"] = "|".join(sorted(set(flags)))
    training_eligible = (
        mode == "full_collector"
        and not critical
        and not coverage_flags
    )
    return LiveSnapshot(row=row, training_eligible=training_eligible, critical_errors=critical)


def cutoff_data_gaps(
    store: LiveStore,
    date: pd.Timestamp,
    cutoff: str,
    *,
    mode: str,
    started_at: pd.Timestamp | None,
) -> list[str]:
    """Return sources whose latest safe content has not reached the cutoff.

    Rain is deliberately not blocking: an incomplete rain issue uses the core
    model, as specified by the live fallback policy.
    """
    date = pd.Timestamp(date)
    if date.tzinfo is None:
        date = date.tz_localize(TIMEZONE)
    else:
        date = date.tz_convert(TIMEZONE)
    snapshot_time = cutoff_timestamp(date, cutoff)
    available_since = started_at if mode == "click_only" else None
    observations = store.load_observations(
        date,
        snapshot_time,
        available_since=available_since,
    )
    gaps: list[str] = []
    for source in ("temperature", "sofar", "humidity", "pressure", "solar"):
        frame = observations.get(source)
        if frame is None or frame.empty:
            gaps.append(source)
            continue
        latest = pd.to_datetime(frame["event_time"]).max()
        if latest < snapshot_time:
            gaps.append(source)
    if store.load_forecast_for_cutoff(date, snapshot_time) is None:
        gaps.append("forecast")
    return gaps


def _artifact_for_row(row: pd.Series, model_dir: Path) -> Path:
    manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
    cutoff = str(row["cutoff"]).zfill(4)
    item = manifest["cutoffs"][cutoff]
    use_rain = (
        item.get("active_variant") == "rain_augmented"
        and not bool(row.get("rain_missing", True))
        and "rain_candidate" in item
    )
    return model_dir / (item["rain_candidate"] if use_rain else item["core"])


def persist_prediction(
    store: LiveStore,
    live_snapshot: LiveSnapshot,
    *,
    run_id: str,
    mode: str,
    model_dir: str | Path,
    generated_at: pd.Timestamp,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    artifact = _artifact_for_row(live_snapshot.row, model_dir)
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    record = predict(live_snapshot.row, model_dir=model_dir).to_dict()
    record["live_mode"] = mode
    record["model_sha256"] = digest
    store.save_snapshot(
        run_id,
        mode,
        live_snapshot.row,
        generated_at,
        training_eligible=live_snapshot.training_eligible,
    )
    official = live_snapshot.row.get("official_forecast_c")
    store.save_prediction(
        run_id,
        mode,
        str(live_snapshot.row["cutoff"]),
        generated_at,
        None if pd.isna(official) else float(official),
        record,
        digest,
    )
    return record


def run_live_prediction(
    *,
    live_dir: str | Path = "outputs/live",
    model_dir: str | Path = "outputs/models",
    config: LiveConfig | None = None,
    config_path: str | Path | None = None,
    started_at: pd.Timestamp | None = None,
    fetcher: HttpFetcher | None = None,
    now_fn: Callable[[], pd.Timestamp] = hk_now,
    sleep_fn: Callable[[float], None] = time.sleep,
    wait: bool = True,
) -> dict[str, Any]:
    config = config or load_live_config(config_path)
    started_at = started_at or now_fn()
    started_at = pd.Timestamp(started_at)
    if started_at.tzinfo is None:
        started_at = started_at.tz_localize(TIMEZONE)
    else:
        started_at = started_at.tz_convert(TIMEZONE)
    cutoff = select_live_cutoff(started_at, config.cutoffs)
    target = cutoff_timestamp(started_at, cutoff)
    deadline = target + pd.Timedelta(minutes=config.deadline_delay_minutes)
    store = LiveStore(live_dir)
    run_id = store.create_run(started_at, cutoff, run_kind="manual")
    last_errors: dict[str, str] = {}
    try:
        first_collection = True
        while True:
            current = now_fn()
            parsed = collect_once(
                store,
                config,
                fetched_at=current,
                fetcher=fetcher,
                include_actual=first_collection,
            )
            first_collection = False
            last_errors = parsed.errors
            current = now_fn()
            data_gaps = cutoff_data_gaps(
                store,
                started_at,
                cutoff,
                mode="click_only",
                started_at=started_at,
            )
            data_ready = current >= target and not data_gaps
            if data_ready or not wait or current >= deadline:
                outputs: dict[str, Any] = {}
                messages: list[str] = []
                if data_gaps:
                    messages.append(
                        "cutoff data fallback: " + ",".join(data_gaps)
                    )
                for mode in ("full_collector", "click_only"):
                    snapshot = build_live_snapshot(
                        store,
                        started_at,
                        cutoff,
                        mode=mode,
                        started_at=started_at,
                        config=config,
                        source_errors=last_errors,
                    )
                    if snapshot.critical_errors:
                        messages.append(f"{mode}: {','.join(snapshot.critical_errors)}")
                        continue
                    if mode == "full_collector" and not snapshot.training_eligible:
                        messages.append("full_collector: scheduled history is incomplete")
                        continue
                    outputs[mode] = persist_prediction(
                        store,
                        snapshot,
                        run_id=run_id,
                        mode=mode,
                        model_dir=model_dir,
                        generated_at=current,
                    )
                if outputs:
                    store.update_run(run_id, "completed", "; ".join(messages), current)
                    return {
                        "run_id": run_id,
                        "started_at": started_at.isoformat(),
                        "target_cutoff": cutoff,
                        "status": "completed",
                        "predictions": outputs,
                        "notes": messages,
                    }
                if not wait or current >= deadline:
                    message = "; ".join(messages) or "No leakage-safe snapshot was available"
                    store.update_run(run_id, "failed", message, current)
                    return {
                        "run_id": run_id,
                        "started_at": started_at.isoformat(),
                        "target_cutoff": cutoff,
                        "status": "failed",
                        "error": message,
                    }
            elif data_gaps:
                store.update_run(
                    run_id,
                    "waiting",
                    "waiting for cutoff content: " + ",".join(data_gaps),
                )
            if current >= deadline:
                message = "Timed out waiting for fresh critical observations"
                store.update_run(run_id, "failed", message, current)
                return {"run_id": run_id, "target_cutoff": cutoff, "status": "failed", "error": message}
            sleep_seconds = min(
                config.manual_poll_seconds,
                max(1.0, (deadline - current).total_seconds()),
            )
            sleep_fn(float(sleep_seconds))
    except Exception as error:
        current = now_fn()
        store.update_run(run_id, "failed", f"{type(error).__name__}: {error}", current)
        raise


def run_collector(
    *,
    live_dir: str | Path = "outputs/live",
    model_dir: str | Path = "outputs/models",
    config: LiveConfig | None = None,
    config_path: str | Path | None = None,
    fetcher: HttpFetcher | None = None,
    now_fn: Callable[[], pd.Timestamp] = hk_now,
    sleep_fn: Callable[[float], None] = time.sleep,
    once: bool = False,
) -> dict[str, Any]:
    config = config or load_live_config(config_path)
    store = LiveStore(live_dir)
    generated: list[str] = []
    first_collection = True
    while True:
        current = now_fn()
        parsed = collect_once(
            store,
            config,
            fetched_at=current,
            fetcher=fetcher,
            include_actual=first_collection,
        )
        first_collection = False
        for cutoff in config.cutoffs:
            target = cutoff_timestamp(current, cutoff)
            deadline = target + pd.Timedelta(minutes=config.deadline_delay_minutes)
            if current < target:
                continue
            run_id = f"shadow-{current.strftime('%Y%m%d')}-{cutoff}"
            store.create_run(target, cutoff, run_kind="shadow", run_id=run_id)
            data_gaps = cutoff_data_gaps(
                store,
                current,
                cutoff,
                mode="full_collector",
                started_at=None,
            )
            if data_gaps:
                message = "waiting for cutoff content: " + ",".join(data_gaps)
                if current >= deadline:
                    store.update_run(run_id, "failed", message, current)
                else:
                    store.update_run(run_id, "waiting", message)
                continue
            snapshot = build_live_snapshot(
                store,
                current,
                cutoff,
                mode="full_collector",
                started_at=None,
                config=config,
                source_errors=parsed.errors,
            )
            if not snapshot.critical_errors and snapshot.training_eligible:
                persist_prediction(
                    store,
                    snapshot,
                    run_id=run_id,
                    mode="full_collector",
                    model_dir=model_dir,
                    generated_at=current,
                )
                store.update_run(run_id, "completed", "automatic shadow prediction", current)
                generated.append(cutoff)
            elif current >= deadline:
                message = ",".join(snapshot.critical_errors) or "incomplete scheduled history"
                store.update_run(run_id, "failed", message, current)
        if once:
            break
        end = cutoff_timestamp(current, config.collector_end)
        if current >= end:
            break
        sleep_fn(float(config.poll_seconds))
    return {"status": "completed", "generated_cutoffs": sorted(set(generated))}


def settle_live_date(
    date: str | pd.Timestamp | None = None,
    *,
    live_dir: str | Path = "outputs/live",
    config: LiveConfig | None = None,
    config_path: str | Path | None = None,
    fetcher: HttpFetcher | None = None,
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    config = config or load_live_config(config_path)
    now = now or hk_now()
    target = (now - pd.Timedelta(days=1)).normalize() if date is None else pd.Timestamp(date)
    if target.tzinfo is None:
        target = target.tz_localize(TIMEZONE)
    store = LiveStore(live_dir)
    parsed = collect_once(
        store,
        config,
        fetched_at=now,
        fetcher=fetcher,
        include_actual=True,
    )
    rows = store.predictions()
    actual_rows = rows[rows.get("forecast_date", pd.Series(dtype=str)) == target.date().isoformat()]
    if actual_rows.empty or actual_rows["actual_max_c"].isna().all():
        return {
            "date": target.date().isoformat(),
            "status": "pending_actual",
            "source_errors": parsed.errors,
        }
    return {
        "date": target.date().isoformat(),
        "status": "settled",
        "actual_max_c": float(actual_rows["actual_max_c"].dropna().iloc[0]),
        "predictions": int(len(actual_rows)),
        "mean_absolute_error_c": float(actual_rows["absolute_error_c"].mean()),
    }
