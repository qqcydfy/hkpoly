from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import TIMEZONE
from .live_sources import ParsedLiveData, RemoteResponse


def _json_default(value: Any):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot JSON encode {type(value).__name__}")


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)


def _measurement_payload(row: dict[str, Any]) -> str:
    ignored = {
        "available_time",
        "availability_delay_min",
        "availability_fallback",
        "conflict",
    }
    return json_dumps({key: value for key, value in row.items() if key not in ignored})


def _ts(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)
    return timestamp.isoformat()


class LiveStore:
    def __init__(self, live_dir: str | Path = "outputs/live"):
        self.root = Path(live_dir)
        self.raw_dir = self.root / "raw"
        self.db_path = self.root / "live.sqlite3"
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS raw_fetches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    url TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    status_code INTEGER,
                    ok INTEGER NOT NULL,
                    sha256 TEXT,
                    content_bytes INTEGER NOT NULL,
                    headers_json TEXT NOT NULL,
                    raw_path TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_raw_source_time
                    ON raw_fetches(source, fetched_at DESC);

                CREATE TABLE IF NOT EXISTS observations (
                    obs_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    available_time TEXT NOT NULL,
                    last_seen_time TEXT NOT NULL,
                    forecast_end TEXT NOT NULL DEFAULT '',
                    latitude REAL,
                    longitude REAL,
                    row_json TEXT NOT NULL,
                    conflict INTEGER NOT NULL DEFAULT 0,
                    raw_fetch_id INTEGER,
                    FOREIGN KEY(raw_fetch_id) REFERENCES raw_fetches(id)
                );
                CREATE INDEX IF NOT EXISTS idx_obs_source_event
                    ON observations(source, event_time);

                CREATE TABLE IF NOT EXISTS forecasts (
                    forecast_key TEXT PRIMARY KEY,
                    forecast_date TEXT NOT NULL,
                    update_time TEXT NOT NULL,
                    available_time TEXT NOT NULL,
                    official_forecast_c REAL NOT NULL,
                    raw_fetch_id INTEGER,
                    FOREIGN KEY(raw_fetch_id) REFERENCES raw_fetches(id)
                );
                CREATE INDEX IF NOT EXISTS idx_forecast_date_update
                    ON forecasts(forecast_date, update_time);

                CREATE TABLE IF NOT EXISTS actuals (
                    actual_date TEXT PRIMARY KEY,
                    actual_max_c REAL NOT NULL,
                    available_time TEXT NOT NULL,
                    raw_fetch_id INTEGER,
                    FOREIGN KEY(raw_fetch_id) REFERENCES raw_fetches(id)
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    run_date TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    target_cutoff TEXT NOT NULL,
                    run_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_runs_date ON runs(run_date, started_at DESC);

                CREATE TABLE IF NOT EXISTS snapshots (
                    run_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    cutoff TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    feature_hash TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    quality_flags TEXT NOT NULL,
                    training_eligible INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(run_id, mode),
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    run_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    cutoff TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    current_max_c REAL NOT NULL,
                    official_forecast_c REAL,
                    point_c REAL NOT NULL,
                    p10_c REAL NOT NULL,
                    p50_c REAL NOT NULL,
                    p90_c REAL NOT NULL,
                    model_variant TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    prediction_json TEXT NOT NULL,
                    PRIMARY KEY(run_id, mode),
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_date
                    ON predictions(forecast_date, cutoff, generated_at);
                """
            )
            observation_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(observations)")
            }
            if "last_seen_time" not in observation_columns:
                connection.execute("ALTER TABLE observations ADD COLUMN last_seen_time TEXT")
                connection.execute(
                    "UPDATE observations SET last_seen_time=available_time WHERE last_seen_time IS NULL"
                )

    def record_response(self, response: RemoteResponse) -> int:
        raw_path: str | None = None
        if response.content:
            day_dir = self.raw_dir / response.fetched_at.strftime("%Y%m%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            destination = day_dir / f"{response.source}_{response.sha256[:16]}.bin.gz"
            if not destination.exists():
                with gzip.open(destination, "wb") as handle:
                    handle.write(response.content)
            raw_path = str(destination.relative_to(self.root))
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO raw_fetches(
                    source, url, fetched_at, status_code, ok, sha256,
                    content_bytes, headers_json, raw_path, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.source,
                    response.url,
                    _ts(response.fetched_at),
                    response.status_code,
                    int(response.error is None),
                    response.sha256 if response.content else None,
                    len(response.content),
                    json_dumps(response.headers),
                    raw_path,
                    response.error,
                ),
            )
            return int(cursor.lastrowid)

    def store_parsed(
        self,
        parsed: ParsedLiveData,
        raw_ids: dict[str, int] | None = None,
    ) -> None:
        raw_ids = raw_ids or {}
        with self.connect() as connection:
            for source, frame in parsed.observations.items():
                for row in frame.to_dict(orient="records"):
                    event = _ts(row["event_time"])
                    forecast_end = "" if pd.isna(row.get("forecast_end")) else _ts(row["forecast_end"])
                    latitude = row.get("latitude")
                    longitude = row.get("longitude")
                    key_text = "|".join(
                        [source, event, forecast_end, str(latitude or ""), str(longitude or "")]
                    )
                    obs_key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
                    row_json = json_dumps(row)
                    existing = connection.execute(
                        "SELECT row_json, available_time FROM observations WHERE obs_key=?",
                        (obs_key,),
                    ).fetchone()
                    if existing is None:
                        connection.execute(
                            """
                            INSERT INTO observations(
                                obs_key, source, event_time, available_time, last_seen_time, forecast_end,
                                latitude, longitude, row_json, conflict, raw_fetch_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                            """,
                            (
                                obs_key,
                                source,
                                event,
                                _ts(row["available_time"]),
                                _ts(row["available_time"]),
                                forecast_end,
                                None if pd.isna(latitude) else float(latitude),
                                None if pd.isna(longitude) else float(longitude),
                                row_json,
                                raw_ids.get(source),
                            ),
                        )
                    else:
                        seen = _ts(row["available_time"])
                        connection.execute(
                            """
                            UPDATE observations
                            SET last_seen_time=CASE
                                WHEN last_seen_time IS NULL OR last_seen_time < ? THEN ?
                                ELSE last_seen_time END
                            WHERE obs_key=?
                            """,
                            (seen, seen, obs_key),
                        )
                        existing_row = json.loads(existing["row_json"])
                        if _measurement_payload(existing_row) != _measurement_payload(row):
                            connection.execute(
                                "UPDATE observations SET conflict=1 WHERE obs_key=?", (obs_key,)
                            )
            for item in parsed.forecasts:
                key_text = f"{_ts(item['date'])}|{_ts(item['update_time'])}|{item['official_forecast_c']}"
                key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
                connection.execute(
                    """
                    INSERT OR IGNORE INTO forecasts(
                        forecast_key, forecast_date, update_time, available_time,
                        official_forecast_c, raw_fetch_id
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        pd.Timestamp(item["date"]).date().isoformat(),
                        _ts(item["update_time"]),
                        _ts(item["available_time"]),
                        float(item["official_forecast_c"]),
                        raw_ids.get("forecast"),
                    ),
                )
            for item in parsed.actuals:
                connection.execute(
                    """
                    INSERT INTO actuals(actual_date, actual_max_c, available_time, raw_fetch_id)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(actual_date) DO UPDATE SET
                        actual_max_c=excluded.actual_max_c,
                        available_time=excluded.available_time,
                        raw_fetch_id=excluded.raw_fetch_id
                    """,
                    (
                        pd.Timestamp(item["date"]).date().isoformat(),
                        float(item["actual_max_c"]),
                        _ts(item["available_time"]),
                        raw_ids.get("actual"),
                    ),
                )

    def create_run(
        self,
        started_at: pd.Timestamp,
        cutoff: str,
        *,
        run_kind: str = "manual",
        run_id: str | None = None,
    ) -> str:
        run_id = run_id or uuid.uuid4().hex
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO runs(
                    run_id, run_date, started_at, target_cutoff, run_kind, status
                ) VALUES (?, ?, ?, ?, ?, 'waiting')
                """,
                (
                    run_id,
                    started_at.date().isoformat(),
                    _ts(started_at),
                    str(cutoff).zfill(4),
                    run_kind,
                ),
            )
        return run_id

    def update_run(
        self,
        run_id: str,
        status: str,
        message: str | None = None,
        finished_at: pd.Timestamp | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE runs SET status=?, message=?, finished_at=? WHERE run_id=?",
                (status, message, _ts(finished_at) if finished_at is not None else None, run_id),
            )

    def save_snapshot(
        self,
        run_id: str,
        mode: str,
        row: pd.Series,
        created_at: pd.Timestamp,
        *,
        training_eligible: bool,
    ) -> str:
        values = row.to_dict()
        payload = json_dumps(values)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO snapshots(
                    run_id, mode, cutoff, created_at, feature_hash, features_json,
                    quality_flags, training_eligible
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    mode,
                    str(row["cutoff"]).zfill(4),
                    _ts(created_at),
                    digest,
                    payload,
                    str(row.get("quality_flags", "")),
                    int(training_eligible),
                ),
            )
        return digest

    def save_prediction(
        self,
        run_id: str,
        mode: str,
        cutoff: str,
        generated_at: pd.Timestamp,
        official_forecast_c: float | None,
        record: dict[str, Any],
        model_sha256: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO predictions(
                    run_id, mode, forecast_date, cutoff, generated_at,
                    current_max_c, official_forecast_c, point_c, p10_c, p50_c, p90_c,
                    model_variant, model_version, model_sha256, prediction_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    mode,
                    record["forecast_date"],
                    str(cutoff).zfill(4),
                    _ts(generated_at),
                    float(record["current_max_c"]),
                    official_forecast_c,
                    float(record["point_c"]),
                    float(record["p10_c"]),
                    float(record["p50_c"]),
                    float(record["p90_c"]),
                    record["model_variant"],
                    record["model_version"],
                    model_sha256,
                    json_dumps(record),
                ),
            )

    def load_observations(
        self,
        date: pd.Timestamp,
        cutoff_time: pd.Timestamp,
        *,
        available_since: pd.Timestamp | None = None,
    ) -> dict[str, pd.DataFrame]:
        start = date.normalize()
        parameters: list[Any] = [_ts(start), _ts(cutoff_time)]
        where = "event_time >= ? AND event_time <= ?"
        if available_since is not None:
            where += " AND last_seen_time >= ?"
            parameters.append(_ts(available_since))
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT source, row_json, conflict, last_seen_time FROM observations WHERE {where} ORDER BY event_time",
                parameters,
            ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in rows:
            item = json.loads(record["row_json"])
            item["conflict"] = bool(record["conflict"] or item.get("conflict", False))
            if available_since is not None:
                item["available_time"] = record["last_seen_time"]
            for column in ("event_time", "available_time", "forecast_end"):
                if item.get(column):
                    item[column] = pd.Timestamp(item[column])
            grouped.setdefault(record["source"], []).append(item)
        return {
            source: pd.DataFrame(items).sort_values("event_time").reset_index(drop=True)
            for source, items in grouped.items()
        }

    def load_daily(self, date: pd.Timestamp, days: int = 45) -> pd.DataFrame:
        start_date = (date.normalize() - pd.Timedelta(days=days)).date().isoformat()
        end_date = date.date().isoformat()
        with self.connect() as connection:
            actual_rows = connection.execute(
                "SELECT actual_date, actual_max_c FROM actuals WHERE actual_date BETWEEN ? AND ?",
                (start_date, end_date),
            ).fetchall()
            forecast_rows = connection.execute(
                """
                SELECT forecast_date, official_forecast_c, update_time
                FROM forecasts WHERE forecast_date BETWEEN ? AND ?
                ORDER BY forecast_date, update_time
                """,
                (start_date, end_date),
            ).fetchall()
        actual = {row["actual_date"]: float(row["actual_max_c"]) for row in actual_rows}
        forecast: dict[str, tuple[pd.Timestamp, float]] = {}
        for row in forecast_rows:
            forecast_date = pd.Timestamp(row["forecast_date"], tz=TIMEZONE)
            update_time = pd.Timestamp(row["update_time"])
            if update_time.tzinfo is None:
                update_time = update_time.tz_localize(TIMEZONE)
            else:
                update_time = update_time.tz_convert(TIMEZONE)
            if update_time > forecast_date + pd.Timedelta(hours=14):
                continue
            previous = forecast.get(row["forecast_date"])
            if previous is None or update_time >= previous[0]:
                forecast[row["forecast_date"]] = (
                    update_time,
                    float(row["official_forecast_c"]),
                )
        dates = pd.date_range(start_date, end_date, freq="D", tz=TIMEZONE)
        return pd.DataFrame(
            {
                "date": dates,
                "actual_max_c": [actual.get(item.date().isoformat(), np.nan) for item in dates],
                "official_forecast_c": [
                    forecast.get(item.date().isoformat(), (item, np.nan))[1] for item in dates
                ],
            }
        )

    def load_forecast_for_cutoff(
        self, date: pd.Timestamp, cutoff_time: pd.Timestamp
    ) -> float | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT official_forecast_c FROM forecasts
                WHERE forecast_date=? AND update_time>=? AND update_time<=?
                ORDER BY update_time DESC, available_time ASC LIMIT 1
                """,
                (date.date().isoformat(), _ts(date.normalize()), _ts(cutoff_time)),
            ).fetchone()
        return None if row is None else float(row[0])

    def health(self) -> pd.DataFrame:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT r.source, r.fetched_at, r.ok, r.status_code, r.error,
                       (SELECT MAX(o.event_time) FROM observations o WHERE o.source=r.source) event_time
                FROM raw_fetches r
                JOIN (
                    SELECT source, MAX(id) id FROM raw_fetches GROUP BY source
                ) latest ON latest.id=r.id
                ORDER BY r.source
                """
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def predictions(self, limit: int | None = None) -> pd.DataFrame:
        sql = """
            SELECT p.*, r.run_kind, r.started_at, r.status,
                   a.actual_max_c,
                   CASE WHEN a.actual_max_c IS NULL THEN NULL ELSE p.point_c-a.actual_max_c END signed_error_c,
                   CASE WHEN a.actual_max_c IS NULL THEN NULL ELSE ABS(p.point_c-a.actual_max_c) END absolute_error_c,
                   CASE WHEN a.actual_max_c IS NULL OR p.official_forecast_c IS NULL THEN NULL
                        ELSE ABS(p.official_forecast_c-a.actual_max_c)-ABS(p.point_c-a.actual_max_c) END improvement_c
            FROM predictions p
            JOIN runs r ON r.run_id=p.run_id
            LEFT JOIN actuals a ON a.actual_date=p.forecast_date
            ORDER BY p.generated_at DESC
        """
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self.connect() as connection:
            rows = connection.execute(sql).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def runs(self, limit: int = 20) -> pd.DataFrame:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def eligible_snapshot_rows(self) -> pd.DataFrame:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT s.features_json, p.forecast_date, p.cutoff, a.actual_max_c
                FROM snapshots s
                JOIN predictions p ON p.run_id=s.run_id AND p.mode=s.mode
                JOIN actuals a ON a.actual_date=p.forecast_date
                WHERE s.mode='full_collector' AND s.training_eligible=1
                ORDER BY p.forecast_date, p.cutoff
                """
            ).fetchall()
        output: list[dict[str, Any]] = []
        for record in rows:
            item = json.loads(record["features_json"])
            item["actual_max_c"] = float(record["actual_max_c"])
            item["remaining_warming_c"] = item["actual_max_c"] - item["sofar_max_c_last"]
            output.append(item)
        return pd.DataFrame(output)
