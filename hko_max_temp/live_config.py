from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
import tomllib


DEFAULT_SOURCE_URLS = {
    "temperature": "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_1min_temperature.csv",
    "humidity": "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_1min_humidity.csv",
    "pressure": "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_1min_pressure.csv",
    "solar": "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_1min_solar.csv",
    "sofar": "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_since_midnight_maxmin.csv",
    "rain": "https://data.weather.gov.hk/weatherAPI/hko_data/F3/Gridded_rainfall_nowcast.csv",
    "forecast": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=fnd&lang=en",
    "actual": "https://data.weather.gov.hk/weatherAPI/opendata/opendata.php",
}


@dataclass(frozen=True, slots=True)
class LiveConfig:
    source_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SOURCE_URLS))
    hko_station: str = "HK Observatory"
    solar_station: str = "King's Park"
    rain_grid_points: tuple[tuple[float, float], ...] = (
        (22.304, 114.163),
        (22.304, 114.182),
    )
    cutoffs: tuple[str, ...] = ("1200", "1230", "1300", "1330")
    collector_start: str = "1125"
    collector_end: str = "1355"
    poll_seconds: int = 120
    manual_poll_seconds: int = 60
    ready_delay_minutes: int = 15
    deadline_delay_minutes: int = 25
    core_max_age_minutes: int = 15
    rain_max_age_minutes: int = 20
    request_timeout_seconds: int = 20
    min_promotion_days: int = 90
    holdout_days: int = 30

    def with_overrides(self, **values: Any) -> "LiveConfig":
        return replace(self, **values)


def load_live_config(path: str | Path | None = None) -> LiveConfig:
    """Load optional TOML overrides while retaining safe project defaults."""
    config = LiveConfig()
    if path is None:
        candidate = Path("live_config.toml")
        if not candidate.exists():
            return config
        path = candidate
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    data = tomllib.loads(source.read_text(encoding="utf-8"))
    live = data.get("live", {})
    sources = dict(config.source_urls)
    sources.update(data.get("sources", {}))
    grid = data.get("rain_grid", {}).get("points")
    rain_points = (
        tuple((float(item[0]), float(item[1])) for item in grid)
        if grid is not None
        else config.rain_grid_points
    )
    allowed = {
        "collector_start",
        "collector_end",
        "poll_seconds",
        "manual_poll_seconds",
        "ready_delay_minutes",
        "deadline_delay_minutes",
        "core_max_age_minutes",
        "rain_max_age_minutes",
        "request_timeout_seconds",
        "min_promotion_days",
        "holdout_days",
    }
    overrides = {key: value for key, value in live.items() if key in allowed}
    return config.with_overrides(
        source_urls=sources,
        rain_grid_points=rain_points,
        **overrides,
    )
