from __future__ import annotations

import pandas as pd

from hko_max_temp.cli import PROJECT_ROOT, _prediction_row, _resolve_config_path, main
from hko_max_temp.data import TIMEZONE


def test_prediction_row_accepts_non_zero_padded_date():
    snapshots = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-07-14", "2025-07-15"]).tz_localize(TIMEZONE),
            "cutoff": ["1300", "1300"],
            "value": [1, 2],
        }
    )
    row = _prediction_row(snapshots, "2025-7-14", "1300")
    assert row["value"] == 1


def test_default_live_config_resolves_from_project_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert _resolve_config_path("live_config.toml") == (PROJECT_ROOT / "live_config.toml").resolve()


def test_dashboard_is_started_without_streamlit_first_run_prompt(monkeypatch, tmp_path):
    captured = {}

    def fake_call(command):
        captured["command"] = command
        return 0

    monkeypatch.setattr("hko_max_temp.cli.subprocess.call", fake_call)
    result = main(
        [
            "dashboard",
            "--live-dir",
            str(tmp_path / "live"),
            "--model-dir",
            str(tmp_path / "models"),
        ]
    )

    assert result == 0
    command = captured["command"]
    assert command[command.index("--server.headless") + 1] == "true"
    assert command[command.index("--browser.gatherUsageStats") + 1] == "false"
    assert command[command.index("--config") + 1] == str(
        (PROJECT_ROOT / "live_config.toml").resolve()
    )
