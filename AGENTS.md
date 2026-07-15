# Repository Guidelines

## Project Structure & Module Organization

`hko_max_temp/` is the Python package. Offline ingestion and feature generation live in `data.py` and `features.py`; model training/backtesting are in `modeling.py` and `backtesting.py`; live API collection, SQLite storage, prediction orchestration, and the Streamlit UI are in the `live*.py` modules and `dashboard.py`. CLI commands are defined in `cli.py`.

Tests are under `tests/` and mirror package responsibilities (`test_features.py`, `test_live.py`, etc.). Windows task helpers are in `scripts/`. Historical source folders such as `nowtemp_selected/` and `rainfcselect/`, plus generated models and reports under `outputs/`, are intentionally Git-ignored.

## Build, Test, and Development Commands

Use the Conda `lcc` environment for all Python work:

```powershell
conda run -n lcc python -m pip install -e D:\findata
conda run -n lcc python -m pytest
conda run -n lcc python -m hko_max_temp build --data-root D:\findata --output-dir outputs
conda run -n lcc python -m hko_max_temp backtest --snapshots outputs\snapshots.csv.gz
conda run -n lcc python -m hko_max_temp train --snapshots outputs\snapshots.csv.gz
conda run --no-capture-output -n lcc python -m hko_max_temp dashboard
```

Run `python -m hko_max_temp --help` for all prediction and live-paper-trading commands.

## Coding Style & Naming Conventions

Use Python 3.11+, four-space indentation, type hints, and `from __future__ import annotations`. Follow existing PEP 8 conventions: `snake_case` for functions/modules, `PascalCase` for classes, and uppercase constants. Keep data transformations explicit and pandas operations vectorized where practical. No formatter or linter is currently enforced; match surrounding code and avoid unrelated rewrites.

## Testing Guidelines

Pytest configuration is in `pyproject.toml`. Name files `test_*.py` and tests `test_<behavior>`. Add regression tests for parsers, cutoff selection, leakage boundaries, fallbacks, and SQLite idempotency. Network tests must use fixed fixtures or fake fetchers by default. Before submitting, run the full suite in `lcc`.

## Commit & Pull Request Guidelines

History uses short, outcome-focused commit subjects, often in Chinese (for example, `数据到位就预测`). Keep each commit scoped to one behavior. Pull requests should explain the user-visible change, data-leakage implications, tests run, and any model/artifact compatibility impact. Include screenshots for dashboard changes; never commit raw API responses, SQLite databases, generated models, credentials, or large weather datasets.

## Data Integrity & Live-System Safety

Treat CSV content time as `event_time`; filenames are not authoritative. Never use observations after a snapshot cutoff or write settled actual temperatures back into immutable prediction inputs. Preserve `predict` compatibility, rain-to-core fallback, and the lower bound `predicted_max >= current_sofar_max`. Live features do not connect to trading or funding accounts.
