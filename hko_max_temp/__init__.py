"""Hong Kong Observatory rolling daily maximum-temperature forecasts."""

from .api import backtest, build_snapshots, predict, predict_with_verification
from .modeling import PredictionRecord, TemperatureModel
from .live import build_live_snapshot, run_live_prediction, select_live_cutoff

__all__ = [
    "PredictionRecord",
    "TemperatureModel",
    "backtest",
    "build_snapshots",
    "predict",
    "predict_with_verification",
    "build_live_snapshot",
    "run_live_prediction",
    "select_live_cutoff",
]

__version__ = "0.2.0"
