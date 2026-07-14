"""Hong Kong Observatory rolling daily maximum-temperature forecasts."""

from .api import backtest, build_snapshots, predict, predict_with_verification
from .modeling import PredictionRecord, TemperatureModel

__all__ = [
    "PredictionRecord",
    "TemperatureModel",
    "backtest",
    "build_snapshots",
    "predict",
    "predict_with_verification",
]

__version__ = "0.1.0"
