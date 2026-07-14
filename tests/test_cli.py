from __future__ import annotations

import pandas as pd

from hko_max_temp.cli import _prediction_row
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
