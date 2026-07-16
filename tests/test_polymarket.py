from __future__ import annotations

import pandas as pd

from hko_max_temp.data import TIMEZONE
from hko_max_temp.polymarket import (
    event_slug_for_date,
    fetch_hong_kong_order_books,
    fetch_hong_kong_settlement,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeHttp:
    def __init__(self):
        self.posted = None

    def get(self, url, **kwargs):
        markets = [
            {
                "id": "m1",
                "groupItemTitle": "28°C",
                "groupItemThreshold": "4",
                "endDateIso": "2026-07-15",
                "enableOrderBook": True,
                "outcomes": '["Yes", "No"]',
                "clobTokenIds": '["yes-28", "no-28"]',
            },
            {
                "id": "m2",
                "groupItemTitle": "27°C",
                "groupItemThreshold": "3",
                "endDateIso": "2026-07-15",
                "enableOrderBook": True,
                "outcomes": '["Yes", "No"]',
                "clobTokenIds": '["yes-27", "no-27"]',
            },
        ]
        return FakeResponse(
            {
                "events": [
                    {
                        "id": "tomorrow",
                        "title": "Highest temperature in Hong Kong on July 16?",
                        "slug": "hk-july-16",
                        "active": True,
                        "closed": False,
                        "markets": [{**market, "endDateIso": "2026-07-16"} for market in markets],
                    },
                    {
                        "id": "today",
                        "title": "Highest temperature in Hong Kong on July 15?",
                        "slug": "hk-july-15",
                        "active": True,
                        "closed": False,
                        "markets": markets,
                    },
                ]
            }
        )

    def post(self, url, *, json, **kwargs):
        self.posted = json
        return FakeResponse(
            [
                {
                    "asset_id": "yes-27",
                    "timestamp": "1784127416000",
                    "bids": [{"price": "0.10"}, {"price": "0.30"}],
                    "asks": [{"price": "0.80"}, {"price": "0.40"}],
                },
                {
                    "asset_id": "yes-28",
                    "timestamp": "1784127417000",
                    "bids": [],
                    "asks": [{"price": "0.99"}],
                },
            ]
        )


def test_fetches_today_event_and_best_yes_prices_from_batch_books():
    http = FakeHttp()
    snapshot = fetch_hong_kong_order_books(
        now=pd.Timestamp("2026-07-15 12:00", tz=TIMEZONE),
        http=http,
    )

    assert snapshot.event_id == "today"
    assert snapshot.market_date == "2026-07-15"
    assert http.posted == [{"token_id": "yes-27"}, {"token_id": "yes-28"}]
    assert snapshot.rows[0] == {
        "temperature_tier": "27°C",
        "best_bid_cents": 30.0,
        "best_ask_cents": 40.0,
    }
    assert snapshot.rows[1]["best_bid_cents"] is None
    assert snapshot.rows[1]["best_ask_cents"] == 99.0


class ExactDateHttp(FakeHttp):
    def __init__(self):
        super().__init__()
        self.requested_url = ""

    def get(self, url, **kwargs):
        self.requested_url = url
        search_payload = super().get(url, **kwargs).json()
        return FakeResponse(search_payload["events"][0])


def test_fetches_exact_event_for_selected_calendar_date():
    http = ExactDateHttp()
    snapshot = fetch_hong_kong_order_books(
        target_date="2026-07-16",
        http=http,
    )

    assert event_slug_for_date("2026-07-16") == (
        "highest-temperature-in-hong-kong-on-july-16-2026"
    )
    assert http.requested_url.endswith("highest-temperature-in-hong-kong-on-july-16-2026")
    assert snapshot.event_id == "tomorrow"
    assert snapshot.market_date == "2026-07-16"


class SettlementHttp:
    def get(self, url, **kwargs):
        return FakeResponse(
            {
                "id": "settled",
                "title": "Highest temperature in Hong Kong on July 14?",
                "slug": "highest-temperature-in-hong-kong-on-july-14-2026",
                "closed": True,
                "markets": [
                    {
                        "groupItemTitle": "27°C",
                        "endDateIso": "2026-07-14",
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["0", "1"]',
                        "closed": True,
                        "umaResolutionStatus": "resolved",
                    },
                    {
                        "groupItemTitle": "28°C",
                        "endDateIso": "2026-07-14",
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["1", "0"]',
                        "closed": True,
                        "umaResolutionStatus": "resolved",
                    },
                ],
            }
        )


def test_settlement_requires_closed_resolved_unique_yes_winner():
    settlement = fetch_hong_kong_settlement("2026-07-14", http=SettlementHttp())
    assert settlement.resolved
    assert settlement.winning_tier == "28°C"
