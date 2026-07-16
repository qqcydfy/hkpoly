from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any
import json

import pandas as pd
import requests

from .data import TIMEZONE


GAMMA_SEARCH_URL = "https://gamma-api.polymarket.com/public-search"
GAMMA_EVENT_BY_SLUG_URL = "https://gamma-api.polymarket.com/events/slug/{slug}"
CLOB_BOOKS_URL = "https://clob.polymarket.com/books"
POLYMARKET_EVENT_URL = "https://polymarket.com/zh/event/{slug}"
SEARCH_TEXT = "Hong Kong highest temperature"


@dataclass(frozen=True, slots=True)
class PolymarketOrderBooks:
    event_id: str
    event_title: str
    event_slug: str
    market_date: str
    event_url: str
    fetched_at: pd.Timestamp
    book_time: pd.Timestamp | None
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class PolymarketSettlement:
    event_id: str
    event_title: str
    event_slug: str
    market_date: str
    event_url: str
    resolved: bool
    winning_tier: str | None
    fetched_at: pd.Timestamp


def _json_array(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return parsed
    raise ValueError("Expected a JSON array")


def _market_date(event: dict[str, Any]) -> pd.Timestamp | None:
    markets = event.get("markets") or []
    for market in markets:
        value = market.get("endDateIso")
        if value:
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.notna(parsed):
                return pd.Timestamp(parsed).normalize()
    value = event.get("endDate")
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).tz_convert(TIMEZONE).tz_localize(None).normalize()


def event_slug_for_date(value: date | str | pd.Timestamp) -> str:
    target = pd.Timestamp(value)
    if target.tzinfo is not None:
        target = target.tz_convert(TIMEZONE).tz_localize(None)
    month = target.strftime("%B").lower()
    return f"highest-temperature-in-hong-kong-on-{month}-{target.day}-{target.year}"


def _event_for_date(
    target_date: date | str | pd.Timestamp,
    *,
    http: Any,
    headers: dict[str, str],
    timeout_seconds: int,
) -> tuple[dict[str, Any], pd.Timestamp]:
    requested = pd.Timestamp(target_date).normalize()
    slug = event_slug_for_date(requested)
    response = http.get(
        GAMMA_EVENT_BY_SLUG_URL.format(slug=slug),
        headers=headers,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    event = response.json()
    actual_date = _market_date(event)
    if actual_date is None or actual_date != requested:
        raise LookupError(f"Polymarket event did not match requested date {requested.date()}")
    return event, requested


def select_hong_kong_temperature_event(
    events: list[dict[str, Any]],
    *,
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    now = now or pd.Timestamp.now(tz=TIMEZONE)
    now = pd.Timestamp(now)
    if now.tzinfo is not None:
        today = now.tz_convert(TIMEZONE).tz_localize(None).normalize()
    else:
        today = now.normalize()
    candidates = [
        event
        for event in events
        if "highest temperature in hong kong" in str(event.get("title", "")).lower()
        and event.get("markets")
    ]
    if not candidates:
        raise LookupError("No active Hong Kong highest-temperature event was found")

    def rank(event: dict[str, Any]) -> tuple[int, int, int]:
        date = _market_date(event)
        if date is None:
            date_rank = (3, 0)
        else:
            days = int((date - today).days)
            if days == 0:
                date_rank = (0, 0)
            elif days > 0:
                date_rank = (1, days)
            else:
                date_rank = (2, abs(days))
        inactive = int(not bool(event.get("active", True)) or bool(event.get("closed", False)))
        return (*date_rank, inactive)

    return min(candidates, key=rank)


def _yes_token(market: dict[str, Any]) -> str:
    outcomes = [str(value).lower() for value in _json_array(market.get("outcomes", []))]
    tokens = [str(value) for value in _json_array(market.get("clobTokenIds", []))]
    if len(outcomes) != len(tokens) or "yes" not in outcomes:
        raise ValueError(f"Market {market.get('id')} has no unambiguous Yes token")
    return tokens[outcomes.index("yes")]


def _price_values(book: dict[str, Any], side: str) -> list[float]:
    values: list[float] = []
    for order in book.get(side, []):
        try:
            values.append(float(order["price"]))
        except (KeyError, TypeError, ValueError):
            continue
    return values


def fetch_hong_kong_order_books(
    *,
    target_date: date | str | pd.Timestamp | None = None,
    now: pd.Timestamp | None = None,
    http: Any = requests,
    timeout_seconds: int = 12,
) -> PolymarketOrderBooks:
    headers = {"User-Agent": "hko-max-temp-paper-dashboard/0.2"}
    if target_date is None:
        search = http.get(
            GAMMA_SEARCH_URL,
            params={
                "q": SEARCH_TEXT,
                "events_status": "active",
                "limit_per_type": 50,
                "search_profiles": "false",
            },
            headers=headers,
            timeout=timeout_seconds,
        )
        search.raise_for_status()
        event = select_hong_kong_temperature_event(search.json().get("events") or [], now=now)
    else:
        event, _ = _event_for_date(
            target_date,
            http=http,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )
    markets = sorted(
        [market for market in event.get("markets", []) if market.get("enableOrderBook", True)],
        key=lambda market: float(market.get("groupItemThreshold") or 0),
    )
    token_markets = [(_yes_token(market), market) for market in markets]
    books_response = http.post(
        CLOB_BOOKS_URL,
        json=[{"token_id": token} for token, _ in token_markets],
        headers={**headers, "Content-Type": "application/json"},
        timeout=timeout_seconds,
    )
    books_response.raise_for_status()
    books = books_response.json()
    if not isinstance(books, list):
        raise ValueError("Polymarket batch order-book response was not a list")
    by_token = {str(book.get("asset_id")): book for book in books}

    rows: list[dict[str, Any]] = []
    timestamps: list[int] = []
    for token, market in token_markets:
        book = by_token.get(token, {})
        bids = _price_values(book, "bids")
        asks = _price_values(book, "asks")
        timestamp = book.get("timestamp")
        try:
            timestamps.append(int(timestamp))
        except (TypeError, ValueError):
            pass
        rows.append(
            {
                "temperature_tier": market.get("groupItemTitle") or market.get("question"),
                "best_bid_cents": None if not bids else round(max(bids) * 100, 3),
                "best_ask_cents": None if not asks else round(min(asks) * 100, 3),
            }
        )

    event_date = _market_date(event)
    fetched_at = pd.Timestamp.now(tz=TIMEZONE)
    book_time = (
        pd.to_datetime(max(timestamps), unit="ms", utc=True).tz_convert(TIMEZONE)
        if timestamps
        else None
    )
    slug = str(event.get("slug", ""))
    return PolymarketOrderBooks(
        event_id=str(event.get("id", "")),
        event_title=str(event.get("title", "")),
        event_slug=slug,
        market_date="" if event_date is None else event_date.date().isoformat(),
        event_url=POLYMARKET_EVENT_URL.format(slug=slug),
        fetched_at=fetched_at,
        book_time=book_time,
        rows=tuple(rows),
    )


def fetch_hong_kong_settlement(
    target_date: date | str | pd.Timestamp,
    *,
    http: Any = requests,
    timeout_seconds: int = 12,
) -> PolymarketSettlement:
    headers = {"User-Agent": "hko-max-temp-paper-dashboard/0.2"}
    event, requested = _event_for_date(
        target_date,
        http=http,
        headers=headers,
        timeout_seconds=timeout_seconds,
    )
    winners: list[str] = []
    markets = event.get("markets") or []
    all_markets_resolved = bool(markets)
    for market in markets:
        outcomes = [str(value).lower() for value in _json_array(market.get("outcomes", []))]
        prices = [float(value) for value in _json_array(market.get("outcomePrices", []))]
        resolved = (
            bool(market.get("closed"))
            and str(market.get("umaResolutionStatus", "")).lower() == "resolved"
        )
        all_markets_resolved = all_markets_resolved and resolved
        if resolved and len(outcomes) == len(prices) and "yes" in outcomes:
            if prices[outcomes.index("yes")] >= 0.999:
                winners.append(str(market.get("groupItemTitle") or market.get("question")))
    fully_resolved = bool(event.get("closed")) and all_markets_resolved and len(winners) == 1
    slug = str(event.get("slug", ""))
    return PolymarketSettlement(
        event_id=str(event.get("id", "")),
        event_title=str(event.get("title", "")),
        event_slug=slug,
        market_date=requested.date().isoformat(),
        event_url=POLYMARKET_EVENT_URL.format(slug=slug),
        resolved=fully_resolved,
        winning_tier=winners[0] if fully_resolved else None,
        fetched_at=pd.Timestamp.now(tz=TIMEZONE),
    )
