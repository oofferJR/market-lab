"""Alpaca PAPER trading via REST (stocks/ETFs and spot crypto). Never live money.

Keys: ALPACA_API_KEY_ID + ALPACA_API_SECRET_KEY (free paper account at app.alpaca.markets;
`python scripts/set_keys.py`). Missing -> SystemExit (callers treat it as "skipped").

The trading base URL is hardcoded to https://paper-api.alpaca.markets and every request goes
through broker.assert_paper_url, so passing api.alpaca.markets (live) or any other host raises
LiveTradingRefused. Market data comes from data.alpaca.markets (read-only).
The HTTP layer is injectable (`http=` anything with .request(method, url, **kw)) for tests.
"""
from __future__ import annotations

import os

import pandas as pd

from lab import config
from lab.live.broker import DATA_HOSTS, Broker, LiveTradingRefused, OrderRequest, assert_paper_url  # noqa: F401

PAPER_URL = "https://paper-api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"
TIMEOUT = 15


class AlpacaError(RuntimeError):
    pass


def _ts(x) -> pd.Timestamp | None:
    if x is None or x == "":
        return None
    t = pd.Timestamp(x)
    t = t.tz_localize("UTC") if t.tz is None else t
    return t.tz_convert(config.TZ)


def is_crypto(symbol: str) -> bool:
    return "/" in symbol or symbol.upper().endswith(("USD", "USDT", "USDC")) and len(symbol) > 5


class AlpacaPaper(Broker):
    name = "alpaca_paper"

    def __init__(self, key_id: str | None = None, secret: str | None = None, base_url: str = PAPER_URL,
                 http=None, feed: str = "iex"):
        self.base = assert_paper_url(base_url)               # raises for anything but paper
        self.data_base = assert_paper_url(DATA_URL, frozenset(DATA_HOSTS))
        key_id = key_id or os.environ.get("ALPACA_API_KEY_ID")
        secret = secret or os.environ.get("ALPACA_API_SECRET_KEY")
        if not key_id or not secret:
            raise SystemExit("ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY not set (free paper keys: "
                             "app.alpaca.markets -> paper account -> API keys; python scripts/set_keys.py)")
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}
        if http is None:
            import requests
            http = requests.Session()
        self.http = http
        self.feed = feed

    # ---------------------------------------------------------------- transport
    def _req(self, method: str, path: str, data_api: bool = False, **kw):
        base = self.data_base if data_api else self.base
        url = base + path
        if not data_api:
            assert_paper_url(url.split("/v2")[0])            # belt and braces on every trading call
        r = self.http.request(method, url, headers=self._headers, timeout=TIMEOUT, **kw)
        code = getattr(r, "status_code", 200)
        if code == 204:
            return None
        if code >= 400:
            raise AlpacaError(f"{method} {path} -> HTTP {code}: {getattr(r, 'text', '')[:300]}")
        return r.json()

    # ---------------------------------------------------------------- account / orders
    def account(self) -> dict:
        a = self._req("GET", "/v2/account")
        return a

    def place(self, order: OrderRequest) -> dict:
        body = {"symbol": order.symbol, "qty": str(order.qty), "side": order.side, "type": order.type,
                "time_in_force": ("gtc" if is_crypto(order.symbol) and order.tif == "day" else order.tif),
                "client_order_id": order.client_order_id}
        if order.limit_price is not None:
            body["limit_price"] = str(order.limit_price)
        if order.stop_price is not None:
            body["stop_price"] = str(order.stop_price)
        o = self._req("POST", "/v2/orders", json=body)
        return self._order_row(o)

    def order(self, order_id: str) -> dict:
        return self._order_row(self._req("GET", f"/v2/orders/{order_id}"))

    def cancel(self, order_id: str) -> bool:
        self._req("DELETE", f"/v2/orders/{order_id}")
        return True

    def close_position(self, symbol: str) -> dict:
        return self._order_row(self._req("DELETE", f"/v2/positions/{symbol.replace('/', '')}"))

    @staticmethod
    def _order_row(o: dict | None) -> dict:
        if not o:
            return {}
        f = lambda k: float(o[k]) if o.get(k) not in (None, "") else None  # noqa: E731
        return {"id": o.get("id"), "client_order_id": o.get("client_order_id"), "symbol": o.get("symbol"),
                "side": o.get("side"), "type": o.get("type") or o.get("order_type"), "qty": f("qty"),
                "status": o.get("status"), "submitted_at": _ts(o.get("submitted_at")),
                "filled_at": _ts(o.get("filled_at")), "filled_qty": f("filled_qty"),
                "filled_avg_price": f("filled_avg_price"), "limit_price": f("limit_price"), "stop_price": f("stop_price")}

    def positions(self) -> pd.DataFrame:
        rows = self._req("GET", "/v2/positions") or []
        return pd.DataFrame([{"symbol": p["symbol"], "qty": abs(float(p["qty"])) * (-1 if p.get("side") == "short" or float(p["qty"]) < 0 else 1),
                              "avg_price": float(p["avg_entry_price"]), "market_value": float(p.get("market_value") or 0)}
                             for p in rows], columns=["symbol", "qty", "avg_price", "market_value"])

    def fills(self, since=None) -> pd.DataFrame:
        params = {"direction": "asc", "page_size": 100}
        if since is not None:
            params["after"] = pd.Timestamp(since).tz_convert("UTC").isoformat() if pd.Timestamp(since).tz else pd.Timestamp(since).isoformat()
        rows = self._req("GET", "/v2/account/activities/FILL", params=params) or []
        return pd.DataFrame([{"fill_id": a.get("id"), "order_id": a.get("order_id"), "symbol": a.get("symbol"),
                              "side": a.get("side"), "qty": float(a["qty"]), "price": float(a["price"]),
                              "ts": _ts(a.get("transaction_time")), "partial": a.get("type") == "partial_fill"}
                             for a in rows], columns=["fill_id", "order_id", "symbol", "side", "qty", "price", "ts", "partial"])

    # ---------------------------------------------------------------- market data (read-only)
    def bars(self, symbol: str, start=None, end=None, timeframe: str = "1Min", limit: int = 1000) -> pd.DataFrame:
        """1-min bars indexed by bar open (NY), columns open/high/low/close/volume."""
        params = {"timeframe": timeframe, "limit": limit}
        if start is not None:
            params["start"] = pd.Timestamp(start).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        if end is not None:
            params["end"] = pd.Timestamp(end).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        if is_crypto(symbol):
            sym = symbol if "/" in symbol else symbol[:-3] + "/USD"
            js = self._req("GET", "/v1beta3/crypto/us/bars", data_api=True, params={**params, "symbols": sym})
            raw = (js.get("bars") or {}).get(sym, [])
        else:
            js = self._req("GET", f"/v2/stocks/{symbol}/bars", data_api=True, params={**params, "feed": self.feed})
            raw = js.get("bars") or []
        if not raw:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(raw)
        idx = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).tz_convert(config.TZ)
        out = pd.DataFrame({"open": df["o"].astype(float).to_numpy(), "high": df["h"].astype(float).to_numpy(),
                            "low": df["l"].astype(float).to_numpy(), "close": df["c"].astype(float).to_numpy(),
                            "volume": df["v"].astype(float).to_numpy()}, index=idx.rename("ts"))
        return out[~out.index.duplicated(keep="last")].sort_index()

    def quote(self, symbol: str) -> dict:
        """Latest bid/ask/mid (stocks: /v2/stocks/{s}/quotes/latest; crypto: v1beta3 latest quotes)."""
        if is_crypto(symbol):
            sym = symbol if "/" in symbol else symbol[:-3] + "/USD"
            q = (self._req("GET", "/v1beta3/crypto/us/latest/quotes", data_api=True, params={"symbols": sym}).get("quotes") or {}).get(sym, {})
        else:
            q = self._req("GET", f"/v2/stocks/{symbol}/quotes/latest", data_api=True, params={"feed": self.feed}).get("quote", {})
        bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
        mid = (bid + ask) / 2 if bid and ask else (bid or ask or None)
        return {"bid": bid or None, "ask": ask or None, "mid": mid, "ts": _ts(q.get("t"))}
