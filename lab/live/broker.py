"""Broker-agnostic order interface (paper only).

    b = get_broker("sim")            # or "alpaca" (paper REST)
    ack = b.place(OrderRequest("SPY", "buy", 1))
    b.cancel(ack["id"]); b.positions(); b.fills()

Every implementation must be paper: `assert_paper_url` is the single gate for any HTTP base URL
and refuses anything that is not an allow-listed paper/sandbox host.
"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

import pandas as pd

# The ONLY hosts an order may ever be sent to. Data-only hosts are listed separately.
PAPER_TRADING_HOSTS = {"paper-api.alpaca.markets"}
DATA_HOSTS = {"data.alpaca.markets"}
DEMO_HOSTS = {"demo.tradovateapi.com"}          # Tradovate's demo (sim) environment; stub only


class LiveTradingRefused(RuntimeError):
    """Raised whenever code would talk to a non-paper trading endpoint."""


def assert_paper_url(url: str, allowed=frozenset(PAPER_TRADING_HOSTS)) -> str:
    u = urlparse(url)
    if u.scheme != "https" or (u.hostname or "").lower() not in allowed or u.port not in (None, 443) or u.username:
        raise LiveTradingRefused(f"refusing non-paper trading endpoint {url!r}; allowed: {sorted(allowed)}")
    return url.rstrip("/")


@dataclass
class OrderRequest:
    symbol: str
    side: str                       # "buy" | "sell"
    qty: float
    type: str = "market"            # market | limit | stop | stop_limit
    limit_price: float | None = None
    stop_price: float | None = None
    tif: str = "day"                # day | gtc | ioc
    client_order_id: str = field(default_factory=lambda: f"ml-{uuid.uuid4().hex[:20]}")
    signal_id: str | None = None

    def __post_init__(self):
        self.side = self.side.lower()
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be buy or sell")
        if self.type not in ("market", "limit", "stop", "stop_limit"):
            raise ValueError(f"unsupported order type {self.type}")
        if self.type in ("limit", "stop_limit") and self.limit_price is None:
            raise ValueError("limit orders need limit_price")
        if self.type in ("stop", "stop_limit") and self.stop_price is None:
            raise ValueError("stop orders need stop_price")
        if not self.qty or self.qty <= 0:
            raise ValueError("qty must be > 0")

    @property
    def sign(self) -> int:
        return 1 if self.side == "buy" else -1

    def to_dict(self) -> dict:
        return asdict(self)


class Broker(ABC):
    name = "abstract"
    paper = True

    @abstractmethod
    def place(self, order: OrderRequest) -> dict:
        """Submit; returns {"id", "client_order_id", "status", "submitted_at", ...}."""

    @abstractmethod
    def cancel(self, order_id: str) -> bool: ...

    @abstractmethod
    def positions(self) -> pd.DataFrame:
        """symbol, qty (signed), avg_price, market_value."""

    @abstractmethod
    def fills(self, since=None) -> pd.DataFrame:
        """order_id, client_order_id, symbol, side, qty, price, ts (NY)."""

    def order(self, order_id: str) -> dict:
        raise NotImplementedError


class TradovateBroker(Broker):
    """Interface stub. Futures prop firms route through Tradovate / Rithmic / NinjaTrader.
    TODO: OAuth (POST /auth/accesstokenrequest on demo.tradovateapi.com), /order/placeorder,
    /order/cancelorder, /position/list, /fill/list; demo host only, behind assert_paper_url
    with DEMO_HOSTS. No orders are implemented on purpose."""
    name = "tradovate"
    BASE = "https://demo.tradovateapi.com/v1"

    def __init__(self, *_, **__):
        assert_paper_url(self.BASE, frozenset(DEMO_HOSTS))

    def place(self, order):
        raise NotImplementedError("Tradovate is an interface stub (TODO); no orders are sent")

    def cancel(self, order_id):
        raise NotImplementedError("Tradovate is an interface stub (TODO)")

    def positions(self):
        raise NotImplementedError("Tradovate is an interface stub (TODO)")

    def fills(self, since=None):
        raise NotImplementedError("Tradovate is an interface stub (TODO)")


def get_broker(name: str, **kw) -> Broker:
    if name == "alpaca":
        from lab.live.alpaca import AlpacaPaper
        return AlpacaPaper(**kw)
    if name in ("sim", "paper", "local"):
        from lab.live.paper import SimBroker
        return SimBroker(**kw)
    if name == "tradovate":
        return TradovateBroker(**kw)
    raise ValueError(f"unknown broker {name!r} (alpaca | sim | tradovate)")
