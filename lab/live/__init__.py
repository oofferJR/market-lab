"""Forward testing on PAPER only: a broker-agnostic interface, an Alpaca paper REST client,
a local simulated broker (fills from lab.alpha.execution on recent bars), a Tradovate stub,
and a forward logger that compares realized vs modeled fills and backtest expectations.

Safety: this package never sends a live-money order. Trading endpoints are hardcoded to paper
hosts and any other base URL raises LiveTradingRefused (see broker.assert_paper_url).

Futures prop accounts (Tradeify, Lucid, Topstep, Apex, ...) trade through Tradovate, Rithmic or
NinjaTrader, not Alpaca; `broker.TradovateBroker` is an interface stub only (no orders, TODO).
"""
from lab.live.broker import Broker, LiveTradingRefused, OrderRequest, assert_paper_url, get_broker  # noqa: F401
