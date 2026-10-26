"""Crypto spot on Binance (1-min archive) and its derived daily bars (day = 16:00-16:00 New York)."""
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L


def _bars(symbol, start=None, end=None, freq="1d"):
    return L.bars_1m("crypto", symbol, start, end) if freq == "1m" else L.daily("crypto", symbol, start, end)


def _cost(symbol, price, side_notional_usd=10_000):
    """Binance spot taker 0.10% each way + ~2 bps spread/slippage each way on majors."""
    return 2 * (0.0010 + 0.0002)


register(Venue(
    prefix="cry", description="crypto spot (Binance): BTC, ETH, SOL, BNB, XRP... 1m bars and daily bars closing 16:00 New York",
    bars=_bars, assets=lambda: L.symbols("crypto"), cost=_cost, freqs=("1m", "1d"), hours="24/7",
    notes="exchange-specific prices; the monthly archive lags up to ~5 weeks unless daily files are fetched."))
