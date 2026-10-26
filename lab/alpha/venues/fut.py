"""CME futures (Databento 1-min, continuous front contract by volume)."""
from lab import config
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L

COMMISSION_RT_USD = 4.5        # per contract round trip, typical retail futures broker


def _bars(symbol, start=None, end=None, freq="1d"):
    return L.bars_1m("futures", symbol, start, end) if freq == "1m" else L.daily("futures", symbol, start, end)


def _cost(symbol, price, side_notional_usd=10_000):
    """1 tick of slippage round trip + commission, as a fraction of price."""
    _, tick, mult = config.INSTRUMENTS[symbol][:3] if symbol in config.INSTRUMENTS else (None, 0.25, 50.0)
    return (tick + COMMISSION_RT_USD / mult) / price


register(Venue(
    prefix="fut", description="CME futures: equity index, rates, FX, energy, metals, ags, CME bitcoin (1m all hours, daily = US session)",
    bars=_bars, assets=lambda: L.symbols("futures"), cost=_cost, freqs=("1m", "1d"), hours="cme",
    notes="continuous front contract by volume; returns across roll days include the contract spread "
          "(daily table has a roll flag). 1m covers ~23h; daily bars are the US session only."))
