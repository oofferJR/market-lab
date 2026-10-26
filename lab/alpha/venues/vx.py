"""Cboe VIX futures as a continuous daily series (F1/F2/F3 settles from vx_curve).
Symbols: F1, F2, F3 (by expiry order), VX30 (constant-maturity 30-day, not directly tradable)."""
import pandas as pd

from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L

COL = {"F1": "f1", "F2": "f2", "F3": "f3", "VX30": "vx_30d"}


def _bars(symbol, start=None, end=None, freq="1d"):
    if not L.has("vx_curve") or symbol not in COL:
        return pd.DataFrame()
    c = COL[symbol]
    df = L.con().execute(f"select date, {c} as close, roll from vx_curve where {c} is not null"
                         f"{L._where(start, end, 'date')} order by date").df()
    if df.empty:
        return df
    # settle-to-settle series; on roll days the change mixes two contracts, so mark and neutralise it
    df["open"] = df["close"].shift()
    df.loc[df["roll"].fillna(False).astype(bool), "open"] = df["close"]
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    return L._index(df.drop(columns="roll"), "date")


def _cost(symbol, price, side_notional_usd=10_000):
    """1 tick (0.05) slippage round trip + ~$2.50 commission/fees on a $1,000-multiplier contract."""
    return (0.05 + 2.5 / 1000) / price


register(Venue(
    prefix="vx", description="Cboe VIX futures continuous settles: F1, F2, F3 and 30-day constant maturity VX30",
    bars=_bars, assets=lambda: list(COL) if L.has("vx_curve") else [], cost=_cost, freqs=("1d",), hours="rth",
    notes="settlement-to-settlement daily series (open = prior settle), so 1d horizons are close-to-close; "
          "roll days neutralised; VX30 is an index, not a contract."))
