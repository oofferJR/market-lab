"""Prediction markets (Kalshi, Polymarket): implied probability of YES as a daily 'price'.
Symbol = "<venue>/<market id>", e.g. pm:kalshi/KXFED-25DEC-T4.50 or pm:polymarket/<id>.
Buying YES at p and selling at q returns q/p - 1, so the engine's log returns are the P&L of
holding YES; direction -1 approximates holding NO (exact only for small moves)."""
import numpy as np
import pandas as pd

from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L


def _bars(symbol, start=None, end=None, freq="1d"):
    if not L.has("predmkt_prices") or "/" not in symbol:
        return pd.DataFrame()
    venue, mid = symbol.split("/", 1)
    df = L.con().execute(f"""select date, last(prob order by ts) as close, sum(volume) as volume
                             from predmkt_prices where venue = ? and id = ? and prob > 0{L._where(start, end, 'date')}
                             group by date order by date""", [venue, mid]).df()
    if df.empty:
        return df
    df["open"] = df["close"].shift().fillna(df["close"])     # daily snapshot series: enter at the prior print
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    return L._index(df, "date")


def _cost(symbol, price, side_notional_usd=1_000):
    """Kalshi taker fee ~0.07*p*(1-p) per $1 contract each way, plus ~1-2 cent spread; as a
    fraction of the YES price. Polymarket: no fee on most markets but similar spreads."""
    p = min(max(float(price), 0.01), 0.99)
    fee = 0.07 * p * (1 - p) * 2 if symbol.startswith("kalshi/") else 0.0
    return (fee + 0.015) / p


def _assets():
    if not L.has("predmkt_markets"):
        return []
    return [f"{v}/{i}" for v, i in L.con().execute("select venue, id from predmkt_markets order by volume desc nulls last limit 5000").fetchall()]


register(Venue(
    prefix="pm", description="prediction markets (Kalshi, Polymarket): daily YES probability per market (Fed, CPI, elections, wars, tariffs, BTC...)",
    bars=_bars, assets=_assets, cost=_cost, freqs=("1d",), hours="24/7",
    notes="daily snapshots, not trade-by-trade; thin markets have stale prints; final_result is an outcome "
          "(usable only from final_available)."))
