"""US stocks and ETFs (Massive day files: every US ticker; 1m only for the configured universe).

Daily bars come from the split + dividend adjusted view (lake/daily_adj, built by
lab.data.corpactions_dl) when the symbol is covered there: open/high/low/close/volume are the
BACKWARD-adjusted values (returns across splits and ex-dates are correct; past price LEVELS
embed later actions), and raw_open/raw_close/adj_factor are kept alongside. Symbols not covered
fall back to raw (unadjusted) daily bars; every returned frame says which in
`df.attrs["adjusted"]`. 1-minute bars are always raw: intraday horizons are unaffected except
across a split or ex-dividend overnight (a multi-day 1m horizon spanning one is wrong).
"""
from __future__ import annotations

import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L

ADJ_DIR = config.LAKE / "daily_adj" / "asset_class=stocks"


def _has_adj() -> bool:
    return any(ADJ_DIR.glob("*.parquet"))


def _daily_adj(symbol, start=None, end=None) -> pd.DataFrame:
    if not _has_adj():
        return pd.DataFrame()
    df = L.con().execute(
        f"select date, adj_open as open, adj_high as high, adj_low as low, adj_close as close, "
        f"adj_volume as volume, open as raw_open, close as raw_close, adj_factor "
        f"from read_parquet('{(ADJ_DIR / '*.parquet').as_posix()}') where symbol = ?"
        f"{L._where(start, end, 'date')} order by date", [symbol]).df()
    return L._index(df, "date")


def _bars(symbol, start=None, end=None, freq="1d"):
    if freq == "1m":
        df = L.bars_1m("stocks", symbol, start, end)
        df.attrs["adjusted"] = False
        return df
    df = pd.DataFrame()
    try:
        df = _daily_adj(symbol, start, end)
    except Exception as e:                       # corrupt/partial adjusted files: fall back, say so
        print(f"stk: daily_adj unreadable for {symbol} ({e}); using raw daily bars")
    if len(df):
        df.attrs["adjusted"] = True
        return df
    df = L.daily("stocks", symbol, start, end)
    df.attrs["adjusted"] = False
    return df


def _cost(symbol, price, side_notional_usd=10_000):
    """Round trip: commission-free broker, but pay the spread and some impact. Liquid large
    caps ~6 bps round trip; low-priced names much more. With adjusted daily bars the price
    passed in can be below the traded price (old rows after splits/dividends), which can only
    raise the cost tier, i.e. err conservative."""
    if price < 5:
        return 0.0060
    if price < 20:
        return 0.0020
    return 0.0006 + min(side_notional_usd / 5e6, 0.002)


ADJUSTED = _has_adj()
register(Venue(
    prefix="stk", description="US stocks and ETFs: daily OHLCV for every US ticker (split+dividend adjusted when "
                              "daily_adj is built); 1m for the configured universe (unadjusted)",
    bars=_bars, assets=lambda: L.symbols("stocks"), cost=_cost, freqs=("1d", "1m"), hours="rth",
    notes=("daily bars: " + ("backward split+dividend adjusted from daily_adj where the symbol is covered (raw "
                             "fallback otherwise; see df.attrs['adjusted']); adjusted past price levels embed later "
                             "actions, so filter on raw_close" if ADJUSTED else
                             "NOT split/dividend adjusted (daily_adj not built: run corpactions_dl all); multi-day "
                             "returns across splits are wrong") +
          "; 1m bars are unadjusted (fine intraday, wrong across a split/ex-date overnight); delisted tickers only "
          "exist from the first download onward (survivorship); daily close = 16:00 ET."),
    extra={"adjusted": ADJUSTED}))
