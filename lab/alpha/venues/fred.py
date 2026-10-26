"""FRED macro and cross-asset series as point-in-time 'bars' (not tradable; for conditioning).
Each value is placed on the date it became AVAILABLE, so a signal can never see it early."""
import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L


def _bars(symbol, start=None, end=None, freq="1d"):
    if not L.has("fred"):
        return pd.DataFrame()
    cols = [r[0] for r in L.con().execute("describe fred").fetchall()]
    val = "coalesce(value_first, value)" if "value_first" in cols else "value"
    df = L.con().execute(f"""select available as ts, {val} as close from fred
                             where series = ? and available is not null{L._where(start, end, 'available')}
                             order by available, date""", [symbol]).df()
    if df.empty:
        return df
    df = df.groupby("ts", as_index=False).last()              # several periods released the same day: keep the latest
    df["open"] = df["high"] = df["low"] = df["close"]
    return L._index(df, "ts")


def _assets():
    if not L.has("fred"):
        return []
    return [r[0] for r in L.con().execute("select distinct series from fred order by 1").fetchall()]


register(Venue(
    prefix="fred", description="FRED macro/cross-asset series (yields, curve, dollar, credit spreads, VIX, jobs, inflation...) on their AVAILABLE date",
    bars=_bars, assets=_assets, cost=lambda *a, **k: float("nan"), freqs=("1d",), hours="rth",
    notes="not tradable (cost is NaN): use for conditioning and regimes. First-release values when the "
          "connector stored them (value_first), else latest revised values.", extra={"tradable": False}))
