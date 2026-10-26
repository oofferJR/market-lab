"""Non-tradable index series (vol indexes, put/call, sentiment, commodity positioning, crypto
implied vol) as point-in-time daily 'bars', each placed on the date it became AVAILABLE.

Symbols (what exists depends on which connectors have run):
  Cboe (cboe_dl):       VIX VIX1D VIX9D VIX3M VIX6M VIX1Y VVIX SKEW VXN RVX OVX GVZ COR1M DSPX ... (OHLC)
  put/call (cboe_dl):   PC_TOTAL PC_EQUITY PC_INDEX PC_ETP PC_VIX PC_SPX (Cboe-exchange ratio)
  sentiment:            AAII_BULLISH AAII_BEARISH AAII_BULL_BEAR NAAIM_MEAN FINRA_DEBIT CNN_FG ...
  CFTC (cot_full_dl):   COT_<SYM>_MM / _PROD / _SWAP (disaggregated net % OI) and _MMZ / _PRODZ / _SWAPZ
                        (3y z), COT_<SYM>_NONCOMM / _COMM (+Z) from the legacy report; SYM in CL NG GC ...
  Deribit (deribit_dl): DVOL_BTC DVOL_ETH (daily 30-day implied vol index)
"""
from __future__ import annotations

import re

import pandas as pd

from lab import config
from lab.alpha.venues import Venue, register
from lab.alpha.venues import _lake as L

SRC = {  # view name (lead adds it to lake.VIEWS) -> parquet path used until then
    "cboe_indices": config.MACRO / "cboe_indices.parquet",
    "putcall": config.MACRO / "putcall.parquet",
    "sentiment": config.MACRO / "sentiment.parquet",
    "cot_disagg": config.MACRO / "cot_disagg.parquet",
    "cot_legacy": config.MACRO / "cot_legacy.parquet",
    "deribit_dvol": config.LAKE / "deribit" / "dvol.parquet",
}
COT_FIELDS = {"MM": ("cot_disagg", "mm_net_pct_oi"), "MMZ": ("cot_disagg", "mm_z3y"),
              "PROD": ("cot_disagg", "prod_net_pct_oi"), "PRODZ": ("cot_disagg", "prod_z3y"),
              "SWAP": ("cot_disagg", "swap_net_pct_oi"), "SWAPZ": ("cot_disagg", "swap_z3y"),
              "NONCOMM": ("cot_legacy", "noncomm_net_pct_oi"), "NONCOMMZ": ("cot_legacy", "noncomm_z3y"),
              "COMM": ("cot_legacy", "comm_net_pct_oi"), "COMMZ": ("cot_legacy", "comm_z3y")}


def _src(name: str) -> str | None:
    try:
        if L.has(name):
            return name
    except Exception:
        pass
    p = SRC[name]
    return f"read_parquet('{p.as_posix()}')" if p.exists() else None


def _query(name: str, select: str, where: str, params: list, start, end, period: str = "date") -> pd.DataFrame:
    src = _src(name)
    if src is None:
        return pd.DataFrame()
    return L.con().execute(f"select available as ts, {period} as period, {select} from {src} where {where} "
                           f"and available is not null{L._where(start, end, 'available')} order by available, period",
                           params).df()


def _bars(symbol, start=None, end=None, freq="1d"):
    s = symbol.upper()
    if s.startswith("PC_"):
        df = _query("putcall", "pc_ratio as close", "product = ?", [s[3:].lower()], start, end)
    elif s.startswith("DVOL_"):
        df = _query("deribit_dvol", "open, high, low, close", "currency = ? and resolution = '1d'", [s[5:]],
                    start, end, period="ts")
    elif (m := re.fullmatch(r"COT_([A-Z0-9]+)_([A-Z]+)", s)) and m.group(2) in COT_FIELDS:
        view, col = COT_FIELDS[m.group(2)]
        df = _query(view, f"{col} as close", "symbol = ?", [m.group(1)], start, end)
    elif re.match(r"(AAII|NAAIM|FINRA|CNN)_", s):
        df = _query("sentiment", "value as close", "series = ?", [s.lower()], start, end)
    else:
        df = _query("cboe_indices", "open, high, low, close", "series = ?", [s], start, end)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["close"])
    df = df.drop(columns="period")
    df = df.groupby("ts", as_index=False).last()        # several periods released the same day: keep the latest
    for c in ("open", "high", "low"):
        if c not in df.columns:
            df[c] = df["close"]
    return L._index(df[["ts", "open", "high", "low", "close"]], "ts")


def _distinct(name: str, sql: str) -> list[str]:
    src = _src(name)
    if src is None:
        return []
    try:
        return [r[0] for r in L.con().execute(sql.format(src=src)).fetchall()]
    except Exception:
        return []


def _assets():
    out = _distinct("cboe_indices", "select distinct series from {src} order by 1")
    out += ["PC_" + p.upper() for p in _distinct("putcall", "select distinct product from {src} order by 1")]
    out += [s.upper() for s in _distinct("sentiment", "select distinct series from {src} order by 1")]
    for view, fields in (("cot_disagg", ["MM", "MMZ", "PROD", "PRODZ", "SWAP", "SWAPZ"]),
                         ("cot_legacy", ["NONCOMM", "NONCOMMZ", "COMM", "COMMZ"])):
        for sym in _distinct(view, "select distinct symbol from {src} order by 1"):
            out += [f"COT_{sym}_{f}" for f in fields]
    out += ["DVOL_" + c for c in _distinct("deribit_dvol", "select distinct currency from {src} where resolution = '1d' order by 1")]
    return out


register(Venue(
    prefix="idx",
    description="non-tradable indexes on their AVAILABLE date: Cboe vol/skew/correlation (VIX9D, VIX1D, VVIX, SKEW, "
                "COR1M...), put/call ratios (PC_*), AAII/NAAIM/FINRA margin/CNN fear-greed sentiment, CFTC commodity "
                "positioning (COT_<SYM>_MM...), Deribit DVOL",
    bars=_bars, assets=_assets, cost=lambda *a, **k: float("nan"), freqs=("1d",), hours="rth",
    notes="not tradable (cost NaN): conditioning/regime inputs only. Bars sit on the available date (daily Cboe values "
          "= next business day; AAII = Friday after the Thursday report; NAAIM = after the Thursday upload; COT = "
          "Monday after the Friday release; FINRA ~23rd of the next month). NAAIM is public only to 2026-08-19; CNN "
          "fear-greed has ~1 year of history; put/call is Cboe-exchange volume only.",
    extra={"tradable": False}))
