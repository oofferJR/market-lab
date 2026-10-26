"""Shared DuckDB readers for venues backed by the standard lake tables.

Bars read here go through the disk cache (lab.alpha.cache): one DuckDB query per symbol the
first time, then a pickle load until a source parquet changes. `prefetch_daily` reads the
daily bars of MANY symbols in ONE query (multi-asset studies: 500 stocks = 1 scan, not 500).
"""
from __future__ import annotations

import duckdb
import pandas as pd

from lab import config, lake

_con = None


def con() -> duckdb.DuckDBPyConnection:
    global _con
    if _con is None:
        _con = lake.connect()
    return _con


def reset():
    global _con, _VIEWS
    _con = None
    _VIEWS = None
    _PRE.clear()


_PRE: dict[tuple[str, str], pd.DataFrame] = {}      # prefetched daily frames, consumed by daily()


def _where(start, end, col):
    w = []
    if start is not None:
        w.append(f"{col} >= '{pd.Timestamp(start):%Y-%m-%d}'")
    if end is not None:
        w.append(f"{col} < '{pd.Timestamp(end):%Y-%m-%d}'")
    return (" and " + " and ".join(w)) if w else ""


_VIEWS: set | None = None


def has(view: str) -> bool:
    global _VIEWS
    if _VIEWS is None:                     # views are created once per connection
        _VIEWS = set(lake.available_views(con()))
    return view in _VIEWS


def _cached(view: str, asset_class: str, symbol: str, start, end, query):
    """Disk-cached bars keyed by the (path, mtime, size) of every source parquet."""
    from lab.alpha import cache
    if not cache.enabled():
        return query()
    key = (view, asset_class, symbol, _where(start, end, "t"))
    fp = cache.fingerprint(cache.lake_files(view, asset_class, symbol if view == "bars_1m" else None))
    df = cache.load("bars", key, fp)
    if df is None:
        df = query()
        if len(df):
            cache.save("bars", key, fp, df)
    return df


def bars_1m(asset_class: str, symbol: str, start=None, end=None) -> pd.DataFrame:
    if not has("bars_1m"):
        return pd.DataFrame()

    def q():
        df = con().execute(
            f"select ts, open, high, low, close, volume from bars_1m where asset_class = ? and symbol = ?"
            f"{_where(start, end, 'ts')} order by ts", [asset_class, symbol]).df()
        return _index(df, "ts")
    return _cached("bars_1m", asset_class, symbol, start, end, q)


def daily(asset_class: str, symbol: str, start=None, end=None) -> pd.DataFrame:
    if start is None and end is None and (asset_class, symbol) in _PRE:
        return _PRE.pop((asset_class, symbol))
    if not has("daily"):
        return pd.DataFrame()

    def q():
        df = con().execute(
            f"select date, open, high, low, close, volume from daily where asset_class = ? and symbol = ?"
            f"{_where(start, end, 'date')} order by date", [asset_class, symbol]).df()
        return _index(df, "date")
    return _cached("daily", asset_class, symbol, start, end, q)


def prefetch_daily(asset_class: str, symbols) -> int:
    """Read the full daily bars of many symbols in ONE query (instead of one scan per symbol)
    and park them for the next `daily(asset_class, symbol)` call; symbols already in the disk
    cache are skipped. Each frame is identical to what `daily()` returns on its own."""
    from lab.alpha import cache
    syms = [s for s in dict.fromkeys(symbols) if (asset_class, s) not in _PRE]
    if not syms or not has("daily"):
        return 0
    fp = cache.fingerprint(cache.lake_files("daily", asset_class)) if cache.enabled() else None
    if fp is not None:
        missing = []
        for s in syms:
            hit = cache.load("bars", ("daily", asset_class, s, ""), fp)
            if hit is None:
                missing.append(s)
            else:
                _PRE[(asset_class, s)] = hit
        syms = missing
    if len(syms) < 2:
        return 0
    df = con().execute(
        "select symbol, date, open, high, low, close, volume from daily where asset_class = ? "
        "and symbol in (select unnest(?::varchar[])) order by symbol, date", [asset_class, syms]).df()
    n = 0
    for sym, part in df.groupby("symbol", sort=False):
        part = part.drop(columns="symbol").reset_index(drop=True)
        for c in part.columns:      # one symbol alone has no NULLs -> DuckDB hands back plain int64/bool
            if isinstance(part[c].dtype, pd.api.extensions.ExtensionDtype) and part[c].dtype.kind in "iub" \
                    and not part[c].isna().any():
                part[c] = part[c].to_numpy(dtype=part[c].dtype.numpy_dtype)
        out = _index(part, "date")
        if fp is not None and len(out):
            cache.save("bars", ("daily", asset_class, sym, ""), fp, out)
        _PRE[(asset_class, sym)] = out
        n += 1
    return n


def drop_prefetched() -> None:
    _PRE.clear()


def symbols(asset_class: str) -> list[str]:
    out = set()
    for v in ("daily", "bars_1m"):
        if has(v):
            out |= {r[0] for r in con().execute(f"select distinct symbol from {v} where asset_class = ?", [asset_class]).fetchall()}
    return sorted(out)


def _index(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty:
        return df
    t = pd.to_datetime(df.pop(col))
    t = t.dt.tz_localize(config.TZ) if t.dt.tz is None else t.dt.tz_convert(config.TZ)
    df.index = pd.DatetimeIndex(t, name="ts")
    return df[~df.index.duplicated(keep="last")].sort_index()
