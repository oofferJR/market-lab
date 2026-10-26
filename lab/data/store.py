"""Load 1-min bars, cut to the regular session, roll-aware daily table."""
from __future__ import annotations

import pandas as pd

from lab import config


def load(sym: str, start: str | None = None, end: str | None = None,
         asset_class: str = "futures") -> pd.DataFrame:
    files = sorted(config.bars_dir(asset_class, sym).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No bars for {sym} in {config.BARS}. Run the downloader first.")
    df = pd.concat(pd.read_parquet(f) for f in files).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if start:
        df = df[df.index >= pd.Timestamp(start, tz=config.TZ)]
    if end:
        df = df[df.index < pd.Timestamp(end, tz=config.TZ)]
    return df


def rth(bars: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Regular trading hours only. Index = bar open time, so 09:30 is the first bar."""
    s, e = config.session(sym)
    sm, em = int(s[:2]) * 60 + int(s[3:]), int(e[:2]) * 60 + int(e[3:])
    mins = bars.index.hour * 60 + bars.index.minute       # integer minutes: same rows as comparing "%H:%M" strings
    out = bars[(mins >= sm) & (mins < em)].copy()
    out["date"] = out.index.normalize().tz_localize(None)
    out["minute"] = (out.index.hour * 60 + out.index.minute) - sm
    return out


def daily(rth_bars: pd.DataFrame) -> pd.DataFrame:
    """One row per session. `roll` marks days where the front contract changed, so
    gaps/returns across the roll are contaminated by the contract spread."""
    g = rth_bars.groupby("date")
    d = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "inst_first": g["instrument_id"].first(), "inst_last": g["instrument_id"].last(),
        "n_bars": g.size(),
    })
    d["roll"] = (d["inst_first"] != d["inst_last"].shift()) | (d["inst_first"] != d["inst_last"])
    d.iloc[0, d.columns.get_loc("roll")] = False
    return d


def upsert(path, df: pd.DataFrame, keys: list[str], sort: list[str] | None = None) -> pd.DataFrame:
    """Merge `df` into the parquet at `path`: new rows win on `keys`, old rows outside the
    new batch are kept. Every connector writes through this so an incremental run adds to
    history instead of replacing it. Returns the merged frame."""
    from pathlib import Path
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_parquet(path)
        for c in df.columns.intersection(old.columns):          # tz-aware vs naive mixes break concat
            if pd.api.types.is_datetime64_any_dtype(df[c]) and pd.api.types.is_datetime64_any_dtype(old[c]):
                if (getattr(df[c].dt, "tz", None) is None) != (getattr(old[c].dt, "tz", None) is None):
                    raise ValueError(f"{path.name}: column {c} mixes tz-aware and naive timestamps")
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(subset=keys, keep="last")
    if sort:
        df = df.sort_values(sort)
    df = df.reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df
