"""Crypto 1-min bars from Binance's free public archive (data.binance.vision). No key.

    python -m lab.data.crypto_dl --symbols BTCUSDT ETHUSDT --start 2017-08
    python -m lab.data.crypto_dl                 # continue each symbol from the lake's last bar

Monthly files appear a few days after a month ends, so the current (and just-ended) month
is filled from the daily files (/data/spot/daily/klines/<SYM>/1m/<SYM>-1m-YYYY-MM-DD.zip,
published the next UTC day). New bars are MERGED into the year parquet, never replacing it.
Spot files from Jan 2025 on use MICROSECOND timestamps (earlier: milliseconds); handled.
Times are stored in New York time like everything else. Crypto trades 24/7, so there's
no "session"; daily bars are cut at 16:00 New York time (lab.lake) to line up with US markets.
If binance.vision is blocked where you are, any 1-min OHLCV CSV with the same columns
can be dropped into data/raw/binance/.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

from lab import config
from lab.data import http

BASE = "https://data.binance.vision/data/spot/monthly/klines/{s}/1m/{s}-1m-{ym}.zip"
DAILY = "https://data.binance.vision/data/spot/daily/klines/{s}/1m/{s}-1m-{d}.zip"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
FIRST = "2017-08"


def parse(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
    if not str(df.iat[0, 0]).isdigit():          # some files carry a header row
        df = df.iloc[1:]
    df.columns = COLS[: df.shape[1]]
    t = pd.to_numeric(df["open_time"])
    unit = "us" if t.iloc[0] > 1e14 else "ms"
    out = pd.DataFrame({
        "open": pd.to_numeric(df["open"]), "high": pd.to_numeric(df["high"]),
        "low": pd.to_numeric(df["low"]), "close": pd.to_numeric(df["close"]),
        "volume": pd.to_numeric(df["volume"]), "quote_volume": pd.to_numeric(df["quote_volume"]),
        "trades": pd.to_numeric(df["trades"]).astype("int64"),
        "taker_buy_quote": pd.to_numeric(df["taker_buy_quote"]),
    })
    out.index = pd.DatetimeIndex(pd.to_datetime(t, unit=unit, utc=True)).tz_convert(config.TZ)
    out.index.name = "ts"
    return out


def months(start: str, end: str):
    for p in pd.period_range(start, end, freq="M"):
        yield p.strftime("%Y-%m")


def merge_bars(path: Path, bars: pd.DataFrame) -> pd.DataFrame:
    """Merge 1-min bars (index ts) into a year parquet; new bars win on ts, old ones are kept."""
    if path.exists() and path.stat().st_size > 0:
        bars = pd.concat([pd.read_parquet(path), bars])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    bars.to_parquet(path)
    return bars


def last_ts(symbol: str) -> pd.Timestamp | None:
    files = sorted(config.bars_dir("crypto", symbol).glob("*.parquet"), key=lambda f: f.stem)
    for f in reversed(files):
        idx = pd.read_parquet(f, columns=[]).index
        if len(idx):
            return idx.max()
    return None


def _get(url, cache):
    try:
        return http.get(url, cache=cache, ok404=True, min_interval=0.2)
    except Exception as e:
        print(f"  {url.rsplit('/', 1)[-1]}: {e}")
        return None


def _month(s: str, ym: str, from_day: pd.Timestamp | None = None) -> list[pd.DataFrame]:
    """One month: the monthly file if published, else that month's daily files up to
    yesterday (UTC). `from_day` skips daily files before it (already stored)."""
    raw = None
    if from_day is None or from_day <= pd.Period(ym, "M").start_time:
        raw = _get(BASE.format(s=s, ym=ym), config.RAW / "binance" / f"{s}-1m-{ym}.zip")
    if raw:
        return [parse(raw)]
    today_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    p = pd.Period(ym, "M")
    if raw is None and from_day is None and p.end_time < today_utc - pd.Timedelta(days=40):
        return []         # an old month with no monthly file: the pair wasn't listed yet
    days = pd.date_range(max(p.start_time, from_day or p.start_time), min(p.end_time.normalize(),
                         today_utc - pd.Timedelta(days=1)))
    out = []
    for d in days:
        raw = _get(DAILY.format(s=s, d=f"{d:%Y-%m-%d}"), config.RAW / "binance" / "daily" / f"{s}-1m-{d:%Y-%m-%d}.zip")
        if raw:
            out.append(parse(raw))
    return out


def download(symbols, start: str | None = None, end: str | None = None):
    """start=None -> per symbol, continue from the UTC day of the last stored bar (else 2017-08).
    end defaults to the current month (daily files fill it up to yesterday)."""
    end = end or pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    for s in symbols:
        from_day = None
        st = start
        if st is None:
            last = last_ts(s)
            if last is not None:
                from_day = last.tz_convert("UTC").tz_localize(None).normalize()
                st = from_day.strftime("%Y-%m")
            else:
                st = FIRST
        frames = []
        for ym in months(st[:7], end[:7]):
            frames += _month(s, ym, from_day if ym == st[:7] else None)
        if not frames:
            print(f"{s}: nothing new")
            continue
        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        for y, chunk in df.groupby(df.index.year):
            merge_bars(config.bars_dir("crypto", s) / f"{y}.parquet", chunk)
        print(f"{s}: {len(df):,} bars {df.index.min():%Y-%m-%d} -> {df.index.max():%Y-%m-%d %H:%M} merged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=config.CRYPTO)
    ap.add_argument("--start", default=None, help="YYYY-MM; default: continue from the lake (else 2017-08)")
    ap.add_argument("--end", default=None, help="YYYY-MM; default: current month (daily files)")
    a = ap.parse_args()
    download(a.symbols, a.start, a.end)


if __name__ == "__main__":
    main()
