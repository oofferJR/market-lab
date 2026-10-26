"""Download 1-minute OHLCV bars for CME futures from Databento.

Cheapest real source for 15+ years of 1-min futures data:
new Databento accounts get $125 of free historical credit, and OHLCV-1m is tiny
(roughly 15-25 MB per symbol-year), so 16 years of the core set (equity index, rates,
FX, oil, gold) should fit inside the free credit. ALL instruments may cost more. ALWAYS run --estimate first; it's free.

Incremental: only what the lake doesn't already have is requested (and billed). For each
symbol-year file the missing tail (last stored bar + 1 min -> end) and any missing head are
fetched and MERGED into the year parquet; complete past years are skipped. `end` is clamped
to what the dataset actually has. --estimate prices exactly those missing ranges.

Usage:
    export DATABENTO_API_KEY=db-xxxxxxxx
    python -m lab.data.databento_dl --estimate            # prints cost, downloads nothing
    python -m lab.data.databento_dl --symbols ES NQ --yes  # download (only the missing part)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from lab import config

SCHEMA = "ohlcv-1m"
ONE_MIN = pd.Timedelta(minutes=1)
# A year file whose first bar is this far after the requested start has a hole at the head
# (Jan 1 holiday + weekend can push the first bar ~3 days in).
HEAD_SLACK = pd.Timedelta(days=4)
# A past-year file counts as complete when it was written after the year ended AND its last
# bar is within this of the year end (year-end weekends/holiday closes leave a gap).
TAIL_SLACK = pd.Timedelta(days=5)


def _client():
    import databento as db
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise SystemExit("Set DATABENTO_API_KEY first (free signup at databento.com).")
    return db.Historical(key)


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _years(start, end):
    """(year, start, end) UTC chunks, one per calendar year (UTC year = file boundary)."""
    s0, e0 = _utc(start), _utc(end)
    for y in range(s0.year, e0.year + 1):
        s = max(s0, pd.Timestamp(f"{y}-01-01", tz="UTC"))
        e = min(e0, pd.Timestamp(f"{y + 1}-01-01", tz="UTC"))
        if s < e:
            yield y, s, e


def _path(sym, year) -> Path:
    return config.bars_dir("futures", sym) / f"{year}.parquet"


def _span(path: Path):
    """(first, last) stored bar time in UTC, or None if the file is missing/empty."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    idx = pd.read_parquet(path, columns=[]).index
    if len(idx) == 0:
        return None
    return _utc(idx.min()), _utc(idx.max())


def _dataset_end(client):
    """Last timestamp the dataset has for this schema (avoids past-the-end request errors)."""
    try:
        r = client.metadata.get_dataset_range(dataset=config.DATABENTO_DATASET)
    except Exception as e:
        print(f"  (dataset range unavailable: {str(e)[:80]})")
        return None
    end = ((r.get("schema") or {}).get(SCHEMA) or {}).get("end") or r.get("end")
    return _utc(end) if end else None


def _complete(path: Path, year: int, last: pd.Timestamp) -> bool:
    year_end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    written = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
    return written > year_end + pd.Timedelta(days=1) and last >= year_end - TAIL_SLACK


def plan(client, symbols, start, end, overwrite=False):
    """Segments still missing from the lake: list of (sym, continuous, year, start, end), UTC."""
    stop = _utc(end)
    ds_end = _dataset_end(client)
    if ds_end is not None:
        stop = min(stop, ds_end)
    segs = []
    for sym in symbols:
        cont = config.INSTRUMENTS[sym][0]
        for year, s, e in _years(start, stop):
            path = _path(sym, year)
            span = None if overwrite else _span(path)
            if span is None:
                segs.append((sym, cont, year, s, e))
                continue
            first, last = span
            tail = max(s, last + ONE_MIN)           # tail first: see _complete / mtime
            if tail < e and not _complete(path, year, last):
                segs.append((sym, cont, year, tail, e))
            if s < first - HEAD_SLACK:              # an earlier run started later than this one
                segs.append((sym, cont, year, s, min(first, e)))
    return segs


def _merge_ranges(segs):
    """Join contiguous segments per symbol so --estimate makes few calls."""
    out: dict[tuple[str, str], list[list[pd.Timestamp]]] = {}
    for sym, cont, _, s, e in sorted(segs, key=lambda x: (x[0], x[3])):
        r = out.setdefault((sym, cont), [])
        if r and r[-1][1] >= s:
            r[-1][1] = max(r[-1][1], e)
        else:
            r.append([s, e])
    return out


def estimate(symbols, start=None, end=None, overwrite=False) -> float:
    """Cost of only what's missing from the lake (free call)."""
    client = _client()
    segs = plan(client, symbols, start or config.HISTORY_START, end or pd.Timestamp.now(tz="UTC"), overwrite)
    if not segs:
        print("nothing missing: the lake is up to date")
        return 0.0
    total = 0.0
    for (sym, cont), ranges in _merge_ranges(segs).items():
        for s, e in ranges:
            cost = client.metadata.get_cost(
                dataset=config.DATABENTO_DATASET, symbols=[cont], schema=SCHEMA,
                start=s, end=e, stype_in="continuous")
            total += cost
            print(f"{sym:4s} {cont:8s} {s:%Y-%m-%d %H:%M} -> {e:%Y-%m-%d %H:%M} UTC: ${cost:,.2f}")
    print(f"TOTAL: ${total:,.2f}  (free credit on a new account: $125)")
    return total


def merge_bars(path: Path, bars: pd.DataFrame, replace: tuple | None = None) -> pd.DataFrame:
    """Merge 1-min bars (index ts) into a year parquet. New bars win on ts; `replace`=(s, e)
    first drops stored bars inside [s, e) (used by --overwrite)."""
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_parquet(path)
        if replace is not None:
            old = old[(old.index < replace[0]) | (old.index >= replace[1])]
        bars = pd.concat([old, bars])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    bars.to_parquet(path)
    return bars


def _fetch(client, sym, cont, year, s, e) -> pd.DataFrame:
    raw = config.RAW / "databento" / f"{sym}_{year}_{s:%Y%m%dT%H%M}.dbn.zst"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.unlink(missing_ok=True)       # databento refuses to write over an existing file
    store = client.timeseries.get_range(
        dataset=config.DATABENTO_DATASET, symbols=[cont], schema=SCHEMA,
        start=s, end=e, stype_in="continuous", path=raw)
    return store.to_df(tz=config.TZ)


def download(symbols, start=None, end=None, overwrite=False):
    """Fetch only the missing ranges and merge them into the lake.
    overwrite=True re-downloads [start, end) and replaces stored bars in that range."""
    client = _client()
    start = start or config.HISTORY_START
    end = end or pd.Timestamp.now(tz="UTC")
    segs = plan(client, symbols, start, end, overwrite)
    if not segs:
        print("futures: nothing missing")
    for sym, cont, year, s, e in segs:
        path = _path(sym, year)
        print(f"download {sym} {s:%Y-%m-%d %H:%M} -> {e:%Y-%m-%d %H:%M} UTC")
        df = _fetch(client, sym, cont, year, s, e)
        if df.empty:
            print(f"  no data for {sym} {s:%Y-%m-%d}..{e:%Y-%m-%d} (e.g. RTY only trades on CME from mid-2017)")
            if path.exists():
                os.utime(path, (time.time(), time.time()))   # checked through e: refresh mtime
            continue
        bars = merge_bars(path, normalize(df), replace=(s, e) if overwrite else None)
        print(f"  {len(bars):,} bars in {path.relative_to(config.LAKE)}")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Databento frame -> canonical bars: index ts (NY tz, bar OPEN time), OHLCV + instrument_id."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(config.TZ)
    df.index.name = "ts"
    cols = ["open", "high", "low", "close", "volume", "instrument_id"]
    df = df[cols].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df["volume"] = df["volume"].astype("int64")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=config.CORE_FUTURES,
                    help="default: core set; pass ALL for every instrument in config")
    ap.add_argument("--start", default=config.HISTORY_START)
    ap.add_argument("--end", default=None, help="default: now (clamped to the dataset's end)")
    ap.add_argument("--estimate", action="store_true", help="print cost of the missing ranges only (free)")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--overwrite", action="store_true", help="re-download [start, end) and replace it")
    a = ap.parse_args()
    if a.symbols == ["ALL"]:
        a.symbols = list(config.INSTRUMENTS)
    cost = estimate(a.symbols, a.start, a.end, a.overwrite)
    if a.estimate:
        return
    if cost > 0 and not a.yes and input(f"Spend ~${cost:,.2f} of credit? [y/N] ").lower() != "y":
        return
    download(a.symbols, a.start, a.end, a.overwrite)


if __name__ == "__main__":
    main()
