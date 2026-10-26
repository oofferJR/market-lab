"""Stocks, ETFs, options and ticker news from Massive (formerly Polygon.io).

Plan: subscribe to Stocks Starter ($29/mo, 5y) or Developer ($79/mo, 10y) for ONE month,
bulk-download the flat files below, cancel. Check the license terms for your plan.

Credentials (dashboard -> Flat Files / API keys):
    export MASSIVE_S3_KEY=...  MASSIVE_S3_SECRET=...  MASSIVE_API_KEY=...
    # endpoints default to files.massive.com / api.massive.com; for legacy accounts:
    # export MASSIVE_S3_ENDPOINT=https://files.polygon.io MASSIVE_API_BASE=https://api.polygon.io

    python -m lab.data.massive_dl day                                # EVERY US ticker, daily (from the day after the lake's last date)
    python -m lab.data.massive_dl day --start 2016-01-01             # ... or from an explicit start
    python -m lab.data.massive_dl minute --start 2021-01-01          # 1-min, config.STOCKS + ETFS only
    python -m lab.data.massive_dl options --start 2023-01-01 --underlyings SPY QQQ NVDA   # needs an options plan
    python -m lab.data.massive_dl news --tickers NVDA AAPL --start 2020-01-01

Day files keep every ticker (~10k/day): breadth (advancers vs decliners, % above 50d MA)
and "who moved" questions need the whole cross-section. Minute files are huge (~1 GB/day
unzipped), so they're filtered to your universe while streaming and the raw file is
discarded.

Every writer MERGES into what's stored (re-runs and overlapping ranges never wipe rows).
Dates outside your plan come back AccessDenied/403 and are skipped with one note.
`available` = first NY session date the row could be used before the 09:30 open.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
from datetime import date

import pandas as pd

from lab import config
from lab.data import http
from lab.data.store import upsert

S3_ENDPOINT = os.environ.get("MASSIVE_S3_ENDPOINT", "https://files.massive.com")
API_BASE = os.environ.get("MASSIVE_API_BASE", "https://api.massive.com")
BUCKET = "flatfiles"
FEEDS = {
    "day": "us_stocks_sip/day_aggs_v1",
    "minute": "us_stocks_sip/minute_aggs_v1",
    "options": "us_options_opra/day_aggs_v1",
}


def _s3():
    import boto3
    from botocore.config import Config
    k, s = os.environ.get("MASSIVE_S3_KEY"), os.environ.get("MASSIVE_S3_SECRET")
    if not (k and s):
        raise SystemExit("Set MASSIVE_S3_KEY and MASSIVE_S3_SECRET (Massive dashboard -> Flat Files).")
    return boto3.Session(aws_access_key_id=k, aws_secret_access_key=s).client(
        "s3", endpoint_url=S3_ENDPOINT, config=Config(signature_version="s3v4"))


def _key(feed, d: pd.Timestamp) -> str:
    return f"{FEEDS[feed]}/{d:%Y}/{d:%m}/{d:%Y-%m-%d}.csv.gz"


_denied: list[str] = []          # keys refused by the plan (AccessDenied / 403)


def _err(e) -> tuple[str, int]:
    """(error code, http status) from a botocore ClientError, falling back to the message."""
    r = getattr(e, "response", None) or {}
    code = str((r.get("Error") or {}).get("Code", ""))
    status = int((r.get("ResponseMetadata") or {}).get("HTTPStatusCode") or 0)
    msg = str(e)
    if not code:
        code = next((c for c in ("NoSuchKey", "AccessDenied", "Forbidden") if c in msg), "")
    if not status:
        status = next((n for n in (404, 403) if str(n) in msg), 0)
    return code, status


def _read(s3, key) -> pd.DataFrame | None:
    try:
        obj = s3.get_object(Bucket=BUCKET, Key=key)
    except Exception as e:
        code, status = _err(e)
        if code in ("NoSuchKey", "NotFound", "404") or status == 404:
            return None                                   # weekend / holiday
        if code in ("AccessDenied", "Forbidden", "403") or status == 403:
            if not _denied:
                print(f"\n  {key}: access denied (outside your plan's history?); skipping such dates")
            _denied.append(key)
            return None
        raise
    return pd.read_csv(io.BytesIO(gzip.decompress(obj["Body"].read())))


def _denied_note():
    if _denied:
        print(f"  skipped {len(_denied)} file(s) not in your plan ({_denied[0]} .. {_denied[-1]})")
        _denied.clear()


def available_from_ts(ts: pd.Series) -> pd.Series:
    """NY tz-aware publication time -> first NY session date usable before the 09:30 open."""
    d = ts.dt.tz_localize(None).dt.normalize()
    before_open = (ts.dt.hour * 60 + ts.dt.minute < 570) & (d.dt.day_of_week < 5)
    return d.where(before_open, d + pd.offsets.BDay(1))


def last_date(asset_class: str = "stocks") -> pd.Timestamp | None:
    """Latest `date` already in daily/asset_class=<asset_class> (None if empty). update.py uses
    it (via day(start=None)) to fetch only the new days."""
    files = sorted((config.DAILY / f"asset_class={asset_class}").glob("*.parquet"),
                   key=lambda f: f.stem)
    for f in reversed(files):
        d = pd.read_parquet(f, columns=["date"])["date"]
        if len(d):
            return pd.Timestamp(d.max()).normalize()
    return None


def parse(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"ticker": "symbol"})
    ts = pd.to_datetime(df.pop("window_start"), unit="ns", utc=True).dt.tz_convert(config.TZ)
    df.insert(0, "ts", ts)
    return df


def day(start=None, end=None, tickers=None):
    """Daily bars for every US ticker. start=None -> the day after the lake's last date."""
    if start is None:
        last = last_date("stocks")
        start = (last + pd.Timedelta(days=1)) if last is not None else "2016-01-01"
    end = end or date.today().strftime("%Y-%m-%d")
    if pd.Timestamp(start) > pd.Timestamp(end):
        print(f"stocks daily: up to date ({end})")
        return
    s3 = _s3()
    frames, year = [], None
    for d in pd.bdate_range(start, end):
        if year is not None and d.year != year and frames:
            _write_daily("stocks", year, frames); frames = []
        year = d.year
        df = _read(s3, _key("day", d))
        if df is None:
            continue
        df = parse(df).drop(columns="ts")
        if tickers:
            df = df[df["symbol"].isin(tickers)]
        df["date"] = d.normalize()              # the file's session date
        frames.append(df)
        print(f"\r{d:%Y-%m-%d} {len(df):,} tickers", end="")
    if frames:
        _write_daily("stocks", year, frames)
    _denied_note()
    print()


def _write_daily(asset_class, year, frames):
    out = config.DAILY / f"asset_class={asset_class}"
    df = pd.concat(frames, ignore_index=True)
    df["available"] = df["date"] + pd.offsets.BDay(1)   # day aggs include post-market to 20:00 ET
    df = upsert(out / f"{year}.parquet", df, ["symbol", "date"], sort=["date", "symbol"])
    print(f"\n  daily {asset_class} {year}: {len(df):,} rows")


def minute(start, end, tickers):
    s3 = _s3()
    tickers = set(tickers)
    buf: dict[tuple[str, int], list] = {}
    month = None
    for d in pd.bdate_range(start, end):
        if month is not None and d.month != month:
            _flush_minute(buf)                      # write monthly so memory stays flat
        month = d.month
        df = _read(s3, _key("minute", d))
        if df is None:
            continue
        df = parse(df[df["ticker"].isin(tickers)])
        for sym, g in df.groupby("symbol"):
            buf.setdefault((sym, d.year), []).append(g.set_index("ts").drop(columns="symbol"))
        print(f"\r{d:%Y-%m-%d}", end="")
    _flush_minute(buf)
    _denied_note()
    print()


def _flush_minute(buf):
    for (sym, y), parts in list(buf.items()):
        p = config.bars_dir("stocks", sym) / f"{y}.parquet"
        df = pd.concat(parts)
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df])
        df[~df.index.duplicated(keep="last")].sort_index().to_parquet(p)
        del buf[(sym, y)]


def options(start, end, underlyings):
    """DEPRECATED: use `python -m lab.data.options_dl day` (layout options/day/und=*/year=*,
    which is what the `options_daily` view reads). This older per-day layout
    (options/year=*/<date>.parquet) is kept for existing files but is not in any view.
    Contract ticker O:SPY250117C00500000 -> underlying SPY, expiry 2025-01-17, call, strike 500."""
    print("massive_dl options is deprecated; use lab.data.options_dl day (what options_daily reads)")
    s3 = _s3()
    pat = r"^O:(?P<und>[A-Z.]+?)(?P<exp>\d{6})(?P<cp>[CP])(?P<k>\d{8})$"
    for d in pd.bdate_range(start, end):
        df = _read(s3, _key("options", d))
        if df is None:
            continue
        parts = df["ticker"].str.extract(pat)
        df = pd.concat([parse(df), parts], axis=1)
        df = df[df["und"].isin(underlyings)].copy()
        df["expiry"] = pd.to_datetime(df["exp"], format="%y%m%d")
        df["strike"] = df["k"].astype(float) / 1000
        df["date"] = d.normalize()
        df["available"] = df["date"] + pd.offsets.BDay(1)
        out = config.OPTIONS / f"year={d.year}" / f"{d:%Y-%m-%d}.parquet"
        # merge: a later run for other underlyings must not wipe this day's contracts
        upsert(out, df.drop(columns=["exp", "k", "ts"]), ["symbol", "date"], sort=["symbol"])
        print(f"\r{d:%Y-%m-%d} {len(df):,} contracts", end="")
    _denied_note()
    print()


def _news_last(tickers) -> dict:
    path = config.NEWS / "ticker_news.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["ticker", "ts"])
    return df.groupby("ticker")["ts"].max().to_dict()


def news(tickers, start=None, end=None, per_ticker_limit=5000):
    """Ticker news. start=None -> per ticker, from the last stored article (else 2018-01-01).
    Pages oldest-first, so without an incremental start a busy ticker would hit the per-ticker
    cap on old articles and never reach recent ones."""
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise SystemExit("Set MASSIVE_API_KEY")
    end = end or date.today().strftime("%Y-%m-%d")
    last = _news_last(tickers) if start is None else {}
    rows = []
    for t in tickers:
        if start is not None:
            gte = start
        elif t in last and pd.notna(last[t]):
            gte = pd.Timestamp(last[t]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            gte = "2018-01-01"
        url = f"{API_BASE}/v2/reference/news"
        params = {"ticker": t, "published_utc.gte": gte, "published_utc.lte": end,
                  "limit": 1000, "order": "asc", "apiKey": key}
        n = 0
        while url and n < per_ticker_limit:
            res = json.loads(http.get(url, params=params, min_interval=0.25))
            for a in res.get("results", []):
                rows.append({"ts": a.get("published_utc"), "ticker": t, "title": a.get("title"),
                             "description": a.get("description"), "publisher": (a.get("publisher") or {}).get("name"),
                             "url": a.get("article_url"), "tickers": ",".join(a.get("tickers", []))})
                n += 1
            url = res.get("next_url")
            params = {"apiKey": key}
        print(f"{t}: {n} articles" + (" (hit per-ticker cap; re-run to continue)" if n >= per_ticker_limit else ""))
    if rows:
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601").dt.tz_convert(config.TZ)
        df["date"] = df["ts"].dt.tz_localize(None).dt.normalize()
        df["available"] = available_from_ts(df["ts"])
        path = config.NEWS / "ticker_news.parquet"
        df = upsert(path, df, ["url", "ticker"], sort=["ts"])
        print(f"ticker news: {len(df):,} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["day", "minute", "options", "news"])
    ap.add_argument("--start", default=None,
                    help="default: day/news continue from the lake; minute/options need it")
    ap.add_argument("--end", default=date.today().strftime("%Y-%m-%d"))
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--underlyings", nargs="*", default=["SPY", "QQQ", "IWM", "NVDA", "TSLA", "AAPL"])
    a = ap.parse_args()
    if a.what == "day":
        day(a.start, a.end, a.tickers)
    elif a.what == "minute":
        minute(a.start or "2021-01-01", a.end, a.tickers or config.STOCKS + config.ETFS)
    elif a.what == "options":
        options(a.start or "2023-01-01", a.end, a.underlyings)
    else:
        news(a.tickers or config.STOCKS[:20], a.start, a.end)


if __name__ == "__main__":
    main()
