"""US listed options (OPRA) from Massive flat files (formerly Polygon.io), filtered while streaming.

Datasets (bucket `flatfiles` on files.massive.com, key <prefix>/<YYYY>/<MM>/<YYYY-MM-DD>.csv.gz):
    us_options_opra/day_aggs_v1      one row per contract that traded that day
    us_options_opra/minute_aggs_v1   one row per contract-minute WITH a trade (no row = no print)
    us_indices/minute_aggs_v1        index levels I:SPX, I:NDX, I:RUT, I:VIX ... (Indices plan)
Columns: ticker (O:SPXW250117C05900000), volume, open, close, high, low, window_start (ns UTC,
bar OPEN), transactions. Index files have no volume/transactions. Aggregates are TRADE prints,
not quotes or marks: an illiquid strike's last price can be hours old.

Plans (massive.com/pricing, checked 2026-10): options flat files need Options Starter ($29/mo,
2y history), Developer ($79/mo, 4y) or Advanced ($199/mo, all history back to 2014-06-02;
the only plan with quotes_v1, from 2022-03-07). Indices minute files need Indices Starter
($49/mo) or Advanced ($99/mo); history from 2023-02-14. SPX/SPXW are OPRA-disseminated so they
should be in us_options_opra; the docs don't name them, so a run warns if an underlying you
asked for has no rows on a trading day.

Credentials: export MASSIVE_S3_KEY=... MASSIVE_S3_SECRET=...  (MASSIVE_S3_ENDPOINT to override)

    python -m lab.data.options_dl day    --und SPXW SPX SPY --since 2024-01-01
    python -m lab.data.options_dl minute --und SPXW --since 2024-01-01 --dte-max 2 --moneyness 0.05
    python -m lab.data.options_dl index  --symbols SPX NDX RUT VIX --since 2023-02-14
    python -m lab.data.options_dl both   # day + minute, continuing from the lake's last date

Size: one OPRA minute file is several GB unzipped (every contract on every underlying), so
`minute` streams it in chunks and keeps only: the chosen underlyings, expiries within
`dte_max` BUSINESS days (0 = same-day expiry), strikes within +-moneyness of the underlying.
The underlying for that band is the put-call-parity forward from that day's and the previous
session's day aggs (min..max of the two, then +-moneyness), so a big trend day keeps the
strikes that were at the money in the morning. This uses the day's close only to choose WHICH
contracts to store (the band is wide); it never feeds a price into a strategy.

Lake layout (merged on keys with DuckDB, so re-runs/overlaps never duplicate or wipe rows):
    options/day/und=<UND>/year=<Y>.parquet     date, ticker, und, expiry, cp, strike, open, high,
                                               low, close, volume, transactions, available
    options/minute/und=<UND>/year=<Y>.parquet  ts, date, ticker, und, expiry, cp, strike, dte,
                                               open, high, low, close, volume, transactions, available
    bars_1m/asset_class=index/symbol=<SPX>/year=<Y>.parquet   (index minute bars)
`ticker` is the OCC symbol WITHOUT Massive's "O:" prefix (SPXW250117C05900000) = the opt venue
symbol. `ts` = bar open (America/New_York), known at ts + 1 min. `available` = date + 1 business
day (the convention for daily use; intraday consumers use ts + 1 min). `dte` = business days
from date to expiry (holidays not removed).
"""
from __future__ import annotations

import argparse
import gzip
import io
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from lab import config

S3_ENDPOINT = os.environ.get("MASSIVE_S3_ENDPOINT", "https://files.massive.com")
BUCKET = "flatfiles"
FEEDS = {
    "day": "us_options_opra/day_aggs_v1",
    "minute": "us_options_opra/minute_aggs_v1",
    "index": "us_indices/minute_aggs_v1",
}
DEFAULT_UND = ["SPXW", "SPX", "SPY", "QQQ", "IWM"]
DEFAULT_INDEX = ["SPX", "NDX", "RUT", "VIX"]
# option roots that share one underlying index (forward estimated per family)
FAMILY = {"SPX": "SPX", "SPXW": "SPX", "SPXPM": "SPX", "XSP": "XSP", "NDX": "NDX", "NDXP": "NDX",
          "RUT": "RUT", "RUTW": "RUT", "VIX": "VIX", "VIXW": "VIX"}
TICKER_RE = r"^(?:O:)?(?P<und>[A-Z.]+?)(?P<exp>\d{6})(?P<cp>[CP])(?P<k>\d{8})$"
CHUNK = 2_000_000
OPT_DIR = config.OPTIONS


def _s3():
    k, s = os.environ.get("MASSIVE_S3_KEY"), os.environ.get("MASSIVE_S3_SECRET")
    if not (k and s):
        raise SystemExit("Set MASSIVE_S3_KEY and MASSIVE_S3_SECRET (Massive dashboard -> Flat Files; "
                         "options need an Options Starter+ plan).")
    import boto3
    from botocore.config import Config
    return boto3.Session(aws_access_key_id=k, aws_secret_access_key=s).client(
        "s3", endpoint_url=S3_ENDPOINT, config=Config(signature_version="s3v4"))


def key(feed: str, d) -> str:
    d = pd.Timestamp(d)
    return f"{FEEDS[feed]}/{d:%Y}/{d:%m}/{d:%Y-%m-%d}.csv.gz"


_denied: list[str] = []


def _err(e) -> tuple[str, int]:
    r = getattr(e, "response", None) or {}
    code = str((r.get("Error") or {}).get("Code", ""))
    status = int((r.get("ResponseMetadata") or {}).get("HTTPStatusCode") or 0)
    msg = str(e)
    code = code or next((c for c in ("NoSuchKey", "AccessDenied", "Forbidden") if c in msg), "")
    status = status or next((n for n in (404, 403) if str(n) in msg), 0)
    return code, status


def _open(s3, k):
    """Streaming body of an S3 object, or None for holidays (404) / dates outside the plan (403)."""
    try:
        return s3.get_object(Bucket=BUCKET, Key=k)["Body"]
    except Exception as e:
        code, status = _err(e)
        if code in ("NoSuchKey", "NotFound", "404") or status == 404:
            return None
        if code in ("AccessDenied", "Forbidden", "403") or status == 403:
            if not _denied:
                print(f"\n  {k}: access denied (outside your plan's history?); skipping such dates")
            _denied.append(k)
            return None
        raise


def _denied_note():
    if _denied:
        print(f"  skipped {len(_denied)} file(s) not in your plan ({_denied[0]} .. {_denied[-1]})")
        _denied.clear()


def stream(body, unds=None, chunksize=CHUNK):
    """Yield DataFrame chunks of a gzipped CSV body, pre-filtered to tickers of `unds`."""
    raw = body if hasattr(body, "read") else io.BytesIO(body)
    fh = gzip.GzipFile(fileobj=raw)
    pref = tuple(f"O:{u}" for u in unds) if unds else None
    for ch in pd.read_csv(fh, chunksize=chunksize, dtype={"ticker": str}):
        if pref is not None:
            ch = ch[ch["ticker"].str.startswith(pref)]
        if len(ch):
            yield ch


def parse(df: pd.DataFrame, d, unds=None) -> pd.DataFrame:
    """Massive agg rows -> lake rows (ticker without O:, und, expiry, cp, strike, ts, date)."""
    parts = df["ticker"].str.extract(TICKER_RE)
    out = pd.DataFrame({"ticker": df["ticker"].str.removeprefix("O:").values}, index=df.index)
    out["und"] = parts["und"]
    out["expiry"] = pd.to_datetime(parts["exp"], format="%y%m%d", errors="coerce")
    out["cp"] = parts["cp"]
    out["strike"] = parts["k"].astype(float) / 1000
    for c in ("open", "high", "low", "close"):
        out[c] = df[c].astype(float)
    out["volume"] = df["volume"].astype(float) if "volume" in df else np.nan
    out["transactions"] = df["transactions"].astype(float) if "transactions" in df else np.nan
    out["ts"] = pd.to_datetime(df["window_start"], unit="ns", utc=True).dt.tz_convert(config.TZ)
    out["date"] = pd.Timestamp(d).normalize()
    out = out.dropna(subset=["und", "expiry"])
    if unds:
        out = out[out["und"].isin(unds)]
    return out.reset_index(drop=True)


def bdays(d, expiry) -> np.ndarray:
    a = np.datetime64(pd.Timestamp(d).date())
    e = pd.to_datetime(expiry).values.astype("datetime64[D]")
    return np.busday_count(a, e)


def parity_forward(day: pd.DataFrame) -> dict[str, float]:
    """Per family: underlying estimate K + C - P at the nearest expiry, median of the three
    strikes where |C - P| is smallest (both legs traded). Uses whatever price column `close`."""
    out = {}
    if day.empty:
        return out
    fam = day["und"].map(FAMILY).fillna(day["und"])
    for f, g in day.assign(fam=fam).groupby("fam"):
        for exp in sorted(g["expiry"].unique()):
            e = g[g["expiry"] == exp]
            pv = e.pivot_table(index="strike", columns="cp", values="close", aggfunc="last")
            if not {"C", "P"} <= set(pv.columns):
                continue
            pv = pv.dropna()
            if len(pv) < 1:
                continue
            pv = pv.assign(diff=(pv["C"] - pv["P"]).abs()).nsmallest(3, "diff")
            out[f] = float(np.median(pv.index.values + pv["C"].values - pv["P"].values))
            break
    return out


# ---------------------------------------------------------------- storage (DuckDB merge)
def merge(path: Path, df: pd.DataFrame, keys: list[str], sort: list[str]) -> int:
    """Merge df into the parquet at path: new rows win on `keys`, other stored rows are kept.
    Same contract as lab.data.store.upsert, but done in DuckDB so a 20M-row minute-year file is
    never loaded into pandas. Returns the stored row count."""
    import duckdb
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty and path.exists():
        return duckdb.connect().execute(f"select count(*) from read_parquet('{path.as_posix()}')").fetchone()[0]
    con = duckdb.connect()
    con.register("new_rows", df)
    on = " and ".join(f"o.{k} = n.{k}" for k in keys)
    order = ", ".join(sort)
    tmp = path.with_suffix(".tmp.parquet")
    if path.exists():
        q = (f"select o.* from read_parquet('{path.as_posix()}') o anti join new_rows n on {on} "
             f"union all by name select * from new_rows")
    else:
        q = "select * from new_rows"
    con.execute(f"copy (select * from ({q}) order by {order}) to '{tmp.as_posix()}' (format parquet, compression zstd)")
    n = con.execute(f"select count(*) from read_parquet('{tmp.as_posix()}')").fetchone()[0]
    con.close()
    os.replace(tmp, path)
    return n


def _write(kind: str, df: pd.DataFrame):
    if df.empty:
        return
    keys = ["ticker", "date"] if kind == "day" else ["ticker", "ts"]
    sort = ["date", "ticker"] if kind == "day" else ["ts", "ticker"]
    for (u, y), g in df.groupby([df["und"], df["date"].dt.year]):
        n = merge(OPT_DIR / kind / f"und={u}" / f"year={y}.parquet", g, keys, sort)
        print(f"\n  options {kind} {u} {y}: {n:,} rows stored")


def last_date(kind: str, und: str) -> pd.Timestamp | None:
    files = sorted((OPT_DIR / kind / f"und={und}").glob("year=*.parquet"))
    if not files:
        return None
    import duckdb
    v = duckdb.connect().execute(f"select max(date) from read_parquet('{files[-1].as_posix()}')").fetchone()[0]
    return pd.Timestamp(v).normalize() if v is not None else None


def _start(kind, unds, since) -> pd.Timestamp:
    if since is not None:
        return pd.Timestamp(since)
    lasts = [last_date(kind, u) for u in unds]
    if any(x is None for x in lasts):          # an underlying never downloaded: Starter plan window
        return pd.Timestamp(date.today() - timedelta(days=730))
    return min(lasts) + pd.Timedelta(days=1)


# ---------------------------------------------------------------- downloads
def _day_rows(s3, d, unds) -> pd.DataFrame | None:
    body = _open(s3, key("day", d))
    if body is None:
        return None
    parts = [parse(ch, d, unds) for ch in stream(body, unds)]
    df = pd.concat(parts, ignore_index=True) if parts else parse(pd.DataFrame(
        columns=["ticker", "volume", "open", "close", "high", "low", "window_start", "transactions"]), d)
    df["available"] = df["date"] + pd.offsets.BDay(1)      # day aggs include the post-close prints
    return df


DAY_COLS = ["date", "ticker", "und", "expiry", "cp", "strike", "open", "high", "low", "close",
            "volume", "transactions", "available"]
MIN_COLS = ["ts", "date", "ticker", "und", "expiry", "cp", "strike", "dte", "open", "high", "low",
            "close", "volume", "transactions", "available"]


def day(unds=None, since=None, until=None):
    """Daily OHLCV for every contract (any expiry/strike) on the chosen underlyings."""
    unds = list(unds or DEFAULT_UND)
    start, end = _start("day", unds, since), pd.Timestamp(until or date.today())
    if start > end:
        print(f"options day: up to date ({end:%Y-%m-%d})"); return
    s3 = _s3()
    buf, month = [], None
    for d in pd.bdate_range(start, end):
        if month is not None and d.month != month and buf:
            _write("day", pd.concat(buf, ignore_index=True)); buf = []
        month = d.month
        df = _day_rows(s3, d, unds)
        if df is None:
            continue
        _warn_missing(df, unds, d)
        buf.append(df[DAY_COLS])
        print(f"\r{d:%Y-%m-%d} {len(df):,} contracts", end="")
    if buf:
        _write("day", pd.concat(buf, ignore_index=True))
    _denied_note(); print()


def _warn_missing(df, unds, d):
    miss = sorted(set(unds) - set(df["und"].unique()))
    if miss:
        print(f"\n  {d:%Y-%m-%d}: no rows for {miss} (not in the file / not in your plan?)")


def filter_minute(df: pd.DataFrame, d, dte_max: int, moneyness: float, fwd: dict[str, tuple]) -> pd.DataFrame:
    """Keep expiries 0..dte_max business days ahead and strikes inside the forward band.
    fwd: family -> (low, high) underlying estimate; families without one keep every strike."""
    df = df.copy()
    df["dte"] = bdays(d, df["expiry"])
    df = df[(df["dte"] >= 0) & (df["dte"] <= dte_max)]
    if moneyness is not None and len(df):
        fam = df["und"].map(FAMILY).fillna(df["und"])
        lo = fam.map(lambda f: fwd.get(f, (np.nan, np.nan))[0]) * (1 - moneyness)
        hi = fam.map(lambda f: fwd.get(f, (np.nan, np.nan))[1]) * (1 + moneyness)
        keep = lo.isna() | ((df["strike"] >= lo) & (df["strike"] <= hi))
        df = df[keep]
    return df


def minute(unds=None, since=None, until=None, dte_max: int = 2, moneyness: float | None = 0.05,
           write_day: bool = True):
    """1-min aggs for near-dated, near-the-money contracts of the chosen underlyings. The day
    aggs file (small) is read first for the forward band and, by default, stored too."""
    unds = list(unds or DEFAULT_UND)
    start, end = _start("minute", unds, since), pd.Timestamp(until or date.today())
    if start > end:
        print(f"options minute: up to date ({end:%Y-%m-%d})"); return
    s3 = _s3()
    prev_fwd: dict[str, float] = {}
    pd_prev = pd.bdate_range(end=start - pd.Timedelta(days=1), periods=5)
    for d in reversed(pd_prev):                    # previous session's forward for the band
        df = _day_rows(s3, d, unds)
        if df is not None and len(df):
            prev_fwd = parity_forward(df); break
    buf, dbuf, month = [], [], None
    for d in pd.bdate_range(start, end):
        if month is not None and d.month != month:
            _flush(buf, dbuf, write_day); buf, dbuf = [], []
        month = d.month
        dd = _day_rows(s3, d, unds)
        if dd is None:
            continue
        _warn_missing(dd, unds, d)
        fwd_today = parity_forward(dd)
        band = {f: (min(v, prev_fwd.get(f, v)), max(v, prev_fwd.get(f, v))) for f, v in fwd_today.items()}
        prev_fwd = fwd_today or prev_fwd
        dbuf.append(dd[DAY_COLS])
        body = _open(s3, key("minute", d))
        if body is None:
            continue
        n = 0
        for ch in stream(body, unds):
            m = filter_minute(parse(ch, d, unds), d, dte_max, moneyness, band)
            if len(m):
                m["available"] = m["date"] + pd.offsets.BDay(1)
                buf.append(m[MIN_COLS]); n += len(m)
        print(f"\r{d:%Y-%m-%d} {n:,} minute rows kept", end="")
    _flush(buf, dbuf, write_day)
    _denied_note(); print()


def _flush(buf, dbuf, write_day):
    if buf:
        _write("minute", pd.concat(buf, ignore_index=True))
    if write_day and dbuf:
        _write("day", pd.concat(dbuf, ignore_index=True))


def index(symbols=None, since=None, until=None):
    """Index minute levels (I:SPX ...) into bars_1m asset_class=index (Indices plan, from 2023-02-14)."""
    symbols = list(symbols or DEFAULT_INDEX)
    if since is None:
        lasts = []
        for s in symbols:
            fs = sorted(config.bars_dir("index", s).glob("*.parquet"))
            lasts.append(pd.read_parquet(fs[-1]).index.max() if fs else None)
        since = "2023-02-14" if any(x is None for x in lasts) else \
            (min(lasts).tz_localize(None).normalize() + pd.Timedelta(days=1))
    start, end = pd.Timestamp(since), pd.Timestamp(until or date.today())
    if start > end:
        print("index minute: up to date"); return
    s3 = _s3()
    want = {f"I:{s}": s for s in symbols}
    buf: dict[tuple[str, int], list] = {}
    for d in pd.bdate_range(start, end):
        body = _open(s3, key("index", d))
        if body is None:
            continue
        df = pd.concat(list(stream(body)) or [pd.DataFrame(columns=["ticker"])])
        df = df[df["ticker"].isin(want)]
        if df.empty:
            continue
        df = parse_index(df)
        for s, g in df.groupby("symbol"):
            buf.setdefault((s, d.year), []).append(g.drop(columns="symbol"))
        print(f"\r{d:%Y-%m-%d} {len(df):,} index bars", end="")
    write_index(buf)
    _denied_note(); print()


def parse_index(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"symbol": df["ticker"].str.removeprefix("I:").values})
    for c in ("open", "high", "low", "close"):
        out[c] = df[c].astype(float).values
    out["volume"] = np.nan
    out.index = pd.DatetimeIndex(pd.to_datetime(df["window_start"].values, unit="ns", utc=True)
                                 .tz_convert(config.TZ), name="ts")
    return out


def write_index(buf):
    for (s, y), parts in buf.items():
        p = config.bars_dir("index", s) / f"{y}.parquet"
        df = pd.concat(parts)
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df])
        df[~df.index.duplicated(keep="last")].sort_index().to_parquet(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", nargs="?", default="both", choices=["day", "minute", "both", "index"])
    ap.add_argument("--und", nargs="*", default=DEFAULT_UND, help="option roots (SPXW = PM weeklies/dailies)")
    ap.add_argument("--symbols", nargs="*", default=DEFAULT_INDEX, help="index tickers for `index`")
    ap.add_argument("--since", default=None, help="default: day after the lake's last date (else 2 years back)")
    ap.add_argument("--until", default=None)
    ap.add_argument("--dte-max", type=int, default=2, help="minute: keep expiries 0..N business days out")
    ap.add_argument("--moneyness", type=float, default=0.05, help="minute: keep strikes within +-X of the forward (<=0 = all)")
    a = ap.parse_args()
    mny = a.moneyness if a.moneyness and a.moneyness > 0 else None
    if a.what == "day":
        day(a.und, a.since, a.until)
    elif a.what in ("minute", "both"):
        minute(a.und, a.since, a.until, a.dte_max, mny, write_day=True)
    elif a.what == "index":
        index(a.symbols, a.since, a.until)


if __name__ == "__main__":
    main()
