"""Crypto across exchanges + crypto derivatives positioning.

1) CCXT: one library, 100+ exchanges (Coinbase, Kraken, Bybit, OKX, KuCoin, Gate, Bitget,
   Binance...). Daily or hourly OHLCV for any pair, plus perpetual funding-rate history.
   Some exchanges geo-block US IPs; those are skipped with a message.
2) Binance futures archive (free files): daily open interest, top-trader and account
   long/short ratios, taker buy/sell ratio, and funding rates since 2019/2020. This is
   crypto's "positioning" data: crowded longs + high funding is the crypto version of
   hedge funds crowded long.

    python -m lab.data.cex_dl ohlcv --exchanges coinbase kraken okx bybit --pairs BTC/USDT ETH/USDT SOL/USDT
    python -m lab.data.cex_dl funding --exchanges okx bybit --pairs BTC/USDT:USDT ETH/USDT:USDT
    python -m lab.data.cex_dl binance_derivs --symbols BTCUSDT ETHUSDT SOLUSDT --start 2021-01-01

Every writer MERGES into what's stored; with no --start each series continues from the lake.
Dates/times: exchange daily candles and Binance daily files are UTC days. `date` is that UTC
day (a candle for UTC day D covers 00:00 UTC D -> 00:00 UTC D+1 = 20:00 ET on D in summer),
`ts` is New York tz-aware, and `available` = first NY session date usable before the 09:30
open (UTC day D -> next business day after D). Incomplete (still-open) candles are dropped.
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile

import pandas as pd

from lab import config
from lab.data import http
from lab.data.store import upsert

OUT = config.LAKE / "crypto_derivs"
OUT.mkdir(parents=True, exist_ok=True)
CEX_DAILY = config.DAILY / "asset_class=crypto_cex"
CEX_BARS = config.LAKE / "crypto_cex_bars"          # non-daily timeframes: timeframe=*/year.parquet


def _ccxt(name):
    import ccxt
    ex = getattr(ccxt, name)({"enableRateLimit": True})
    ex.load_markets()
    return ex


def available_from_ts(ts: pd.Series) -> pd.Series:
    """NY tz-aware time the value became known -> first NY session date usable before 09:30."""
    d = ts.dt.tz_localize(None).dt.normalize()
    before_open = (ts.dt.hour * 60 + ts.dt.minute < 570) & (d.dt.day_of_week < 5)
    return d.where(before_open, d + pd.offsets.BDay(1))


def _to_ny(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    return (s.dt.tz_localize("UTC") if s.dt.tz is None else s).dt.tz_convert(config.TZ)


def _fix_legacy(path):
    """Bring a file written by the old code to the current conventions before merging:
    funding ts UTC -> NY + available; metrics daily + available (its old NY-day windows end
    23:55 ET, so date + 1 business day is still point-in-time safe)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    old = pd.read_parquet(path)
    changed = False
    if "ts" in old and str(getattr(old["ts"].dt, "tz", None)) != config.TZ:
        old["ts"] = _to_ny(old["ts"]); changed = True
    if "available" not in old:
        if "date" in old:
            old["available"] = pd.to_datetime(old["date"]) + pd.offsets.BDay(1)
        else:
            old["available"] = available_from_ts(old["ts"])
        changed = True
    if changed:
        old.to_parquet(path, index=False)


def _merge(path, df, keys, sort):
    _fix_legacy(path)
    return upsert(path, df, keys, sort=sort)


def _migrate_cex_daily():
    """Old ccxt daily rows were dated with the NY date of the 00:00 UTC open, i.e. one day
    EARLY (a row dated D held data through 20:00 ET on D+1). Shift them to the UTC candle
    date, add `available`, and re-file by year (Dec 31 rows move to the next year's file)."""
    import pyarrow.parquet as pq
    legacy = [f for f in sorted(CEX_DAILY.glob("*.parquet")) if "available" not in pq.read_schema(f).names]
    if not legacy:
        return
    d = pd.concat([pd.read_parquet(f) for f in legacy], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"]) + pd.Timedelta(days=1)
    d["available"] = d["date"] + pd.offsets.BDay(1)
    for f in legacy:
        f.unlink()
    for y, chunk in d.groupby(d["date"].dt.year):
        upsert(CEX_DAILY / f"{y}.parquet", chunk, ["symbol", "date"], sort=["date", "symbol"])
    print(f"  migrated {len(d):,} legacy crypto_cex daily rows (+1 day to the UTC candle date)")


def _last_daily() -> dict:
    """symbol -> last stored date in the ccxt daily table."""
    _migrate_cex_daily()
    files = sorted(CEX_DAILY.glob("*.parquet"))
    if not files:
        return {}
    d = pd.concat(pd.read_parquet(f, columns=["symbol", "date"]) for f in files)
    if not len(d):
        return {}
    return d.groupby("symbol")["date"].max().to_dict()


def candles_frame(rows, timeframe: str, tf_ms: int, now_ms: int) -> pd.DataFrame:
    """ccxt rows -> frame with NY ts (candle open), UTC-day `date` and `available`.
    Drops candles that haven't closed yet."""
    df = pd.DataFrame(rows)
    df = df[df["ts"] + tf_ms <= now_ms].copy()
    open_utc = pd.to_datetime(df["ts"], unit="ms", utc=True)
    close_ny = (open_utc + pd.Timedelta(milliseconds=tf_ms)).dt.tz_convert(config.TZ)
    if timeframe == "1d":       # UTC day D closes 19:00/20:00 ET on D -> next business day
        df["available"] = open_utc.dt.tz_localize(None).dt.normalize() + pd.offsets.BDay(1)
    else:                       # a candle closing at/after 09:30 ET is usable the next session
        df["available"] = available_from_ts(close_ny)
    df["ts"] = open_utc.dt.tz_convert(config.TZ)
    df["date"] = open_utc.dt.tz_localize(None).dt.normalize()   # UTC candle date
    df["symbol"] = df["exchange"] + ":" + df["pair"]
    return df


def ohlcv(exchanges, pairs, timeframe="1d", since=None):
    """since=None -> per symbol from 3 days before its last stored date (else 2017-01-01)."""
    last = _last_daily() if (since is None and timeframe == "1d") else {}
    rows = []
    tf_ms = None
    for name in exchanges:
        try:
            ex = _ccxt(name)
        except Exception as e:
            print(f"{name}: unavailable ({str(e)[:80]})")
            continue
        tf_ms = ex.parse_timeframe(timeframe) * 1000
        for pair in pairs:
            if pair not in ex.markets:
                alt = pair.replace("/USDT", "/USD")
                if alt in ex.markets:
                    pair = alt
                else:
                    continue
            start = since
            if start is None:
                ld = last.get(f"{name}:{pair}")
                start = (pd.Timestamp(ld) - pd.Timedelta(days=3)).strftime("%Y-%m-%d") if ld is not None else "2017-01-01"
            t = ex.parse8601(f"{str(start)[:10]}T00:00:00Z")
            got = 0
            while True:
                try:
                    batch = ex.fetch_ohlcv(pair, timeframe, since=t, limit=1000)
                except Exception as e:
                    print(f"  {name} {pair}: {str(e)[:80]}")
                    break
                if not batch:
                    break
                rows += [{"exchange": name, "pair": pair, "ts": b[0], "open": b[1], "high": b[2],
                          "low": b[3], "close": b[4], "volume": b[5]} for b in batch]
                got += len(batch)
                if batch[-1][0] + 1 <= t:
                    break
                t = batch[-1][0] + 1
                if len(batch) < 2:
                    break
            print(f"  {name} {pair}: {got} bars")
    if not rows:
        return
    df = candles_frame(rows, timeframe, tf_ms, int(pd.Timestamp.now(tz="UTC").timestamp() * 1000))
    write_candles(df, timeframe)


def write_candles(df: pd.DataFrame, timeframe: str):
    if timeframe == "1d":
        d = df[["date", "symbol", "exchange", "pair", "open", "high", "low", "close", "volume", "available"]]
        _migrate_cex_daily()
        for y, chunk in d.groupby(d["date"].dt.year):
            _merge(CEX_DAILY / f"{y}.parquet", chunk, ["symbol", "date"], ["date", "symbol"])
        print(f"crypto_cex daily: {len(d):,} rows merged")
    else:   # intraday candles keep their ts; a (symbol, date) daily table can't hold them
        d = df[["ts", "symbol", "exchange", "pair", "open", "high", "low", "close", "volume", "available"]]
        out = CEX_BARS / f"timeframe={timeframe}"
        for y, chunk in d.groupby(d["ts"].dt.year):
            _merge(out / f"{y}.parquet", chunk, ["symbol", "ts"], ["symbol", "ts"])
        print(f"crypto_cex {timeframe}: {len(d):,} rows merged")


def _last_funding(path) -> dict:
    if not path.exists():
        return {}
    f = pd.read_parquet(path, columns=["exchange", "pair", "ts"])
    if not len(f):
        return {}
    return {k: _to_ny(pd.Series([v])).iat[0] for k, v in f.groupby(["exchange", "pair"])["ts"].max().items()}


def funding_frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(config.TZ)
    df["available"] = available_from_ts(df["ts"])
    return df[["exchange", "pair", "ts", "funding_rate", "available"]]


def funding(exchanges, pairs, since=None):
    """since=None -> per (exchange, pair) from the last stored funding time (else 2020-01-01)."""
    p = OUT / "funding.parquet"
    last = _last_funding(p) if since is None else {}
    rows = []
    for name in exchanges:
        try:
            ex = _ccxt(name)
        except Exception as e:
            print(f"{name}: unavailable ({str(e)[:80]})")
            continue
        if not ex.has.get("fetchFundingRateHistory"):
            continue
        for pair in pairs:
            lt = last.get((name, pair))
            t = int(lt.timestamp() * 1000) + 1 if lt is not None else ex.parse8601(f"{str(since or '2020-01-01')[:10]}T00:00:00Z")
            while True:
                try:
                    batch = ex.fetch_funding_rate_history(pair, since=t, limit=200)
                except Exception as e:
                    print(f"  {name} {pair}: {str(e)[:80]}")
                    break
                if not batch:
                    break
                rows += [{"exchange": name, "pair": pair, "ts": b["timestamp"], "funding_rate": b["fundingRate"]} for b in batch]
                if batch[-1]["timestamp"] < t:
                    break
                t = batch[-1]["timestamp"] + 1
                time.sleep(ex.rateLimit / 1000)
    if rows:
        df = _merge(p, funding_frame(rows), ["exchange", "pair", "ts"], ["exchange", "pair", "ts"])
        print(f"funding: {len(df):,} rows")


B = "https://data.binance.vision/data/futures/um"


def _zip_csv(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return pd.read_csv(z.open(z.namelist()[0]))


def metrics_daily(mets: list[pd.DataFrame]) -> pd.DataFrame:
    """5-minute Binance metrics snapshots -> one row per (symbol, UTC file day).
    Each row comes from exactly one daily file, so re-runs/partial ranges can't half-overwrite it."""
    m = pd.concat(mets, ignore_index=True)
    m["create_time"] = pd.to_datetime(m["create_time"], utc=True)
    m = m.sort_values(["symbol", "create_time"])
    daily = m.groupby(["symbol", "date"]).agg(
        open_interest=("sum_open_interest", "last"), open_interest_usd=("sum_open_interest_value", "last"),
        top_trader_ls_ratio=("count_toptrader_long_short_ratio", "mean"),
        top_trader_pos_ls_ratio=("sum_toptrader_long_short_ratio", "mean"),
        account_ls_ratio=("count_long_short_ratio", "mean"),
        taker_buy_sell_ratio=("sum_taker_long_short_vol_ratio", "mean"),
        n_snapshots=("create_time", "size")).reset_index()
    # UTC day D ends 00:00 UTC D+1 = 19:00/20:00 ET on D -> usable from the next business day
    daily["available"] = daily["date"] + pd.offsets.BDay(1)
    return daily


def binance_funding_frame(funds: list[pd.DataFrame]) -> pd.DataFrame:
    f = pd.concat(funds, ignore_index=True)
    tcol = "calc_time" if "calc_time" in f else f.columns[0]
    rcol = "last_funding_rate" if "last_funding_rate" in f else f.columns[-1]
    f["ts"] = pd.to_datetime(pd.to_numeric(f[tcol]), unit="ms", utc=True).dt.tz_convert(config.TZ)
    f = f.rename(columns={rcol: "funding_rate"})
    f["exchange"], f["pair"] = "binance_um", f["symbol"]
    f["available"] = available_from_ts(f["ts"])
    return f[["exchange", "pair", "ts", "funding_rate", "available"]]


def _last_metrics() -> dict:
    p = OUT / "binance_metrics_daily.parquet"
    if not p.exists():
        return {}
    d = pd.read_parquet(p, columns=["symbol", "date"])
    return d.groupby("symbol")["date"].max().to_dict() if len(d) else {}


def binance_derivs(symbols, start=None, end=None):
    """start=None -> per symbol from the day after its last stored metrics day (else 2021-12-01).
    end defaults to 2 days ago (daily files lag about a day)."""
    end = end or (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    last = _last_metrics() if start is None else {}
    mets, funds = [], []
    for s in symbols:
        st = start
        if st is None:
            st = (pd.Timestamp(last[s]) + pd.Timedelta(days=1)) if s in last else pd.Timestamp("2021-12-01")
        n0, f0 = len(mets), len(funds)
        for d in pd.date_range(st, end):
            url = f"{B}/daily/metrics/{s}/{s}-metrics-{d:%Y-%m-%d}.zip"
            try:
                raw = http.get(url, ok404=True, min_interval=0.05, cache=config.RAW / "binance_um" / "metrics" / f"{s}-{d:%Y-%m-%d}.zip")
            except Exception:
                continue
            if raw:
                m = _zip_csv(raw)
                m["symbol"] = s
                m["date"] = d.normalize()            # the file's UTC day
                mets.append(m)
        # funding months: from the month of `st` (monthly files only; the current month comes via ccxt)
        for ym in pd.period_range(pd.Timestamp(st).strftime("%Y-%m"), end, freq="M"):
            url = f"{B}/monthly/fundingRate/{s}/{s}-fundingRate-{ym}.zip"
            try:
                raw = http.get(url, ok404=True, cache=config.RAW / "binance_um" / "funding" / f"{s}-{ym}.zip")
            except Exception:
                continue
            if raw:
                f = _zip_csv(raw)
                f["symbol"] = s
                funds.append(f)
        print(f"{s}: {len(mets) - n0} metric days, {len(funds) - f0} funding months")
    if mets:
        daily = _merge(OUT / "binance_metrics_daily.parquet", metrics_daily(mets),
                       ["symbol", "date"], ["symbol", "date"])
        print(f"binance metrics: {len(daily):,} rows")
    if funds:
        f = _merge(OUT / "binance_funding.parquet", binance_funding_frame(funds),
                   ["exchange", "pair", "ts"], ["pair", "ts"])
        print(f"binance funding: {len(f):,} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ohlcv", "funding", "binance_derivs"])
    ap.add_argument("--exchanges", nargs="*", default=["coinbase", "kraken", "okx", "bybit", "kucoin", "bitstamp"])
    ap.add_argument("--pairs", nargs="*", default=None)
    ap.add_argument("--symbols", nargs="*", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT"])
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--start", default=None, help="default: continue each series from the lake")
    ap.add_argument("--end", default=None, help="binance_derivs only; default: 2 days ago")
    a = ap.parse_args()
    if a.what == "ohlcv":
        ohlcv(a.exchanges, a.pairs or ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT"], a.timeframe, a.start)
    elif a.what == "funding":
        funding(a.exchanges, a.pairs or ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"], a.start)
    else:
        binance_derivs(a.symbols, a.start, a.end)


if __name__ == "__main__":
    main()
