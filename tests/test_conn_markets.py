"""Offline checks for the market connectors: databento_dl, massive_dl, crypto_dl, cex_dl.

Real payloads (trimmed) live in tests/fixtures/markets/: Binance spot 1m klines (monthly +
daily, ms and us timestamps), Binance USD-M metrics + monthly funding, Kraken daily OHLC,
OKX funding history. Databento and Massive need keys, so their clients are faked in the
documented shapes. Covers payload parsing, `available`, and that overlapping re-runs
neither duplicate nor wipe rows.

    python tests/test_conn_markets.py
"""
import gzip
import io
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FX = ROOT / "tests" / "fixtures" / "markets"

import numpy as np
import pandas as pd

from lab import config
from lab.data import http

NY = config.TZ


def _serve(mapping):
    """Fake http.get: serve fixture bytes by URL basename, else behave like a 404."""
    calls = []

    def get(url, **k):
        calls.append(url)
        name = url.rsplit("/", 1)[-1]
        if name in mapping:
            return mapping[name]
        if k.get("ok404"):
            return None
        raise RuntimeError(f"404 {url}")
    return get, calls


# ---------------------------------------------------------------- databento
def test_databento():
    from lab.data import databento_dl as D

    def bars(s, e):
        idx = pd.date_range(s, e, freq="min", inclusive="left", tz="UTC")
        x = np.arange(len(idx), dtype=float)
        df = pd.DataFrame({"rtype": 33, "publisher_id": 1, "instrument_id": 42, "open": 100 + x,
                           "high": 101 + x, "low": 99 + x, "close": 100.5 + x, "volume": 7,
                           "symbol": "ESH6"}, index=idx.tz_convert(NY))
        df.index.name = "ts_event"
        return df

    class Store:
        def __init__(self, df): self.df = df
        def to_df(self, tz=None): return self.df

    class Client:
        def __init__(self):
            self.ds_end = "2026-01-02T12:00:00.000000000Z"
            self.ranges, self.costs = [], []
            meta, ts = self, self
            self.metadata, self.timeseries = meta, ts

        def get_dataset_range(self, dataset):
            return {"start": "2010-06-06T00:00:00.000000000Z", "end": self.ds_end,
                    "schema": {"ohlcv-1m": {"start": "2010-06-06T00:00:00.000000000Z", "end": self.ds_end}}}

        def get_cost(self, **k):
            self.costs.append((k["start"], k["end"]))
            return (k["end"] - k["start"]).total_seconds() / 86400

        def get_range(self, dataset, symbols, schema, start, end, stype_in, path):
            if pathlib.Path(path).exists():                 # databento's validate_file_write_path
                raise FileExistsError(path)
            assert pd.Timestamp(end) <= pd.Timestamp(self.ds_end), "requested past the dataset end"
            pathlib.Path(path).write_bytes(b"dbn")
            self.ranges.append((pd.Timestamp(start), pd.Timestamp(end)))
            return Store(bars(start, end))

    c = Client()
    D._client = lambda: c
    # a stale raw file from an earlier run at the exact path must not crash the download
    stale = config.RAW / "databento" / "ES_2026_20260101T0000.dbn.zst"
    stale.parent.mkdir(parents=True, exist_ok=True); stale.write_bytes(b"old")

    cost = D.estimate(["ES"], "2025-12-30", "2026-10-25")
    assert abs(cost - 3.5) < 1e-9, cost                  # Dec 30 -> Jan 2 12:00 (clamped)
    D.download(["ES"], "2025-12-30", "2026-10-25")
    p25, p26 = (config.bars_dir("futures", "ES") / f"{y}.parquet" for y in (2025, 2026))
    a25, a26 = pd.read_parquet(p25), pd.read_parquet(p26)
    assert len(a25) == 2 * 1440 and len(a26) == 1440 + 720
    assert str(a26.index.tz) == NY and a26.index.name == "ts"
    assert list(a26.columns) == ["open", "high", "low", "close", "volume", "instrument_id"]

    # second run, dataset grew by 12h: only the missing tail is fetched (and priced); merge, no wipe
    c.ds_end = "2026-01-03T00:00:00.000000000Z"
    c.ranges.clear(); c.costs.clear()
    cost = D.estimate(["ES"], "2025-12-30", "2026-10-25")
    assert c.costs == [(pd.Timestamp("2026-01-02 12:00", tz="UTC"), pd.Timestamp("2026-01-03", tz="UTC"))], c.costs
    D.download(["ES"], "2025-12-30", "2026-10-25")
    assert c.ranges == [(pd.Timestamp("2026-01-02 12:00", tz="UTC"), pd.Timestamp("2026-01-03", tz="UTC"))], c.ranges
    b26 = pd.read_parquet(p26)
    assert len(b26) == 2 * 1440 and not b26.index.duplicated().any()
    assert b26.index.min() == a26.index.min()                       # history kept
    assert len(pd.read_parquet(p25)) == len(a25)                    # past year untouched

    # third run: nothing missing -> no requests, $0
    c.ranges.clear(); c.costs.clear()
    assert D.estimate(["ES"], "2025-12-30", "2026-10-25") == 0.0 and not c.costs
    D.download(["ES"], "2025-12-30", "2026-10-25")
    assert not c.ranges

    # an earlier start fills only the head hole
    D.download(["ES"], "2025-12-20", "2026-10-25")
    assert c.ranges == [(pd.Timestamp("2025-12-20", tz="UTC"), pd.Timestamp("2025-12-30", tz="UTC"))], c.ranges
    assert len(pd.read_parquet(p25)) == 12 * 1440
    print("databento ok")


# ---------------------------------------------------------------- massive
def test_massive():
    from botocore.exceptions import ClientError
    from lab.data import massive_dl as M

    def day_csv(d, tickers):   # Massive/Polygon day_aggs_v1 flat-file columns
        ws = int(pd.Timestamp(d, tz=NY).value)
        rows = [f"{t},{1000 + i},{10 + i},{11 + i},{12 + i},{9 + i},{ws},{50 + i}" for i, t in enumerate(tickers)]
        return gzip.compress(("ticker,volume,open,close,high,low,window_start,transactions\n" + "\n".join(rows)).encode())

    def err(code, status):
        return ClientError({"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")

    class S3:
        def __init__(self, files, denied_before):
            self.files, self.denied_before, self.keys = files, denied_before, []

        def get_object(self, Bucket, Key):
            self.keys.append(Key)
            d = Key.rsplit("/", 1)[-1][:10]
            if d < self.denied_before:
                raise err("AccessDenied", 403)
            if Key not in self.files:
                raise err("NoSuchKey", 404)
            return {"Body": io.BytesIO(self.files[Key])}

    files = {M._key("day", pd.Timestamp(d)): day_csv(d, ["AAPL", "MSFT"])
             for d in ["2025-12-30", "2025-12-31", "2026-01-02", "2026-01-05"]}   # Jan 1 = holiday (404)
    s3 = S3(files, denied_before="2025-12-30")
    M._s3 = lambda: s3
    M.day("2025-12-26", "2026-01-02")               # Dec 26/29 denied (out of plan) -> skipped, not fatal
    assert M.last_date() == pd.Timestamp("2026-01-02")
    d25 = pd.read_parquet(config.DAILY / "asset_class=stocks" / "2025.parquet")
    assert sorted(d25["date"].dt.strftime("%Y-%m-%d").unique()) == ["2025-12-30", "2025-12-31"]
    r = d25[(d25.symbol == "AAPL") & (d25.date == "2025-12-31")].iloc[0]
    assert r["close"] == 11 and r["available"] == pd.Timestamp("2026-01-01")   # next weekday
    # incremental: start=None continues the day after the last stored date
    s3.keys.clear()
    M.day(None, "2026-01-05")
    assert [k.rsplit("/", 1)[-1] for k in s3.keys] == ["2026-01-05.csv.gz"], s3.keys
    # overlapping re-run: no duplicates, nothing wiped
    M.day("2025-12-31", "2026-01-05")
    d26 = pd.read_parquet(config.DAILY / "asset_class=stocks" / "2026.parquet")
    assert len(d26) == 4 and not d26.duplicated(["symbol", "date"]).any()
    assert len(pd.read_parquet(config.DAILY / "asset_class=stocks" / "2025.parquet")) == 4

    # options: a later run for other underlyings must not wipe the day's contracts
    def opt_csv(d, tickers):
        ws = int(pd.Timestamp(d, tz=NY).value)
        rows = [f"{t},5,1.0,1.1,1.2,0.9,{ws},3" for t in tickers]
        return gzip.compress(("ticker,volume,open,close,high,low,window_start,transactions\n" + "\n".join(rows)).encode())
    s3.files[M._key("options", pd.Timestamp("2026-01-05"))] = opt_csv("2026-01-05", ["O:SPY260117C00500000", "O:QQQ260117P00400000"])
    M.options("2026-01-05", "2026-01-05", ["SPY"])
    M.options("2026-01-05", "2026-01-05", ["QQQ"])
    o = pd.read_parquet(config.OPTIONS / "year=2026" / "2026-01-05.parquet")
    assert sorted(o["und"]) == ["QQQ", "SPY"] and o.loc[o.und == "SPY", "strike"].iat[0] == 500.0
    assert (o["available"] == pd.Timestamp("2026-01-06")).all()

    # news: real v2/reference/news shape; available vs the 09:30 open; incremental start
    os.environ["MASSIVE_API_KEY"] = "test"
    seen = []

    def get(url, params=None, **k):
        seen.append(dict(params or {}))
        arts = [{"published_utc": "2026-01-05T13:00:00Z", "title": "pre-open", "article_url": "u1",
                 "publisher": {"name": "P"}, "tickers": ["AAPL"], "description": "d"},
                {"published_utc": "2026-01-05T15:00:00Z", "title": "intraday", "article_url": "u2",
                 "publisher": {"name": "P"}, "tickers": ["AAPL", "MSFT"]},
                {"published_utc": "2026-01-10T15:00:00Z", "title": "saturday", "article_url": "u3",
                 "publisher": {"name": "P"}, "tickers": ["AAPL"]}]
        return json.dumps({"results": arts, "status": "OK"}).encode()
    M.http.get = get
    M.news(["AAPL"], "2026-01-01", "2026-01-12")
    M.news(["AAPL"], None, "2026-01-12")                       # overlapping incremental re-run
    assert seen[-1]["published_utc.gte"] == "2026-01-10T15:00:00Z", seen[-1]
    n = pd.read_parquet(config.NEWS / "ticker_news.parquet").set_index("url")
    assert len(n) == 3 and str(n["ts"].dt.tz) == NY
    assert n.loc["u1", "available"] == pd.Timestamp("2026-01-05")     # 08:00 ET Monday
    assert n.loc["u2", "available"] == pd.Timestamp("2026-01-06")     # 10:00 ET -> next day
    assert n.loc["u3", "available"] == pd.Timestamp("2026-01-12")     # Saturday -> Monday
    print("massive ok")


# ---------------------------------------------------------------- crypto (binance spot)
def test_crypto():
    from lab.data import crypto_dl as C
    fx = {f.name: f.read_bytes() for f in FX.glob("BTCUSDT-1m-*.zip")}
    # ms (2024) and us (2025+) timestamps
    ms = C.parse(fx["BTCUSDT-1m-2024-12-31.zip"])
    us = C.parse(fx["BTCUSDT-1m-2026-10-23.zip"])
    assert ms.index[0] == pd.Timestamp("2024-12-31 00:00", tz="UTC") and str(ms.index.tz) == NY
    assert us.index[0] == pd.Timestamp("2026-10-23 00:00", tz="UTC") and us["close"].iat[0] == 81334.01
    assert us.index[-1] == pd.Timestamp("2026-10-23 23:59", tz="UTC")

    # existing history in the same year file must survive (old code rewrote the year from scratch)
    p = config.bars_dir("crypto", "BTCUSDT") / "2026.parquet"
    old = C.parse(fx["BTCUSDT-1m-2024-12-31.zip"])
    old.index = old.index + (pd.Timestamp("2026-01-05", tz="UTC") - pd.Timestamp("2024-12-31", tz="UTC"))
    old.to_parquet(p)
    get, calls = _serve(fx)
    http.get = get
    C.download(["BTCUSDT"], "2026-09", "2026-10")     # Sept monthly; Oct monthly 404 -> daily files
    assert any(u.endswith("/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-10-23.zip") for u in calls)
    a = pd.read_parquet(p)
    assert len(a) == 60 + 60 + 60 and not a.index.duplicated().any()
    assert a.index.min() == old.index.min()
    # incremental re-run continues from the last stored UTC day; no duplicates
    calls.clear()
    C.download(["BTCUSDT"])
    assert not any("/monthly/" in u and "2017" in u for u in calls)
    assert calls[0].endswith("BTCUSDT-1m-2026-10-23.zip"), calls[:2]
    b = pd.read_parquet(p)
    assert len(b) == len(a) and not b.index.duplicated().any()
    print("crypto ok")


# ---------------------------------------------------------------- cex (ccxt + binance futures)
def test_cex():
    import ccxt
    from lab.data import cex_dl as X
    kr = json.loads((FX / "kraken_ohlc_XBTUSD_1d.json").read_bytes())["result"]["XXBTZUSD"]
    rows = [ccxt.kraken().parse_ohlcv(r) for r in kr]          # ccxt's own parser, offline
    okx = json.loads((FX / "okx_funding_BTC-USDT-SWAP.json").read_bytes())["data"]
    fund = sorted([{"timestamp": int(r["fundingTime"]), "fundingRate": float(r["fundingRate"])} for r in okx],
                  key=lambda r: r["timestamp"])

    # daily candle date = UTC candle date; available = next business day after the NY-evening close
    df = X.candles_frame([{"exchange": "kraken", "pair": "BTC/USD", "ts": r[0], "open": r[1], "high": r[2],
                           "low": r[3], "close": r[4], "volume": r[5]} for r in rows], "1d", 86_400_000,
                         int(pd.Timestamp("2026-10-25 12:00", tz="UTC").timestamp() * 1000))
    df = df.set_index(df["date"].dt.strftime("%Y-%m-%d"))
    assert "2026-10-25" not in df.index and "2026-10-24" in df.index   # still-open candle dropped
    assert df.loc["2026-10-15", "open"] == 81576.5              # old code labelled this 2026-10-14
    assert df.loc["2026-10-15", "available"] == pd.Timestamp("2026-10-16")   # Thu -> Fri
    assert df.loc["2026-10-16", "available"] == pd.Timestamp("2026-10-19")   # Fri -> Mon
    assert df.loc["2026-10-17", "available"] == pd.Timestamp("2026-10-19")   # Sat -> Mon
    assert str(df["ts"].dt.tz) == NY
    h = X.candles_frame([{"exchange": "k", "pair": "p", "ts": int(pd.Timestamp(t, tz=NY).timestamp() * 1000),
                          "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1} for t in ["2026-10-13 08:00", "2026-10-13 08:30"]],
                        "1h", 3_600_000, 10**15)
    assert list(h["available"].dt.strftime("%m-%d")) == ["10-13", "10-14"]   # closes 09:00 vs 09:30

    class Ex:
        markets = {"BTC/USD": {}, "BTC/USDT:USDT": {}}
        has = {"fetchFundingRateHistory": True}
        rateLimit = 0
        parse_timeframe = staticmethod(ccxt.Exchange.parse_timeframe)
        parse8601 = staticmethod(ccxt.Exchange.parse8601)

        def fetch_ohlcv(self, pair, tf, since=None, limit=None):
            return [r for r in rows if r[0] >= since][:4]

        def fetch_funding_rate_history(self, pair, since=None, limit=None):
            return [r for r in fund if r["timestamp"] >= since][:4]
    X._ccxt = lambda name: Ex()

    # legacy daily file from the old code (date one day early, no `available`): migrated on write
    X.CEX_DAILY.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": pd.to_datetime(["2025-12-31"]), "symbol": "kraken:BTC/USD", "exchange": "kraken",
                  "pair": "BTC/USD", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
                 ).to_parquet(X.CEX_DAILY / "2025.parquet", index=False)
    X.ohlcv(["kraken"], ["BTC/USDT"], "1d", "2026-10-13")
    X.ohlcv(["kraken"], ["BTC/USDT"], "1d", None)              # incremental: 3 days before last, overlap
    d26 = pd.read_parquet(X.CEX_DAILY / "2026.parquet")
    assert not d26.duplicated(["symbol", "date"]).any()
    assert pd.Timestamp("2026-01-01") in set(d26["date"])      # legacy Dec 31 row -> UTC Jan 1, new file
    assert not (X.CEX_DAILY / "2025.parquet").exists()
    k = d26[d26.date >= "2026-10-01"].set_index("date")
    # the still-open UTC candle (today) must be dropped; which fixture days count as closed depends on the clock
    today_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    assert k.loc["2026-10-15", "close"] == 82133.7 and k.index.max() < today_utc
    assert d26["available"].notna().all()

    # funding: legacy UTC file + NY-aware new rows, merged without dupes or wipes
    legacy = pd.DataFrame({"exchange": "okx", "pair": "BTC/USDT:USDT", "ts": pd.to_datetime([fund[0]["timestamp"] - 8 * 3600_000], unit="ms", utc=True),
                           "funding_rate": 0.0001})
    legacy.to_parquet(X.OUT / "funding.parquet", index=False)
    X.funding(["okx"], ["BTC/USDT:USDT"], "2026-10-21")
    X.funding(["okx"], ["BTC/USDT:USDT"], None)
    f = pd.read_parquet(X.OUT / "funding.parquet")
    assert len(f) == 1 + len(fund) and not f.duplicated(["exchange", "pair", "ts"]).any()
    assert str(f["ts"].dt.tz) == NY and f["available"].notna().all()
    av = f.set_index(f["ts"].dt.strftime("%m-%d %H:%M"))["available"]
    assert av["10-23 04:00"] == pd.Timestamp("2026-10-23")      # Fri 08:00 UTC = 04:00 ET, pre-open
    assert av["10-23 12:00"] == pd.Timestamp("2026-10-26")      # Fri noon ET -> Mon

    # binance futures archive: metrics by UTC file day + available; monthly funding NY tz; merge
    fx = {f.name: f.read_bytes() for f in FX.glob("BTCUSDT-*")}
    get, calls = _serve(fx)
    http.get = get
    X.binance_derivs(["BTCUSDT"], "2026-09-28", "2026-10-22")
    X.binance_derivs(["BTCUSDT"], "2026-10-22", "2026-10-22")   # overlapping re-run
    X.binance_derivs(["BTCUSDT"], None, "2026-10-22")           # incremental: nothing new
    m = pd.read_parquet(X.OUT / "binance_metrics_daily.parquet")
    assert len(m) == 1 and m["date"].iat[0] == pd.Timestamp("2026-10-22")
    assert m["available"].iat[0] == pd.Timestamp("2026-10-23") and m["n_snapshots"].iat[0] == 24
    assert abs(m["open_interest"].iat[0] - 95879.236) < 1e-6   # last snapshot of the UTC day
    bf = pd.read_parquet(X.OUT / "binance_funding.parquet")
    assert len(bf) == 90 and str(bf["ts"].dt.tz) == NY and not bf.duplicated(["pair", "ts"]).any()
    assert set(bf.columns) == {"exchange", "pair", "ts", "funding_rate", "available"}
    print("cex ok")


if __name__ == "__main__":
    test_databento()
    test_massive()
    test_crypto()
    test_cex()
    print("ok")
