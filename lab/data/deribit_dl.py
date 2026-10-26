"""Deribit public API (no key): crypto implied vol, funding and option-chain snapshots.

Endpoints (https://www.deribit.com/api/v2/public/, verified 2026-10-25):
  get_volatility_index_data   DVOL (30-day implied vol index) candles; BTC from 2021-03,
                              ETH similar. resolution 1D and 3600 (hourly). Paged backwards
                              with `continuation`.
  get_historical_volatility   Deribit's hourly realised vol, ONLY the last ~16 days per call:
                              history accumulates from the first run.
  get_funding_rate_history    perpetual funding per hour (interest_1h actual accrual, interest_8h
                              = 8h-equivalent rate), max 744 rows per call; BTC-PERPETUAL from 2019-04.
  get_book_summary_by_currency (kind=option)  per-instrument mark IV, bid/ask, OI, volume NOW.
                              Point-in-time: one snapshot per run (fetched_at); run daily and
                              they accumulate. No history is available from this endpoint.
  get_instruments             live expiries (options and futures) -> expiry calendar.

`available` = first NY session date whose 09:30 open is after the moment the value was final
(candle close, funding timestamp, snapshot time).

Outputs (data/lake/deribit/, upserted):
  dvol.parquet          currency, resolution (1d|1h), ts (candle open, NY), open, high, low, close, available
  hist_vol.parquet      currency, ts (NY), hv (annualised %, Deribit's calc), available
  funding.parquet       exchange, pair (=instrument), ts (NY), funding_rate (= interest_8h), interest_1h,
                        interest_8h, index_price, available
  option_snapshots/<YYYY-MM>.parquet  fetched_at (NY), date, currency, instrument, expiry (NY), strike,
                        cp, mark_iv, mark_price, bid, ask, mid, underlying_price, underlying_index,
                        open_interest, volume, volume_usd, available
  expiries.parquet      currency, kind, expiry (NY), expiry_date (UTC date), n_instruments,
                        first_seen, last_seen

Usage:  python -m lab.data.deribit_dl [--since YYYY-MM-DD] [--only dvol hv funding options]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from lab import config
from lab.data import http, store

API = "https://www.deribit.com/api/v2/public/"
DOMAIN = config.LAKE / "deribit"
BDAY = pd.offsets.BDay()
CURRENCIES = ["BTC", "ETH"]
PERPS = ["BTC-PERPETUAL", "ETH-PERPETUAL"]
DVOL_START = pd.Timestamp("2021-03-01", tz="UTC")
FUNDING_START = pd.Timestamp("2019-04-01", tz="UTC")
RES = {"1d": ("1D", pd.Timedelta(days=1)), "1h": ("3600", pd.Timedelta(hours=1))}


def _call(method: str, **params):
    blob = http.get(API + method, params=params, min_interval=0.12, timeout=60)
    d = json.loads(blob)
    if "error" in d:
        raise RuntimeError(f"deribit {method}: {d['error']}")
    return d["result"]


def _ms(t) -> int:
    return int(pd.Timestamp(t).timestamp() * 1000)


def _ny(ms) -> pd.Series:
    return pd.to_datetime(pd.Series(ms, dtype="float64"), unit="ms", utc=True).dt.tz_convert(config.TZ)


def available_after(ts: pd.Series) -> pd.Series:
    """first NY session date whose 09:30 open is after each (tz-aware) moment."""
    t = pd.to_datetime(ts).dt.tz_convert(config.TZ)
    d = t.dt.tz_localize(None).dt.normalize()
    before_open = (t.dt.hour * 60 + t.dt.minute < 570) & (d.dt.day_of_week < 5)
    out = d.where(before_open, d + BDAY)
    return out.astype("datetime64[us]")


def _last_ts(path, col="ts", **eq) -> pd.Timestamp | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    for k, v in eq.items():
        df = df[df[k] == v]
    return None if df.empty else pd.Timestamp(df[col].max())


def _start(since, last, default):
    if since is not None:
        return pd.Timestamp(since, tz="UTC")
    if last is not None:
        return last.tz_convert("UTC") - pd.Timedelta(days=2)
    return default


# ---------------------------------------------------------------- DVOL
def parse_dvol(rows: list, currency: str, resolution: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close"])
    if df.empty:
        return df
    df["ts"] = _ny(df["ms"])
    df["currency"], df["resolution"] = currency, resolution
    df["available"] = available_after(df["ts"] + RES[resolution][1])
    return df.drop(columns="ms").drop_duplicates(["currency", "resolution", "ts"])[
        ["currency", "resolution", "ts", "open", "high", "low", "close", "available"]]


def dvol(since=None, now=None) -> pd.DataFrame:
    path = DOMAIN / "dvol.parquet"
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    frames = []
    for cur in CURRENCIES:
        for res, (code, _) in RES.items():
            start = _start(since, _last_ts(path, currency=cur, resolution=res), DVOL_START)
            end, rows = _ms(now), []
            for _ in range(200):
                r = _call("get_volatility_index_data", currency=cur, start_timestamp=_ms(start),
                          end_timestamp=end, resolution=code)
                rows += r.get("data", [])
                cont = r.get("continuation")
                if not cont or not r.get("data") or cont <= _ms(start) or cont >= end:
                    break
                end = cont
            frames.append(parse_dvol(rows, cur, res))
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    return store.upsert(path, df, keys=["currency", "resolution", "ts"], sort=["currency", "resolution", "ts"])


# ---------------------------------------------------------------- historical vol
def parse_hv(rows: list, currency: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ms", "hv"])
    df["ts"] = _ny(df["ms"])
    df["currency"] = currency
    df["available"] = available_after(df["ts"])
    return df.drop_duplicates(["currency", "ts"], keep="last")[["currency", "ts", "hv", "available"]]


def hist_vol() -> pd.DataFrame:
    df = pd.concat([parse_hv(_call("get_historical_volatility", currency=c), c) for c in CURRENCIES], ignore_index=True)
    return store.upsert(DOMAIN / "hist_vol.parquet", df, keys=["currency", "ts"], sort=["currency", "ts"])


# ---------------------------------------------------------------- funding
def parse_funding(rows: list, instrument: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = _ny(df["timestamp"])
    df["exchange"], df["pair"] = "deribit", instrument
    df["funding_rate"] = df["interest_8h"]
    df["available"] = available_after(df["ts"])
    return df.drop_duplicates(["pair", "ts"])[["exchange", "pair", "ts", "funding_rate", "interest_1h", "interest_8h",
                                               "index_price", "available"]]


def funding(since=None, now=None) -> pd.DataFrame:
    path = DOMAIN / "funding.parquet"
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    frames = []
    for inst in PERPS:
        t = _start(since, _last_ts(path, pair=inst), FUNDING_START)
        while t < now:
            e = min(t + pd.Timedelta(days=30), now)
            frames.append(parse_funding(_call("get_funding_rate_history", instrument_name=inst,
                                              start_timestamp=_ms(t), end_timestamp=_ms(e)), inst))
            t = e
    frames = [f for f in frames if len(f)]
    if not frames:
        raise RuntimeError("deribit funding: no rows returned")
    return store.upsert(path, pd.concat(frames, ignore_index=True), keys=["pair", "ts"], sort=["pair", "ts"])


# ---------------------------------------------------------------- option snapshots + expiries
def parse_book(rows: list, instruments: list, currency: str, fetched_at: pd.Timestamp) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    meta = pd.DataFrame(instruments or [], columns=["instrument_name", "expiration_timestamp", "strike", "option_type"])
    df = df.merge(meta, on="instrument_name", how="left")
    parts = df["instrument_name"].str.split("-", expand=True)            # BTC-27NOV26-73000-P fallback
    from_name = pd.to_datetime(parts[1], format="%d%b%y", errors="coerce") + pd.Timedelta(hours=8)   # 08:00 UTC expiry
    exp_ms = pd.to_numeric(df["expiration_timestamp"], errors="coerce").fillna(
        (from_name - pd.Timestamp("1970-01-01")) / pd.Timedelta(milliseconds=1))
    out = pd.DataFrame({
        "fetched_at": fetched_at, "date": fetched_at.tz_localize(None).normalize(), "currency": currency,
        "instrument": df["instrument_name"], "expiry": _ny(exp_ms.values).set_axis(df.index),
        "strike": df["strike"].fillna(pd.to_numeric(parts[2], errors="coerce")).astype(float),
        "cp": df["option_type"].map({"call": "C", "put": "P"}).fillna(parts[3]),
        "mark_iv": df.get("mark_iv"), "mark_price": df.get("mark_price"), "bid": df.get("bid_price"),
        "ask": df.get("ask_price"), "mid": df.get("mid_price"), "underlying_price": df.get("underlying_price"),
        "underlying_index": df.get("underlying_index"), "open_interest": df.get("open_interest"),
        "volume": df.get("volume"), "volume_usd": df.get("volume_usd")})
    for c in ("mark_iv", "mark_price", "bid", "ask", "mid", "underlying_price", "open_interest", "volume", "volume_usd"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["date"] = out["date"].astype("datetime64[us]")
    out["available"] = available_after(pd.Series([fetched_at] * len(out)))
    return out


def parse_expiries(instruments: list, currency: str, kind: str, seen: pd.Timestamp) -> pd.DataFrame:
    df = pd.DataFrame(instruments)
    if df.empty:
        return df
    g = df.groupby("expiration_timestamp").size().rename("n_instruments").reset_index()
    g = g[g["expiration_timestamp"] < 32503680000000]                     # perpetuals carry a far-future stamp
    g["expiry"] = _ny(g["expiration_timestamp"].values).set_axis(g.index)
    g["expiry_date"] = pd.to_datetime(g["expiration_timestamp"], unit="ms").dt.normalize().astype("datetime64[us]")
    g["currency"], g["kind"] = currency, kind
    g["first_seen"] = g["last_seen"] = seen.tz_localize(None).normalize()
    for c in ("first_seen", "last_seen"):
        g[c] = g[c].astype("datetime64[us]")
    return g[["currency", "kind", "expiry", "expiry_date", "n_instruments", "first_seen", "last_seen"]]


def options(now=None) -> pd.DataFrame:
    fetched = pd.Timestamp(now or pd.Timestamp.now(tz=config.TZ)).tz_convert(config.TZ).floor("s")
    snaps, exps = [], []
    for cur in CURRENCIES:
        inst = _call("get_instruments", currency=cur, kind="option", expired="false")
        book = _call("get_book_summary_by_currency", currency=cur, kind="option")
        snaps.append(parse_book(book, inst, cur, fetched))
        exps.append(parse_expiries(inst, cur, "option", fetched))
        exps.append(parse_expiries(_call("get_instruments", currency=cur, kind="future", expired="false"), cur, "future", fetched))
    snap = pd.concat([s for s in snaps if len(s)], ignore_index=True)
    store.upsert(DOMAIN / "option_snapshots" / f"{fetched:%Y-%m}.parquet", snap, keys=["fetched_at", "instrument"],
                 sort=["fetched_at", "instrument"])
    ex = pd.concat([e for e in exps if len(e)], ignore_index=True)
    path = DOMAIN / "expiries.parquet"
    if path.exists():                                                     # keep the first time an expiry was listed
        old = pd.read_parquet(path)[["currency", "kind", "expiry", "first_seen"]]
        ex = ex.merge(old, on=["currency", "kind", "expiry"], how="left", suffixes=("", "_old"))
        ex["first_seen"] = ex[["first_seen", "first_seen_old"]].min(axis=1).astype("datetime64[us]")
        ex = ex.drop(columns="first_seen_old")
    store.upsert(path, ex, keys=["currency", "kind", "expiry"], sort=["currency", "kind", "expiry"])
    return snap


def run(since=None, only=None) -> dict:
    steps = {"dvol": lambda: dvol(since), "hv": hist_vol, "funding": lambda: funding(since), "options": options}
    out = {}
    for k, fn in steps.items():
        if only and k not in only:
            continue
        try:
            out[k] = f"{len(fn()):,} rows"
        except Exception as e:
            out[k] = f"FAILED ({e})"
        print(f"  deribit {k}: {out[k]}")
    if all(v.startswith("FAILED") for v in out.values()):
        raise RuntimeError(f"deribit: {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since")
    ap.add_argument("--only", nargs="*", choices=["dvol", "hv", "funding", "options"])
    a = ap.parse_args()
    run(a.since, a.only)


if __name__ == "__main__":
    main()
