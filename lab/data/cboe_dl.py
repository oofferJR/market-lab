"""Cboe volatility / correlation / skew index histories and daily put-call ratios (free, no key).

  * Index histories: https://cdn.cboe.com/api/global/us_indices/daily_prices/<NAME>_History.csv
    (307 -> cdn-api.cboe.com). Full history in one small CSV per index, either
    DATE,OPEN,HIGH,LOW,CLOSE or DATE,<NAME>. Verified 2026-10-25 for every name in INDICES
    (VXSPX, VOLI, COR9D, VXIWM, VXXLE, TYVIX, SRVIX answer 403 = not published there).
    Daily close values: available = date + 1 business day.
  * Put/call ratios and volumes (Cboe Options Exchange only, not all US exchanges):
      - archive CSVs (immutable, end 2019-10-04): cdn.cboe.com/resources/options/
        volume_and_call_put_ratios/{totalpc,equitypc,indexpc,etppc,spxpc,vixpc}.csv
        (total/equity/index/etp from 2006-11-01, spx from 2010-07-06, vix from 2006-02-24)
      - daily JSON from 2019-10-07: cdn.cboe.com/data/us/options/market_statistics/daily/
        <YYYY-MM-DD>_daily_options (volume AND open interest by call/put; 403 on holidays).
    Volumes may be preliminary on the day; the last 7 days are re-fetched every run.
    available = date + 1 business day. The archive's "spx" may be SPX only or SPX+SPXW
    (Cboe does not say); the daily JSON is explicitly SPX + SPXW.

Outputs (data/lake/macro/, upserted):
  cboe_indices.parquet  series, date, open, high, low, close, available
  putcall.parquet       product (total, equity, index, etp, vix, spx), date, calls, puts, total,
                        pc_ratio, call_oi, put_oi, total_oi (OI only from 2019-10-07), source, available

Usage:  python -m lab.data.cboe_dl [--since YYYY-MM-DD] [--only indices putcall]
"""
from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from lab import config
from lab.data import http, store

BDAY = pd.offsets.BDay()
RAW = config.RAW / "cboe"
IDX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
PC_ARCHIVE = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{}.csv"
PC_DAILY = "https://cdn.cboe.com/data/us/options/market_statistics/daily/{:%Y-%m-%d}_daily_options"
DAILY_START = pd.Timestamp("2019-10-07")

INDICES = {
    # S&P 500 implied vol term structure
    "VIX1D": "1-day SPX implied vol", "VIX9D": "9-day SPX implied vol", "VIX": "30-day SPX implied vol",
    "VIX3M": "3-month SPX implied vol", "VIX6M": "6-month SPX implied vol", "VIX1Y": "1-year SPX implied vol",
    "VIXMO": "VIX month-end variant", "VVIX": "vol of VIX", "SKEW": "SPX tail skew",
    # other equity indexes / single stocks
    "VXN": "Nasdaq-100 vol", "RVX": "Russell 2000 vol", "VXD": "Dow vol", "VXEEM": "emerging markets ETF vol",
    "VXEFA": "EAFE ETF vol", "VXEWZ": "Brazil ETF vol", "VXFXI": "China ETF vol", "VXSMH": "semiconductor ETF vol",
    "VXAPL": "Apple vol", "VXAZN": "Amazon vol", "VXGOG": "Google vol", "VXGS": "Goldman vol", "VXIBM": "IBM vol",
    # cross-asset
    "OVX": "crude oil ETF vol", "GVZ": "gold ETF vol", "VXSLV": "silver ETF vol", "VXGDX": "gold miners ETF vol",
    "VXTLT": "20y+ Treasury ETF vol", "VXHYG": "high-yield ETF vol",
    # correlation / dispersion
    "COR1M": "1-month implied correlation", "COR3M": "3-month implied correlation",
    "COR10D": "10-day implied correlation", "COR30D": "30-day implied correlation",
    "COR90D": "90-day implied correlation", "DSPX": "S&P 500 dispersion", "VIXEQ": "S&P 500 constituent vol",
    # option-strategy benchmarks
    "BXM": "SPX buy-write index", "PUT": "SPX put-write index",
}

PC_FILES = {"total": "totalpc", "equity": "equitypc", "index": "indexpc", "etp": "etppc", "spx": "spxpc", "vix": "vixpc"}
PC_JSON = {"SUM OF ALL PRODUCTS": "total", "EQUITY OPTIONS": "equity", "INDEX OPTIONS": "index",
           "EXCHANGE TRADED PRODUCTS": "etp", "CBOE VOLATILITY INDEX (VIX)": "vix", "SPX + SPXW": "spx"}
PC_RATIO = {"TOTAL PUT/CALL RATIO": "total", "EQUITY PUT/CALL RATIO": "equity", "INDEX PUT/CALL RATIO": "index",
            "EXCHANGE TRADED PRODUCTS PUT/CALL RATIO": "etp", "CBOE VOLATILITY INDEX (VIX) PUT/CALL RATIO": "vix",
            "SPX + SPXW PUT/CALL RATIO": "spx"}
PC_COLS = ["product", "date", "calls", "puts", "total", "pc_ratio", "call_oi", "put_oi", "total_oi", "source", "available"]


# ---------------------------------------------------------------- index histories
def parse_index(raw: bytes, name: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df.columns:
        raise RuntimeError(f"Cboe {name}: unexpected header {list(df.columns)}")
    if "close" not in df.columns:                          # DATE,<NAME> single-value files
        other = [c for c in df.columns if c != "date"]
        df = df.rename(columns={other[0]: "close"})
    for c in ("open", "high", "low"):
        if c not in df.columns:
            df[c] = df["close"]
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df["series"] = name
    df["available"] = df["date"] + BDAY
    return df[["series", "date", "open", "high", "low", "close", "available"]].drop_duplicates(["series", "date"], keep="last")


def indices(names=None) -> pd.DataFrame:
    frames, bad = [], []
    for n in names or INDICES:
        try:
            raw = http.get(IDX_URL.format(n), cache=RAW / "indices" / f"{n}.csv", max_age_days=0.5, min_interval=0.2)
            frames.append(parse_index(raw, n))
        except Exception as e:
            bad.append(f"{n} ({str(e)[:60]})")
    if bad:
        print(f"  cboe indices failed: {', '.join(bad)}")
    if not frames:
        raise RuntimeError("no Cboe index history downloaded")
    df = pd.concat(frames, ignore_index=True)
    return store.upsert(config.MACRO / "cboe_indices.parquet", df, keys=["series", "date"], sort=["series", "date"])


# ---------------------------------------------------------------- put/call
def parse_pc_archive(raw: bytes, product: str) -> pd.DataFrame:
    lines = raw.decode("latin-1").splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.strip().lower().startswith("date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), skipinitialspace=True)
    ren = {}
    for c in df.columns:
        lc = c.strip().lower()
        if lc == "date":
            ren[c] = "date"
        elif "ratio" in lc:
            ren[c] = "pc_ratio"
        elif "total" in lc:
            ren[c] = "total"
        elif "call" in lc:
            ren[c] = "calls"
        elif "put" in lc:
            ren[c] = "puts"
    df = df.rename(columns=ren)
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["date"])
    for c in ("calls", "puts", "total", "pc_ratio"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["product"] = product
    df["source"] = "cboe_archive"
    for c in ("call_oi", "put_oi", "total_oi"):
        df[c] = float("nan")
    df["available"] = df["date"] + BDAY
    return df[PC_COLS]


def parse_pc_daily(raw: bytes, day) -> pd.DataFrame:
    d = json.loads(raw)
    ratios = {PC_RATIO[r["name"]]: pd.to_numeric(r["value"], errors="coerce") for r in d.get("ratios", []) if r.get("name") in PC_RATIO}
    rows = []
    for key, product in PC_JSON.items():
        if key not in d:
            continue
        vol = next((x for x in d[key] if x.get("name") == "VOLUME"), {})
        oi = next((x for x in d[key] if x.get("name") == "OPEN INTEREST"), {})
        calls, puts = vol.get("call"), vol.get("put")
        pc = ratios.get(product)
        if pc is None and calls:
            pc = round(puts / calls, 2)
        rows.append({"product": product, "date": pd.Timestamp(day), "calls": calls, "puts": puts, "total": vol.get("total"),
                     "pc_ratio": pc, "call_oi": oi.get("call"), "put_oi": oi.get("put"), "total_oi": oi.get("total"),
                     "source": "cboe_daily"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("calls", "puts", "total", "pc_ratio", "call_oi", "put_oi", "total_oi"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["available"] = df["date"] + BDAY
    return df[PC_COLS]


def _fetch_day(day: pd.Timestamp, today: pd.Timestamp) -> bytes | None:
    path = RAW / "pc_daily" / f"{day:%Y-%m-%d}.json"
    age = None if day < today - pd.Timedelta(days=7) else 0.25     # recent days may be preliminary
    try:
        return http.get(PC_DAILY.format(day), cache=path, max_age_days=age, retries=1, timeout=30)
    except Exception as e:
        if "403" in str(e) or "404" in str(e):
            return None                                             # holiday / not published yet
        try:
            return http.get(PC_DAILY.format(day), cache=path, max_age_days=age, retries=3, timeout=30)
        except Exception as e2:
            print(f"  cboe put/call {day:%Y-%m-%d}: {e2}")
            return None


def putcall(since: str | None = None, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or date.today()).normalize()
    frames = []
    if since is None:
        for product, fname in PC_FILES.items():
            try:
                raw = http.get(PC_ARCHIVE.format(fname), cache=RAW / "pc_archive" / f"{fname}.csv", min_interval=0.2)
                frames.append(parse_pc_archive(raw, product))
            except Exception as e:
                print(f"  cboe put/call archive {fname}: FAILED ({e})")
    start = DAILY_START if since is None else max(DAILY_START, pd.Timestamp(since) - pd.Timedelta(days=10))
    days = pd.bdate_range(start, today)
    missing_file = RAW / "pc_daily" / "_missing.json"
    known_missing = set(json.loads(missing_file.read_text())) if missing_file.exists() else set()
    days = [d for d in days if f"{d:%Y-%m-%d}" not in known_missing]
    with ThreadPoolExecutor(6) as ex:
        blobs = list(ex.map(lambda d: _fetch_day(d, today), days))
    for d, b in zip(days, blobs):
        if b is None:
            if d < today - pd.Timedelta(days=10):
                known_missing.add(f"{d:%Y-%m-%d}")
            continue
        frames.append(parse_pc_daily(b, d))
    missing_file.parent.mkdir(parents=True, exist_ok=True)
    missing_file.write_text(json.dumps(sorted(known_missing)))
    frames = [f for f in frames if len(f)]
    if not frames:
        raise RuntimeError("no Cboe put/call data downloaded")
    df = pd.concat(frames, ignore_index=True)
    return store.upsert(config.MACRO / "putcall.parquet", df, keys=["product", "date"], sort=["product", "date"])


def run(since: str | None = None, only=None) -> dict:
    out = {}
    for name, fn in [("indices", lambda: indices()), ("putcall", lambda: putcall(since))]:
        if only and name not in only:
            continue
        try:
            df = fn()
            out[name] = f"{len(df):,} rows, {df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}"
        except Exception as e:
            out[name] = f"FAILED ({e})"
        print(f"  cboe {name}: {out[name]}")
    if all(v.startswith("FAILED") for v in out.values()):
        raise RuntimeError(f"cboe: {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since")
    ap.add_argument("--only", nargs="*", choices=["indices", "putcall"])
    a = ap.parse_args()
    run(a.since, a.only)


if __name__ == "__main__":
    main()
