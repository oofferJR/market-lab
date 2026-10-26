"""Cboe VIX futures (VX): daily settlement history per contract + a daily term-structure
table (F1/F2/F3, 30-day constant maturity, contango/backwardation). Free, no key.

    python -m lab.data.vx_dl                      # full history (2004 -> today), ~270 small csvs
    python -m lab.data.vx_dl --since 2026-09-01   # only contracts expiring on/after that date
    python -m lab.data.vx_dl --weeklies           # also store the weekly VX contracts (flagged)

Sources (verified live 2026-10):
  * Cboe product list (JSON, what the cboe.com historical-data page calls):
      https://www-api.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/
    -> {year: [{expire_date, duration_type M|W, path}]}, years 2013 onwards only.
  * per-expiry csv:  https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_YYYY-MM-DD.csv
    (ISO dates). In these files Settle is 0 for trade dates before ~mid-2013.
  * legacy archive:  https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{F..Z}{yy}_VX.csv
    (M/D/YYYY dates, real settles) covering May-2004 .. Aug-2014 expiries. Used for every
    monthly contract it has; the product list fills the rest. Before 2007-03-26 VX traded on
    10x VIX (VXB); those prices are divided by 10 so the whole history is in VIX points.
  Both formats share the header: Trade Date,Futures,Open,High,Low,Close,Settle,Change,
  Total Volume,EFP,Open Interest.

Tables (lake domain: macro):
  macro/vx_contracts.parquet  one row per (date, expiry). date = trade date. open/high/low/close
      (NaN when nothing traded), settle (NaN when Cboe shows 0), volume, efp, open_interest,
      days_to_expiry (calendar), weekly flag, contract label, source, available.
  macro/vx_curve.parquet      one row per trade date, monthly contracts only. f1/f2/f3 = settle
      (close if settle missing) of the 1st/2nd/3rd monthly contract with expiry > date, so on
      the F1 expiry day F1 is already the next contract. vx_30d = linear interpolation in
      calendar days to 30 days (flat F1 when F1 is >= 30 days out), f2_f1_ratio, slope_f2_f1 =
      f2 - f1, term_inverted = f1 > f2, roll = F1 contract changed vs the previous row.
  available = trade date + 1 business day (settlement is ~15:15 ET, after the open).
"""
from __future__ import annotations

import argparse
import io
import json
from datetime import date

import pandas as pd
import requests

from lab import config
from lab.data import http
from lab.data.store import upsert

LIST_URL = "https://www-api.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/"
CDN = "https://cdn.cboe.com/"
ARCHIVE = "https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{code}_VX.csv"
MONTH_CODES = "FGHJKMNQUVXZ"
ARCHIVE_YEARS = range(2004, 2015)          # archive has May-2004 .. Aug-2014 expiries
RESCALE = pd.Timestamp("2007-03-26")       # VX moved from 10x VIX to 1x VIX on this date
RAW = config.RAW / "cboe_vx"
CONTRACTS = config.MACRO / "vx_contracts.parquet"
CURVE = config.MACRO / "vx_curve.parquet"
COLS = {"Trade Date": "date", "Futures": "contract", "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Settle": "settle", "Total Volume": "volume", "EFP": "efp", "Open Interest": "open_interest"}
PX = ["open", "high", "low", "close", "settle"]


def parse_csv(raw: bytes, expiry=None, weekly: bool = False, source: str = "cdn") -> pd.DataFrame:
    """One Cboe VX csv (either format) -> standardized rows. `expiry` defaults to the last
    trade date in the file (the final-settlement row)."""
    text = raw.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("Trade Date")), None)
    if start is None:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str).rename(columns=lambda c: c.strip())
    df = df[[c for c in COLS if c in df.columns]].rename(columns=COLS)
    df = df.dropna(subset=["date"])
    d = df["date"].str.strip()
    iso = d.str.match(r"^\d{4}-\d{2}-\d{2}$")
    df["date"] = pd.to_datetime(d.where(iso), format="%Y-%m-%d", errors="coerce").fillna(
        pd.to_datetime(d.where(~iso), format="%m/%d/%Y", errors="coerce"))
    df = df.dropna(subset=["date"])
    for c in PX + ["volume", "efp", "open_interest"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce") if c in df else float("nan")
    if df.empty:
        return pd.DataFrame()
    # VXB era: prices were 10x VIX. Guard on level so already-rescaled data is left alone.
    old = (df["date"] < RESCALE) & (df[["settle", "close", "high"]].max(axis=1) > 50)
    df.loc[old, PX] = df.loc[old, PX] / 10
    df["settle"] = df["settle"].where(df["settle"] > 0)
    no_trade = df["volume"].fillna(0) <= 0
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].where((df[c] > 0) & ~no_trade)
    # pre-listing placeholder rows: nothing at all
    df = df[df["settle"].notna() | df["close"].notna() | (df["open_interest"].fillna(0) > 0)]
    if df.empty:
        return pd.DataFrame()
    exp = pd.Timestamp(expiry) if expiry is not None else df["date"].max()
    df["expiry"] = exp
    df = df[df["date"] <= exp]
    df["days_to_expiry"] = (df["expiry"] - df["date"]).dt.days.astype("int64")
    df["weekly"] = bool(weekly)
    df["contract"] = df["contract"].astype(str).str.strip()
    df["source"] = source
    df["available"] = df["date"] + pd.offsets.BDay(1)
    for c in ["volume", "efp", "open_interest"]:
        df[c] = df[c].fillna(0).astype("int64")
    return df[["date", "expiry", "contract", "weekly"] + PX +
              ["volume", "efp", "open_interest", "days_to_expiry", "source", "available"]].reset_index(drop=True)


def product_list() -> pd.DataFrame:
    raw = http.get(LIST_URL, cache=RAW / "product_list_VX.json", max_age_days=0.5, min_interval=0.2)
    rows = [r for v in json.loads(raw).values() for r in v if r.get("futures_root", "VX") == "VX"]
    pl = pd.DataFrame(rows)
    pl["expiry"] = pd.to_datetime(pl["expire_date"])
    pl["weekly"] = pl["duration_type"].eq("W")
    return pl[["expiry", "weekly", "path", "product_display"]].drop_duplicates("expiry").sort_values("expiry")


def _fetch(url, cache, immutable):
    return http.get(url, cache=cache, max_age_days=None if immutable else 0.5, min_interval=0.2, retries=3)


def _missing(e: Exception) -> bool:
    s = str(e)
    return "403" in s or "404" in s


def download(since: str | None = None, weeklies: bool = False, archive_years=ARCHIVE_YEARS) -> pd.DataFrame:
    today = pd.Timestamp(date.today())
    since_ts = pd.Timestamp(since) if since else None
    old = pd.read_parquet(CONTRACTS) if CONTRACTS.exists() else pd.DataFrame()
    done, have_month = set(), set()
    if len(old):        # expiries already complete (final-settlement row stored and in the past)
        last = old.groupby("expiry")["date"].max()
        done = {e for e, d in last.items() if d >= e and e < today}
        have_month = {(e.year, e.month) for e in done
                      if not old.loc[old["expiry"] == e, "weekly"].any()}
    frames, got_month = [], set(have_month)

    # 1) legacy archive (monthly only, real settles back to 2004)
    for y in archive_years:
        for m, mc in enumerate(MONTH_CODES, start=1):
            month_end = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
            if (y, m) in have_month or month_end > today + pd.Timedelta(days=400):
                continue
            if since_ts is not None and month_end < since_ts:
                continue
            code = f"{mc}{y % 100:02d}"
            cache = RAW / "archive" / f"CFE_{code}_VX.csv"
            marker = cache.with_suffix(".missing")
            if marker.exists():
                continue
            try:
                raw = _fetch(ARCHIVE.format(code=code), cache, immutable=month_end < today - pd.Timedelta(days=7))
            except Exception as e:
                if _missing(e):
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text("not in Cboe archive")
                else:
                    print(f"  archive {code}: {e}")
                continue
            df = parse_csv(raw, source="archive")
            if df.empty:
                continue
            exp = df["expiry"].iloc[0]
            if exp >= today:          # still trading: last row is not the expiry -> let the cdn file handle it
                continue
            frames.append(df)
            got_month.add((exp.year, exp.month))
            print(f"  archive {code}: {len(df)} rows, expiry {exp.date()}")

    # 2) current per-expiry files from the product list
    try:
        pl = product_list()
    except Exception as e:
        print(f"  product list: {e}")
        pl = pd.DataFrame(columns=["expiry", "weekly", "path"])
    for r in pl.itertuples():
        if r.weekly and not weeklies:
            continue
        if r.expiry in done or (not r.weekly and (r.expiry.year, r.expiry.month) in got_month):
            continue
        if since_ts is not None and r.expiry < since_ts:
            continue
        url = CDN + r.path.lstrip("/")
        try:
            raw = _fetch(url, RAW / "VX" / f"VX_{r.expiry.date()}.csv",
                         immutable=r.expiry < today - pd.Timedelta(days=3))
        except Exception as e:
            print(f"  {r.expiry.date()}: {e}")
            continue
        df = parse_csv(raw, expiry=r.expiry, weekly=r.weekly, source="cdn")
        if len(df):
            frames.append(df)
            print(f"  VX {r.expiry.date()}{' (weekly)' if r.weekly else ''}: {len(df)} rows")

    if frames:
        new = pd.concat(frames, ignore_index=True)
        allc = upsert(CONTRACTS, new, keys=["date", "expiry"], sort=["date", "expiry"])
        print(f"  vx_contracts: +{len(new):,} rows -> {len(allc):,}")
    elif CONTRACTS.exists():
        allc = pd.read_parquet(CONTRACTS)
    else:
        print("  no VX data")
        return pd.DataFrame()
    curve = build_curve(allc)
    if since_ts is not None:
        curve = curve[curve["date"] >= since_ts]
    if len(curve):
        out = upsert(CURVE, curve, keys=["date"], sort=["date"])
        print(f"  vx_curve: {len(out):,} days ({out['date'].min().date()} .. {out['date'].max().date()})")
    return allc


def _cm30(dtes, pxs, target=30):
    pts = [(d, p) for d, p in zip(dtes, pxs) if pd.notna(d) and pd.notna(p)]
    if not pts:
        return float("nan")
    if target <= pts[0][0]:
        return pts[0][1]
    for (d0, p0), (d1, p1) in zip(pts, pts[1:]):
        if d0 <= target <= d1:
            w = (d1 - target) / (d1 - d0) if d1 != d0 else 1.0
            return w * p0 + (1 - w) * p1
    return float("nan")


def build_curve(contracts: pd.DataFrame) -> pd.DataFrame:
    """Daily F1/F2/F3 + 30-day constant maturity from monthly contracts with expiry > date."""
    m = contracts[~contracts["weekly"].astype(bool) & (contracts["expiry"] > contracts["date"])].copy()
    m["px"] = m["settle"].fillna(m["close"])
    m = m[m["px"] > 0].sort_values(["date", "expiry"])
    if m.empty:
        return pd.DataFrame()
    m["n"] = m.groupby("date").cumcount() + 1
    m = m[m["n"] <= 4]
    wide = m.pivot(index="date", columns="n", values=["px", "expiry", "days_to_expiry"])
    out = pd.DataFrame(index=wide.index)
    for k in (1, 2, 3):
        out[f"f{k}"] = wide[("px", k)] if ("px", k) in wide else float("nan")
        out[f"f{k}_expiry"] = pd.to_datetime(wide[("expiry", k)]) if ("expiry", k) in wide else pd.NaT
        out[f"f{k}_dte"] = wide[("days_to_expiry", k)] if ("days_to_expiry", k) in wide else float("nan")
    ks = [k for k in (1, 2, 3, 4) if ("px", k) in wide]
    out["vx_30d"] = [_cm30([wide[("days_to_expiry", k)].iloc[i] for k in ks], [wide[("px", k)].iloc[i] for k in ks])
                     for i in range(len(wide))]
    out["f2_f1_ratio"] = out["f2"] / out["f1"]
    out["slope_f2_f1"] = out["f2"] - out["f1"]
    out["term_inverted"] = (out["f1"] > out["f2"]) & out["f2"].notna()
    out = out.reset_index()
    out["roll"] = out["f1_expiry"].ne(out["f1_expiry"].shift()) & out.index.to_series().gt(0)
    out["available"] = out["date"] + pd.offsets.BDay(1)
    for k in (1, 2, 3):
        out[f"f{k}_dte"] = out[f"f{k}_dte"].astype("float64")
        out[f"f{k}"] = out[f"f{k}"].astype("float64")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="only contracts expiring on/after YYYY-MM-DD (curve rebuilt from that date)")
    ap.add_argument("--weeklies", action="store_true", help="also store weekly VX contracts (weekly=True)")
    a = ap.parse_args()
    download(a.since, a.weeklies)


if __name__ == "__main__":
    main()
