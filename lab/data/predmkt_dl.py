"""Prediction markets: Kalshi and Polymarket. Public market data, no keys.

Why: market-implied probabilities of Fed moves, CPI prints, elections, wars, shutdowns
become daily columns you can line up against ES, oil, BTC. "The market priced a 70% cut
chance and ES did X" is a question you can now ask.

    python -m lab.data.predmkt_dl kalshi --series KXFED KXCPI KXGDP        # chosen series
    python -m lab.data.predmkt_dl kalshi --discover tariff fed              # series matching keywords
    python -m lab.data.predmkt_dl kalshi --discover                         # list all series
    python -m lab.data.predmkt_dl polymarket --query "fed rate" "recession" "iran" --closed

Output (lake/predmkt/):
  markets.parquet   one row per market: venue, id, title, event, open/close time, volume,
                    final_result, settled_ts, settled_date, final_available.
                    final_result is the SETTLEMENT OUTCOME (Kalshi `result`, Polymarket final
                    outcomePrices). It is only knowable from `final_available` on; never use it
                    as a feature on rows dated before that.
  prices.parquet    daily implied probability per market (0-1): venue, id, ts, date,
                    available, prob, prob_src, yes_bid, yes_ask, volume, open_interest.

Point-in-time:
  Kalshi daily candles end at 04:00 UTC = 00:00 ET, so the candle with end_period_ts on
  D+1 00:00 ET describes NY day D: date = NY date of (end_period_ts - 1s).
  Polymarket daily points sit at ~00:00 UTC = 19:00/20:00 ET of the previous NY day:
  date = NY date of ts.
  available = first NY business day whose 09:30 open is after the observation instant
  (for daily points: the next business day after `date`).

Kalshi splits data into a live tier and a historical tier: markets that settled before
GET /historical/cutoff -> market_settled_ts are only served by /historical/markets and
/historical/markets/{ticker}/candlesticks. Both tiers are read here.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from lab import config
from lab.data import http, store

OUT = config.LAKE / "predmkt"
OUT.mkdir(parents=True, exist_ok=True)
# docs.kalshi.com lists external-api.kalshi.com as the production Trade API server and
# api.elections.kalshi.com as "also supported"; both serve the same public market data.
KALSHI = "https://external-api.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
# macro-relevant Kalshi series to start with (use --discover KEYWORD to find more).
# KXTARIFF does not exist; KXEFFTARIFF (US effective tariff rate) and KXTARIFFREVENUE do.
KALSHI_DEFAULT = ["KXFED", "KXFEDDECISION", "KXCPI", "KXCPIYOY", "KXGDP", "KXPAYROLLS", "KXU3",
                  "KXRECSSNBER", "KXINX", "KXNASDAQ100", "KXBTC", "KXETH", "KXWTI", "KXGOVSHUT",
                  "KXEFFTARIFF", "KXTARIFFREVENUE"]
OPEN_ET = pd.Timedelta(hours=9, minutes=30)
BDAY = pd.offsets.BDay()


def _j(url, ok404=False, **params):
    raw = http.get(url, params=params or None, min_interval=0.15, timeout=60, ok404=ok404)
    return None if raw is None else json.loads(raw)


def available_from(ts: pd.Series) -> pd.Series:
    """First NY business date whose 09:30 ET open comes after the instant `ts` (tz-aware)."""
    x = pd.to_datetime(ts, utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None)
    base = x.dt.normalize()
    before_open = (x - base) < OPEN_ET
    same = base + pd.offsets.BDay(0)          # rolls a weekend forward to Monday
    nxt = base + BDAY
    return same.where(before_open, nxt).astype("datetime64[ns]")


def _ny(ts) -> pd.Series:
    return pd.to_datetime(ts, errors="coerce", utc=True).dt.tz_convert(config.TZ)


# ------------------------------------------------------------------ Kalshi
def kalshi_series(category: str | None = None) -> pd.DataFrame:
    res = _j(f"{KALSHI}/series", **({"category": category} if category else {}))
    df = pd.DataFrame(res.get("series", []))
    if df.empty:
        return df
    keep = [c for c in ("ticker", "title", "category", "frequency", "tags") if c in df.columns]
    df = df[keep].copy()
    if "tags" in df:
        df["tags"] = df["tags"].apply(lambda t: ",".join(t) if isinstance(t, list) else (t or ""))
    store.upsert(OUT / "kalshi_series.parquet", df, ["ticker"], sort=["ticker"])
    return df


def kalshi_discover(keywords=None, category=None) -> pd.DataFrame:
    """Series whose ticker/title/tags contain any keyword (case-insensitive)."""
    df = kalshi_series(category)
    if keywords and len(df):
        hay = (df["ticker"].astype(str) + " " + df["title"].astype(str) + " "
               + df.get("tags", pd.Series("", index=df.index)).astype(str)).str.lower()
        m = pd.Series(False, index=df.index)
        for k in keywords:
            m |= hay.str.contains(k.lower(), regex=False)
        df = df[m]
    return df


def kalshi_cutoff() -> pd.Timestamp | None:
    try:
        return pd.Timestamp((_j(f"{KALSHI}/historical/cutoff") or {}).get("market_settled_ts"))
    except Exception as e:
        print(f"  kalshi cutoff: {e}")
        return None


def kalshi_markets(series: str, historical: bool = False) -> list[dict]:
    """All markets of a series in one tier (no status filter = every status)."""
    path = f"{KALSHI}/historical/markets" if historical else f"{KALSHI}/markets"
    out, cursor = [], None
    while True:
        p = {"series_ticker": series, "limit": 1000}        # 1000 is the API maximum
        if cursor:
            p["cursor"] = cursor
        try:
            res = _j(path, ok404=True, **p)
        except Exception as e:
            print(f"  {series} {'historical' if historical else 'live'}: {e}")
            break
        if res is None:
            break
        for m in res.get("markets", []):
            m["_tier"] = "historical" if historical else "live"
            out.append(m)
        cursor = res.get("cursor")
        if not cursor:
            break
    return out


def _kx(d: dict, field: str) -> float | None:
    """Kalshi price -> dollars (= probability). Live tier: `close_dollars` strings;
    historical tier: `close` dollar strings; legacy payloads: integer cents."""
    v = d.get(f"{field}_dollars")
    if v is not None:
        return float(v)
    v = d.get(field)
    if v is None or v == "":
        return None
    return float(v) if isinstance(v, str) else float(v) / 100


def _num(*vals):
    for v in vals:
        if v is not None and v != "":
            return float(v)
    return None


def kalshi_candles(series: str, ticker: str, start: int, end: int, interval=1440,
                   historical: bool = False) -> pd.DataFrame:
    url = (f"{KALSHI}/historical/markets/{ticker}/candlesticks" if historical
           else f"{KALSHI}/series/{series}/markets/{ticker}/candlesticks")
    try:
        res = _j(url, ok404=True, start_ts=start, end_ts=end, period_interval=interval)
    except Exception as e:
        print(f"  {ticker} candles: {e}")
        return pd.DataFrame()
    if res is None:
        return pd.DataFrame()
    now = time.time()
    rows = []
    for c in res.get("candlesticks", []):
        if c.get("end_period_ts", 0) > now:            # period not finished yet
            continue
        price, yb, ya = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
        bid, ask = _kx(yb, "close"), _kx(ya, "close")
        prob, src = _kx(price, "close"), "trade"
        if prob is None:
            src = None
            if bid is not None and ask is not None and ask >= bid and not (bid <= 0 and ask >= 1):
                prob, src = (bid + ask) / 2, "mid"
        rows.append({"ts": c["end_period_ts"], "prob": prob, "prob_src": src, "yes_bid": bid, "yes_ask": ask,
                     "volume": _num(c.get("volume_fp"), c.get("volume")),
                     "open_interest": _num(c.get("open_interest_fp"), c.get("open_interest"))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(config.TZ)
    # the candle ending at 00:00 ET on D+1 covers NY day D
    span = pd.Timedelta(minutes=interval)
    lab_ts = df["ts"] - pd.Timedelta(seconds=1) if interval >= 1440 else df["ts"] - span
    df["date"] = lab_ts.dt.tz_localize(None).dt.normalize()
    df["available"] = available_from(df["ts"])
    return df


def _done_markets() -> set:
    """Settled markets whose prices are already stored: their history can no longer change."""
    pm, pp = OUT / "markets.parquet", OUT / "prices.parquet"
    if not (pm.exists() and pp.exists()):
        return set()
    m = pd.read_parquet(pm)
    if "settled_ts" not in m:
        return set()
    p = pd.read_parquet(pp, columns=["venue", "id"]).drop_duplicates()
    settled = set(zip(m.loc[m["settled_ts"].notna(), "venue"], m.loc[m["settled_ts"].notna(), "id"]))
    return settled & set(zip(p["venue"], p["id"]))


def kalshi(series_list):
    mk, px = [], []
    now = int(time.time())
    cutoff = kalshi_cutoff()
    done = _done_markets()
    for s in series_list:
        by = {}
        for m in kalshi_markets(s, historical=True) + kalshi_markets(s):    # live tier wins on overlap
            by[m["ticker"]] = m
        print(f"{s}: {len(by)} markets" + ("" if by else "  (unknown or empty series; try --discover)"))
        for m in by.values():
            result = m.get("result") or None
            settled = m.get("settlement_ts") or ((m.get("expiration_time") or m.get("close_time")) if result else None)
            mk.append({"venue": "kalshi", "id": m["ticker"], "event": m.get("event_ticker"), "series": s,
                       "title": m.get("title") or m.get("subtitle"), "subtitle": m.get("yes_sub_title"),
                       "status": m.get("status"), "open_time": m.get("open_time"), "close_time": m.get("close_time"),
                       "volume": _num(m.get("volume_fp"), m.get("volume")),
                       "final_result": result, "settled_ts": settled if result else None, "prob_outcome": "yes"})
            if ("kalshi", m["ticker"]) in done:
                continue
            hist = m["_tier"] == "historical" or (
                cutoff is not None and m.get("settlement_ts") and pd.Timestamp(m["settlement_ts"]) < cutoff)
            st = int(pd.Timestamp(m.get("open_time") or "2021-01-01").timestamp())
            en = min(now, int(pd.Timestamp(m.get("close_time") or pd.Timestamp.now(tz="UTC")).timestamp()) + 86400)
            c = kalshi_candles(s, m["ticker"], st, en, historical=bool(hist))
            if c.empty:                                   # market may be mid-handoff between tiers
                c = kalshi_candles(s, m["ticker"], st, en, historical=not hist)
            if len(c):
                c["venue"], c["id"] = "kalshi", m["ticker"]
                px.append(c)
    _save(mk, px)


# ------------------------------------------------------------------ Polymarket
def poly_markets(query: str | None, closed: bool, max_pages=20) -> list[dict]:
    """`closed=True` includes resolved markets; False = active only."""
    out = []
    if query:
        for page in range(1, max_pages + 1):
            p = {"q": query, "limit_per_type": 50, "page": page}     # default is 5 events/query
            if not closed:
                p["events_status"] = "active"
            res = _j(f"{GAMMA}/public-search", **p) or {}
            for ev in res.get("events", []):
                for m in ev.get("markets") or []:
                    m.setdefault("_event", ev.get("slug"))
                    out.append(m)
            if not (res.get("pagination") or {}).get("hasMore"):
                break
        return out if closed else [m for m in out if not m.get("closed")]
    for flag in ([False, True] if closed else [False]):
        offset = 0
        for _ in range(max_pages):
            res = _j(f"{GAMMA}/markets", limit=100, offset=offset, closed=str(flag).lower(),
                     order="volumeNum", ascending="false")
            if not res:
                break
            out += res
            offset += len(res)                           # the API caps pages at 100
    return out


def _listish(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return []
    return list(v or [])


def _yes_index(m: dict) -> int:
    outs = [str(o).lower() for o in _listish(m.get("outcomes"))]
    return outs.index("yes") if "yes" in outs else 0


def poly_history(m: dict) -> pd.DataFrame:
    """Daily price history of the YES token (prices-history needs the clob token id;
    the conditionId always returns an empty history)."""
    toks = _listish(m.get("clobTokenIds"))
    if not toks:
        return pd.DataFrame()
    tok = toks[min(_yes_index(m), len(toks) - 1)]
    try:
        res = _j(f"{CLOB}/prices-history", market=tok, interval="max", fidelity=1440) or {}
    except Exception as e:
        print(f"  {m.get('slug')}: {e}")
        return pd.DataFrame()
    h = res.get("history", [])
    if not h:
        return pd.DataFrame()
    df = pd.DataFrame(h).rename(columns={"t": "ts", "p": "prob"})
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(config.TZ)
    df["prob_src"] = "trade"
    df["date"] = df["ts"].dt.tz_localize(None).dt.normalize()     # 00:00 UTC -> previous NY day
    df["available"] = available_from(df["ts"])
    return df.sort_values("ts")


def polymarket(queries, closed=True):
    mk, px = [], []
    ms = []
    for q in (queries or [None]):
        ms += poly_markets(q, closed)
    done = _done_markets()
    seen = set()
    for m in ms:
        mid = m.get("conditionId") or m.get("id")
        if mid in seen:
            continue
        seen.add(mid)
        is_closed = bool(m.get("closed"))
        outs = _listish(m.get("outcomes"))
        # outcomePrices of an OPEN market is just the current quote, not a result
        settled = (m.get("closedTime") or m.get("umaEndDate") or m.get("updatedAt")) if is_closed else None
        mk.append({"venue": "polymarket", "id": mid, "event": m.get("_event") or m.get("slug"), "series": None,
                   "title": m.get("question"), "subtitle": m.get("groupItemTitle"),
                   "status": "closed" if is_closed else "active",
                   "open_time": m.get("startDate"), "close_time": m.get("endDate"),
                   "volume": _num(m.get("volumeNum"), m.get("volume")),
                   "final_result": json.dumps(_listish(m.get("outcomePrices"))) if is_closed else None,
                   "settled_ts": settled,
                   "prob_outcome": str(outs[_yes_index(m)]) if outs else "yes"})
        if ("polymarket", mid) in done:
            continue
        h = poly_history(m)
        if len(h):
            h["venue"], h["id"] = "polymarket", mid
            px.append(h)
    print(f"polymarket: {len(mk)} markets, {len(px)} with history")
    _save(mk, px)


def _save(mk, px):
    if mk:
        df = pd.DataFrame(mk)
        for c in ("open_time", "close_time", "settled_ts"):
            df[c] = _ny(df[c])
        df["settled_date"] = df["settled_ts"].dt.tz_localize(None).dt.normalize()
        df["final_available"] = available_from(df["settled_ts"])
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df["final_result"] = df["final_result"].astype("string")
        store.upsert(OUT / "markets.parquet", df, ["venue", "id"])
    if px:
        df = pd.concat(px, ignore_index=True).sort_values("ts")
        for c in ("prob", "yes_bid", "yes_ask", "volume", "open_interest"):
            df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
        df["prob_src"] = df["prob_src"].astype("string")
        store.upsert(OUT / "prices.parquet", df, ["venue", "id", "date"], sort=["venue", "id", "date"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("venue", choices=["kalshi", "polymarket"])
    ap.add_argument("--series", nargs="*", default=KALSHI_DEFAULT)
    ap.add_argument("--discover", nargs="*", default=None, metavar="KEYWORD",
                    help="list Kalshi series (optionally only those matching keywords)")
    ap.add_argument("--category", default=None, help="with --discover: Kalshi category, e.g. Economics")
    ap.add_argument("--query", nargs="*", default=["fed", "recession", "inflation", "tariff", "iran", "china",
                                                   "bitcoin", "election", "shutdown", "rate cut"])
    ap.add_argument("--closed", action="store_true", help="include resolved markets (history)")
    a = ap.parse_args()
    if a.venue == "kalshi":
        if a.discover is not None:
            df = kalshi_discover(a.discover, a.category)
            cols = [c for c in ("ticker", "title", "category") if c in df.columns]
            print(df[cols].to_string(index=False) if len(df) else "no matching series")
            return
        kalshi(a.series)
    else:
        polymarket(a.query, a.closed)


if __name__ == "__main__":
    main()
