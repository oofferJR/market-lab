"""Hyperliquid perps: candles, funding, market snapshots, whale wallets, leaderboard. No key.

Everything comes from the public info API (POST https://api.hyperliquid.xyz/info, JSON body)
and the public leaderboard file (GET https://stats-data.hyperliquid.xyz/Mainnet/leaderboard).

    python -m lab.data.hyperliquid_dl                      # everything (daily run)
    python -m lab.data.hyperliquid_dl candles --coins BTC ETH SOL
    python -m lab.data.hyperliquid_dl daily                # 1d candles for every listed perp
    python -m lab.data.hyperliquid_dl wallets --top-wallets 25
    python -m lab.data.hyperliquid_dl leaderboard --top 1000

History depth (verified against the docs and live requests, 2026-10):
  * candleSnapshot serves only the most recent 5000 candles per interval:
      1m ~ 3.5 days, 1h ~ 208 days, 4h ~ 833 days (back to mid 2024), 1d = full history.
    1-minute history therefore only BUILDS UP by running this at least every ~3 days; a longer
    gap is lost for good (the downloader warns). 1h and 4h are stored too, as the fallback
    resolution for older wallet trades. Pre-launch 1d candles (2020-2023) have volume 0 and
    trades 0: those are oracle back-fills, not traded prices.
  * fundingHistory: 500 rows per call (hourly funding since 2023-05), paginated here.
  * userFillsByTime: 2000 fills per call and ONLY THE ~10,000 MOST RECENT FILLS of a wallet are
    served at all (fetched here with aggregateByTime=True: one row per order per millisecond).
    A busy whale's older fills are unrecoverable from this API (the S3 node archives are
    requester-pays, i.e. need AWS keys); so run daily to keep the tape complete. Checked live
    2026-10-25: 0x2ea1 (10/10 ETH short) is served 2025-08-21 -> 2025-10-10 (its last trade), so
    the pre-crash ETH short is complete; 0xb317 is served only from 2025-10-20, so its pre-crash
    BTC short is NOT available; James Wynn (0x5078) from 2025-03-13; 0xf3f4 2025-03-14 -> 03-22.
  * rate limit: 1200 weight / minute / IP; info calls weigh 20 (+1 per 20 fills/funding rows,
    +1 per 60 candles); clearinghouseState 2. A budget of 1000/min is enforced here.

Lake (data/lake/hyperliquid/):
  candles.parquet      coin, interval (1h/4h/1d), ts (bar OPEN, NY), close_ts, open, high, low,
                       close, volume (base units), trades, available (= close_ts: known when the
                       bar closes). 1d candles are UTC days, `date` = that UTC calendar day.
  bars_1m/asset_class=hyperliquid/symbol=<COIN>/<year>.parquet   1-minute bars, standard layout
                       (index ts = bar open NY; open high low close volume trades).
  funding.parquet      coin, ts, time_ms, funding_rate (per HOUR; positive = longs pay), premium,
                       available (= ts, known at the hourly settlement)
  asset_ctxs.parquet   one row per coin per run: fetched_at, coin, mark/oracle/mid px, impact
                       bid/ask (for the impact notional 20k USDC BTC/ETH, 6k others), premium,
                       funding, open_interest (+_usd), day_ntl_vlm, prev_day_px, max_leverage...
                       Point-in-time snapshots: available = fetched_at.
  fills.parquet        every fill of watched wallets: address, label, coin, ts, time_ms (exchange
                       ms), px, sz, side (B buy / A sell), signed_sz, start_position,
                       end_position, dir, closed_pnl, fee, liquidation (this wallet was liquidated),
                       liquidated_user, notional_usd, hash, oid,
                       tid, available (= ts).
  positions.parquet    clearinghouseState per watched wallet per run: one 'account' row (account
                       value; also recorded when flat) + one row per open position.
  leaderboard.parquet  daily snapshot of the public leaderboard (top N by any rank): date,
                       fetched_at, address, account_value, pnl/roi/vlm for day/week/month/allTime,
                       ranks computed on the FULL board as of fetch time. Point-in-time only from
                       the first snapshot on; there is no historical leaderboard.
  wallets.parquet      watch list registry: address, label, source, source_url, first_watched.

Timing / latency (important for copy-trading): `available = ts` for fills, but `ts` is the
exchange match time. A copier sees a fill on the public websocket (userFills / trades) within
~a second at best, and only realises it is a "big" move once enough fills have accumulated; the
simulator in lab.alpha.whales takes the fill that crosses the size threshold plus an explicit
`latency_s`, then enters at the NEXT 1-minute bar open. Never treat a whale fill as tradable
at its own price.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from lab import config
from lab.data import http
from lab.data.store import upsert

API = "https://api.hyperliquid.xyz/info"
LEADERBOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
OUT = config.LAKE / "hyperliquid"
WALLETS_CSV = config.ROOT / "config" / "hl_wallets.csv"
ASSET_CLASS = "hyperliquid"                      # bars_1m partition name
DEFAULT_COINS = ["BTC", "ETH", "SOL", "HYPE", "XRP"]
IV_MS = {"1m": 60_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
MAX_CANDLES = 5000
MAX_FILLS = 2000
MAX_FUNDING = 500
BUDGET = 1000                                    # of 1200 weight / minute
IMPACT_NOTIONAL = {"BTC": 20_000.0, "ETH": 20_000.0}   # others 6_000 (contract specs)

_hits: deque = deque()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _spend(weight: float):
    """Block until `weight` fits in the rolling one-minute budget."""
    while True:
        t = time.time()
        while _hits and _hits[0][0] < t - 60:
            _hits.popleft()
        used = sum(w for _, w in _hits)
        if used + weight <= BUDGET or not _hits:
            _hits.append((t, weight))
            return
        time.sleep(max(0.2, _hits[0][0] + 60 - t))


def _extra_weight(body: dict, n: int) -> float:
    t = body.get("type")
    if t == "candleSnapshot":
        return n / 60
    if t in ("userFills", "userFillsByTime", "fundingHistory", "userFunding"):
        return n / 20
    return 0


def post(body: dict, retries: int = 5, timeout: int = 60):
    """POST to the info endpoint with the weight budget and retry/backoff (429/5xx)."""
    base = 2 if body.get("type") in ("clearinghouseState", "l2Book", "allMids") else 20
    _spend(base)
    for attempt in range(retries):
        try:
            r = requests.post(API, json=body, timeout=timeout, headers={"User-Agent": http.UA})
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(str(r.status_code))
            r.raise_for_status()
            out = r.json()
            if isinstance(out, list):
                _spend(_extra_weight(body, len(out)))
            return out
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 3)


# ------------------------------------------------------------------------------ helpers
def ms_to_ny(ms) -> pd.DatetimeIndex:
    """Epoch milliseconds -> tz-aware New York DatetimeIndex (assign positionally)."""
    return pd.to_datetime(np.asarray(ms, dtype="int64"), unit="ms", utc=True).tz_convert(config.TZ)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def perp_coin(c: str) -> bool:
    """Plain first-dex perps only (spot fills look like '@107', HIP-3 like 'xyz:XYZ100')."""
    return isinstance(c, str) and bool(c) and not c.startswith("@") and ":" not in c and "/" not in c


# ------------------------------------------------------------------------------ parsers
CANDLE_COLS = ["coin", "interval", "ts", "close_ts", "date", "open", "high", "low", "close", "volume",
               "trades", "available"]


def parse_candles(rows: list, now_ms: int | None = None) -> pd.DataFrame:
    """candleSnapshot rows -> tidy frame. The still-open candle (T >= now) is dropped."""
    if not rows:
        return pd.DataFrame(columns=CANDLE_COLS)
    df = pd.DataFrame(rows)
    now_ms = _now_ms() if now_ms is None else now_ms
    df = df[df["T"].astype("int64") < now_ms]
    if df.empty:
        return pd.DataFrame(columns=CANDLE_COLS)
    out = pd.DataFrame({
        "coin": df["s"].astype(str).values, "interval": df["i"].astype(str).values,
        "open": _num(df["o"]).values, "high": _num(df["h"]).values, "low": _num(df["l"]).values,
        "close": _num(df["c"]).values, "volume": _num(df["v"]).values,
        "trades": _num(df["n"]).astype("int64").values,
    })
    out["ts"] = ms_to_ny(df["t"].values)
    out["close_ts"] = ms_to_ny(df["T"].astype("int64").values + 1)
    # UTC calendar day of the bar (meaningful for 1d candles)
    out["date"] = out["ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    out["available"] = out["close_ts"]
    return out[CANDLE_COLS].sort_values("ts").reset_index(drop=True)


def parse_funding(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["coin", "ts", "time_ms", "funding_rate", "premium", "available"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"coin": df["coin"].astype(str), "time_ms": df["time"].astype("int64"),
                        "funding_rate": _num(df["fundingRate"]), "premium": _num(df["premium"])})
    out["ts"] = ms_to_ny(out["time_ms"].values)
    out["available"] = out["ts"]
    return out[["coin", "ts", "time_ms", "funding_rate", "premium", "available"]]


def parse_asset_ctxs(payload: list, fetched_at: pd.Timestamp) -> pd.DataFrame:
    meta, ctxs = payload[0], payload[1]
    rows = []
    for u, c in zip(meta["universe"], ctxs):
        imp = c.get("impactPxs") or [None, None]
        rows.append({
            "coin": u["name"], "mark_px": c.get("markPx"), "oracle_px": c.get("oraclePx"),
            "mid_px": c.get("midPx"), "impact_bid": imp[0], "impact_ask": imp[1],
            "premium": c.get("premium"), "funding": c.get("funding"),
            "open_interest": c.get("openInterest"), "day_ntl_vlm": c.get("dayNtlVlm"),
            "day_base_vlm": c.get("dayBaseVlm"), "prev_day_px": c.get("prevDayPx"),
            "max_leverage": u.get("maxLeverage"), "sz_decimals": u.get("szDecimals"),
            "is_delisted": bool(u.get("isDelisted", False)), "only_isolated": bool(u.get("onlyIsolated", False)),
        })
    df = pd.DataFrame(rows)
    for c in ["mark_px", "oracle_px", "mid_px", "impact_bid", "impact_ask", "premium", "funding",
              "open_interest", "day_ntl_vlm", "day_base_vlm", "prev_day_px", "max_leverage", "sz_decimals"]:
        df[c] = _num(df[c]).astype(float)
    df["open_interest_usd"] = df["open_interest"] * df["mark_px"]
    df["impact_notional"] = df["coin"].map(IMPACT_NOTIONAL).fillna(6_000.0)
    df.insert(0, "fetched_at", fetched_at)
    df["available"] = fetched_at
    return df


FILL_COLS = ["address", "label", "coin", "ts", "time_ms", "px", "sz", "side", "signed_sz",
             "start_position", "end_position", "dir", "closed_pnl", "fee", "fee_token", "builder_fee",
             "crossed", "liquidation", "liquidated_user", "liquidation_method", "twap_id", "notional_usd", "hash", "oid",
             "tid", "available"]


def parse_fills(rows: list, address: str, label: str = "") -> pd.DataFrame:
    """userFills / userFillsByTime rows -> tidy frame. Position math uses startPosition and the
    side (B = buy adds +sz, A = sell adds -sz), not the free-text `dir`."""
    if not rows:
        return pd.DataFrame(columns=FILL_COLS)
    df = pd.DataFrame(rows)
    sz = _num(df["sz"]).astype(float)
    sign = df["side"].map({"B": 1.0, "A": -1.0}).fillna(0.0)
    start = _num(df["startPosition"]).astype(float)
    liq = df["liquidation"] if "liquidation" in df else pd.Series([None] * len(df))
    out = pd.DataFrame({
        "address": address.lower(), "label": label, "coin": df["coin"].astype(str),
        "time_ms": df["time"].astype("int64"), "px": _num(df["px"]).astype(float), "sz": sz,
        "side": df["side"].astype(str), "signed_sz": sign * sz, "start_position": start,
        "end_position": start + sign * sz, "dir": df["dir"].astype(str),
        "closed_pnl": _num(df["closedPnl"]).astype(float), "fee": _num(df["fee"]).astype(float),
        "fee_token": df.get("feeToken", pd.Series([""] * len(df))).astype(str),
        "builder_fee": _num(df["builderFee"]).astype(float) if "builderFee" in df else 0.0,
        "crossed": df["crossed"].astype(bool),
        # True only when THIS wallet was liquidated (it can also be the counterparty/backstop)
        "liquidation": liq.map(lambda x: isinstance(x, dict)
                               and str(x.get("liquidatedUser", "")).lower() == address.lower()).astype(bool),
        "liquidated_user": liq.map(lambda x: str(x.get("liquidatedUser", "")).lower() if isinstance(x, dict) else None),
        "liquidation_method": liq.map(lambda x: x.get("method") if isinstance(x, dict) else None),
        "twap_id": _num(df["twapId"]).astype("float") if "twapId" in df else float("nan"),
        "hash": df["hash"].astype(str), "oid": df["oid"].astype("int64"), "tid": df["tid"].astype("int64"),
    })
    out["notional_usd"] = out["px"] * out["sz"]
    out["ts"] = ms_to_ny(out["time_ms"].values)
    out["available"] = out["ts"]
    return out[FILL_COLS].sort_values(["time_ms", "tid"]).reset_index(drop=True)


POS_COLS = ["fetched_at", "address", "label", "kind", "coin", "szi", "entry_px", "position_value",
            "unrealized_pnl", "return_on_equity", "leverage", "leverage_type", "liquidation_px",
            "margin_used", "cum_funding_since_open", "cum_funding_all_time", "account_value",
            "total_ntl_pos", "withdrawable", "exchange_time", "available"]


def parse_clearinghouse(payload: dict, address: str, label: str, fetched_at: pd.Timestamp) -> pd.DataFrame:
    ms = payload.get("marginSummary", {})
    acct = _num(ms.get("accountValue"))
    ex_t = pd.Timestamp(int(payload["time"]), unit="ms", tz="UTC").tz_convert(config.TZ) if payload.get("time") else pd.NaT
    rows = [{"kind": "account", "coin": "", "account_value": acct,
             "total_ntl_pos": _num(ms.get("totalNtlPos")), "withdrawable": _num(payload.get("withdrawable"))}]
    for ap in payload.get("assetPositions", []):
        p = ap.get("position", {})
        lev = p.get("leverage") or {}
        cf = p.get("cumFunding") or {}
        rows.append({"kind": "position", "coin": p.get("coin"), "szi": p.get("szi"), "entry_px": p.get("entryPx"),
                     "position_value": p.get("positionValue"), "unrealized_pnl": p.get("unrealizedPnl"),
                     "return_on_equity": p.get("returnOnEquity"), "leverage": lev.get("value"),
                     "leverage_type": lev.get("type"), "liquidation_px": p.get("liquidationPx"),
                     "margin_used": p.get("marginUsed"), "cum_funding_since_open": cf.get("sinceOpen"),
                     "cum_funding_all_time": cf.get("allTime"), "account_value": acct})
    df = pd.DataFrame(rows)
    for c in POS_COLS:
        if c not in df:
            df[c] = None
    for c in ["szi", "entry_px", "position_value", "unrealized_pnl", "return_on_equity", "leverage",
              "liquidation_px", "margin_used", "cum_funding_since_open", "cum_funding_all_time",
              "account_value", "total_ntl_pos", "withdrawable"]:
        df[c] = _num(df[c]).astype(float)
    df["leverage_type"] = df["leverage_type"].astype("string")
    df["fetched_at"] = fetched_at
    df["address"] = address.lower()
    df["label"] = label
    df["exchange_time"] = ex_t
    df["available"] = fetched_at
    return df[POS_COLS]


WINDOWS = ["day", "week", "month", "allTime"]


def parse_leaderboard(raw: bytes | dict, fetched_at: pd.Timestamp, top: int = 1000) -> pd.DataFrame:
    """Keep accounts in the top `top` of ANY rank (account value, pnl per window); ranks are
    computed on the full board. date = NY calendar date of the fetch."""
    d = json.loads(raw) if isinstance(raw, (bytes, str)) else raw
    rows = []
    for r in d["leaderboardRows"]:
        row = {"address": r["ethAddress"].lower(), "account_value": r.get("accountValue"),
               "display_name": r.get("displayName"), "prize": r.get("prize")}
        for w, perf in r.get("windowPerformances", []):
            for k in ("pnl", "roi", "vlm"):
                row[f"{k}_{w}"] = perf.get(k)
        rows.append(row)
    df = pd.DataFrame(rows)
    num = ["account_value", "prize"] + [f"{k}_{w}" for w in WINDOWS for k in ("pnl", "roi", "vlm")]
    for c in num:
        df[c] = _num(df[c]).astype(float) if c in df else float("nan")
    df["rank_account_value"] = df["account_value"].rank(ascending=False, method="first").astype("int64")
    for w in WINDOWS:
        df[f"rank_pnl_{w}"] = df[f"pnl_{w}"].rank(ascending=False, method="first").fillna(len(df)).astype("int64")
    ranks = [c for c in df if c.startswith("rank_")]
    df = df[(df[ranks] <= top).any(axis=1)].copy()
    df["display_name"] = df["display_name"].astype("string")
    df["n_board"] = len(rows)
    df.insert(0, "fetched_at", fetched_at)
    df.insert(0, "date", fetched_at.tz_localize(None).normalize())
    df["available"] = fetched_at
    return df.sort_values("rank_account_value").reset_index(drop=True)


# ------------------------------------------------------------------------------ storage
def merge_bars(path: Path, bars: pd.DataFrame) -> pd.DataFrame:
    """Merge 1-min bars (index ts) into a year parquet; new bars win on ts, old ones are kept."""
    if path.exists() and path.stat().st_size > 0:
        bars = pd.concat([pd.read_parquet(path), bars])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    bars.to_parquet(path)
    return bars


def last_bar_ts(coin: str) -> pd.Timestamp | None:
    files = sorted(config.bars_dir(ASSET_CLASS, coin).glob("*.parquet"), key=lambda f: f.stem)
    for f in reversed(files):
        idx = pd.read_parquet(f, columns=[]).index
        if len(idx):
            return idx.max()
    return None


def _ms(ts) -> int:
    return int(pd.Timestamp(ts).tz_convert("UTC").timestamp() * 1000) if pd.Timestamp(ts).tzinfo else \
        int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)


# ------------------------------------------------------------------------------ downloads
def candles_1m(coins, since: str | None = None) -> dict:
    """Last <=5000 one-minute candles per coin, merged into the standard bars layout."""
    now = _now_ms()
    floor = now - MAX_CANDLES * IV_MS["1m"]
    out = {}
    for coin in coins:
        last = last_bar_ts(coin)
        start = _ms(last) if last is not None else floor
        if since:
            start = min(start, _ms(pd.Timestamp(since, tz=config.TZ)))
        if last is not None and _ms(last) < floor:
            print(f"  hl {coin} 1m: GAP {last:%Y-%m-%d %H:%M} -> only the last 5000 minutes are served; run every <3 days")
        start = max(start, floor - IV_MS["1m"])
        try:
            df = parse_candles(post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1m",
                                                                      "startTime": int(start), "endTime": now}}), now)
        except Exception as e:
            print(f"  hl {coin} 1m: {e}")
            continue
        if df.empty:
            out[coin] = 0
            continue
        b = df.set_index("ts")[["open", "high", "low", "close", "volume", "trades"]]
        for y, chunk in b.groupby(b.index.year):
            merge_bars(config.bars_dir(ASSET_CLASS, coin) / f"{y}.parquet", chunk)
        out[coin] = len(b)
        print(f"  hl {coin} 1m: {len(b):,} bars {b.index.min():%m-%d %H:%M} -> {b.index.max():%m-%d %H:%M}")
    return out


def candles(coins, interval: str, since: str | None = None) -> pd.DataFrame | None:
    """1h / 4h / 1d candles into hyperliquid/candles.parquet (continue from the stored max)."""
    path = OUT / "candles.parquet"
    now = _now_ms()
    stored = pd.read_parquet(path, columns=["coin", "interval", "ts"]) if path.exists() else None
    frames = []
    for coin in coins:
        st = 0
        if stored is not None:
            s = stored[(stored["coin"] == coin) & (stored["interval"] == interval)]["ts"]
            if len(s):
                st = _ms(s.max())
        if since:
            st = min(st, _ms(pd.Timestamp(since, tz=config.TZ))) if st else _ms(pd.Timestamp(since, tz=config.TZ))
        try:
            rows = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval,
                                                          "startTime": int(st), "endTime": now}})
        except Exception as e:
            print(f"  hl {coin} {interval}: {e}")
            continue
        frames.append(parse_candles(rows, now))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    merged = upsert(path, df, ["coin", "interval", "ts"], sort=["coin", "interval", "ts"])
    print(f"  hl candles {interval}: +{len(df):,} rows for {df['coin'].nunique()} coins (table {len(merged):,})")
    return merged


def universe(include_delisted: bool = False) -> list[str]:
    meta = post({"type": "meta"})
    return [u["name"] for u in meta["universe"] if include_delisted or not u.get("isDelisted")]


def funding(coins, since: str | None = None) -> pd.DataFrame | None:
    path = OUT / "funding.parquet"
    stored = pd.read_parquet(path, columns=["coin", "time_ms"]) if path.exists() else None
    frames = []
    for coin in coins:
        st = 0
        if stored is not None:
            s = stored.loc[stored["coin"] == coin, "time_ms"]
            if len(s):
                st = int(s.max()) + 1
        if since:
            st = min(st, _ms(pd.Timestamp(since, tz=config.TZ))) if st else _ms(pd.Timestamp(since, tz=config.TZ))
        got = 0
        for _ in range(1000):
            try:
                rows = post({"type": "fundingHistory", "coin": coin, "startTime": int(st)})
            except Exception as e:
                print(f"  hl funding {coin}: {e}")
                break
            if not rows:
                break
            frames.append(parse_funding(rows))
            got += len(rows)
            nxt = max(int(r["time"]) for r in rows) + 1
            if len(rows) < MAX_FUNDING or nxt <= st:
                break
            st = nxt
        if got:
            print(f"  hl funding {coin}: +{got:,}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return upsert(path, df, ["coin", "time_ms"], sort=["coin", "time_ms"])


def asset_ctxs() -> pd.DataFrame:
    fetched = pd.Timestamp.now(tz=config.TZ).floor("s")
    df = parse_asset_ctxs(post({"type": "metaAndAssetCtxs"}), fetched)
    upsert(OUT / "asset_ctxs.parquet", df, ["fetched_at", "coin"], sort=["fetched_at", "coin"])
    print(f"  hl asset ctxs: {len(df)} coins @ {fetched:%Y-%m-%d %H:%M}")
    return df


def read_wallets(path: Path = WALLETS_CSV) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["address", "label", "source_url"])
    w = pd.read_csv(path, comment="#", dtype=str).fillna("")
    w = w[w["address"].str.match(r"^0x[0-9a-fA-F]{40}$")]
    w["address"] = w["address"].str.lower()
    return w.drop_duplicates("address")


def watchlist(top_wallets: int = 0) -> pd.DataFrame:
    """config/hl_wallets.csv + optionally the top-N accounts by account value from the latest
    stored leaderboard snapshot. Registry keeps the first date each wallet was watched:
    selecting wallets by TODAY's leaderboard is look-ahead for any past study."""
    w = read_wallets()
    w["source"] = "config"
    lb_path = OUT / "leaderboard.parquet"
    if top_wallets and lb_path.exists():
        lb = pd.read_parquet(lb_path)
        lb = lb[lb["date"] == lb["date"].max()].nsmallest(top_wallets, "rank_account_value")
        add = pd.DataFrame({"address": lb["address"], "label": "lb_top_" + lb["rank_account_value"].astype(str),
                            "source_url": LEADERBOARD,
                            "source": "leaderboard:" + lb["date"].dt.strftime("%Y-%m-%d")})
        w = pd.concat([w, add[~add["address"].isin(w["address"])]], ignore_index=True)
    today = pd.Timestamp.now(tz=config.TZ).tz_localize(None).normalize()
    reg_path = OUT / "wallets.parquet"
    reg = pd.read_parquet(reg_path) if reg_path.exists() else pd.DataFrame(columns=["address", "first_watched"])
    first = dict(zip(reg["address"], reg["first_watched"]))
    w["first_watched"] = pd.to_datetime([first.get(a, today) for a in w["address"]])
    if len(w):
        upsert(reg_path, w[["address", "label", "source", "source_url", "first_watched"]], ["address"], sort=["address"])
    return w


def fetch_fills(address: str, start_ms: int, end_ms: int | None = None, aggregate: bool = True) -> list:
    """Paginate userFillsByTime forward (start inclusive). 2000 per page; only ~10k (aggregated)
    fills per wallet are served. aggregate=True merges the partial fills of one order in the same
    millisecond into one row (sz summed, startPosition of the first): a whale's raw tape is ~10-50x
    longer (2000 raw fills = 3 minutes of 0x2ea1 on 2025-10-10) and adds nothing for position
    tracking."""
    end_ms = end_ms or _now_ms()
    out, seen, st = [], set(), int(start_ms)
    for _ in range(500):
        page = post({"type": "userFillsByTime", "user": address, "startTime": st, "endTime": int(end_ms),
                     "aggregateByTime": aggregate})
        if not page:
            break
        new = [f for f in page if (f["tid"], f["oid"]) not in seen]
        for f in new:
            seen.add((f["tid"], f["oid"]))
        out += new
        if len(page) < MAX_FILLS:
            break
        last = max(int(f["time"]) for f in page)
        st = last if (new and last > st) else last + 1
        if st > end_ms:
            break
    return out


def wallet_fills(wallets: pd.DataFrame, since: str | None = None) -> pd.DataFrame | None:
    path = OUT / "fills.parquet"
    stored = pd.read_parquet(path, columns=["address", "time_ms"]) if path.exists() else None
    frames = []
    for _, w in wallets.iterrows():
        a = w["address"]
        st = 0
        if stored is not None:
            s = stored.loc[stored["address"] == a, "time_ms"]
            if len(s):
                st = int(s.max())             # inclusive: same-ms fills are de-duplicated by upsert
        if since:
            st = min(st, _ms(pd.Timestamp(since, tz=config.TZ))) if st else _ms(pd.Timestamp(since, tz=config.TZ))
        try:
            rows = fetch_fills(a, st)
        except Exception as e:
            print(f"  hl fills {a[:10]}: {e}")
            continue
        df = parse_fills(rows, a, w.get("label", ""))
        if len(df):
            print(f"  hl fills {w.get('label', '')[:30] or a[:10]}: {len(df):,} ({df['ts'].min():%Y-%m-%d} -> {df['ts'].max():%Y-%m-%d})")
            frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return upsert(path, df, ["address", "tid", "oid"], sort=["address", "time_ms", "tid"])


def positions(wallets: pd.DataFrame) -> pd.DataFrame | None:
    fetched = pd.Timestamp.now(tz=config.TZ).floor("s")
    frames = []
    for _, w in wallets.iterrows():
        try:
            frames.append(parse_clearinghouse(post({"type": "clearinghouseState", "user": w["address"]}),
                                              w["address"], w.get("label", ""), fetched))
        except Exception as e:
            print(f"  hl positions {w['address'][:10]}: {e}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    upsert(OUT / "positions.parquet", df, ["fetched_at", "address", "coin"], sort=["fetched_at", "address", "coin"])
    print(f"  hl positions: {int((df['kind'] == 'position').sum())} open positions across {len(frames)} wallets")
    return df


def leaderboard(top: int = 1000) -> pd.DataFrame | None:
    fetched = pd.Timestamp.now(tz=config.TZ).floor("s")
    raw = http.get(LEADERBOARD, timeout=180, retries=3)
    if not raw:
        return None
    df = parse_leaderboard(raw, fetched, top)
    upsert(OUT / "leaderboard.parquet", df, ["date", "address"], sort=["date", "rank_account_value"])
    print(f"  hl leaderboard: {len(df):,} of {int(df['n_board'].iloc[0]):,} accounts kept")
    return df


def coin_list(extra=None, max_wallet_coins: int = 25) -> list[str]:
    """DEFAULT_COINS + perps the watched wallets trade (most notional first)."""
    coins = list(dict.fromkeys(list(extra or DEFAULT_COINS)))
    path = OUT / "fills.parquet"
    if path.exists():
        f = pd.read_parquet(path, columns=["coin", "notional_usd"])
        f = f[f["coin"].map(perp_coin)]
        top = f.groupby("coin")["notional_usd"].sum().sort_values(ascending=False).index[:max_wallet_coins]
        coins += [c for c in top if c not in coins]
    return coins


def run(coins=None, since: str | None = None, top_wallets: int = 0, lb_top: int = 1000,
        what=("ctx", "leaderboard", "wallets", "candles", "funding", "daily")):
    OUT.mkdir(parents=True, exist_ok=True)
    if "ctx" in what:
        asset_ctxs()
    if "leaderboard" in what:
        try:
            leaderboard(lb_top)
        except Exception as e:
            print(f"  hl leaderboard: {e}")
    if "wallets" in what:
        w = watchlist(top_wallets)
        wallet_fills(w, since)
        positions(w)
    cl = coin_list(coins)
    if "candles" in what:
        candles_1m(cl, since)
        candles(cl, "1h", since)
        candles(cl, "4h", since)
    if "funding" in what:
        funding(cl, since)
    if "daily" in what:
        candles(universe(), "1d", since)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all",
                    choices=["all", "candles", "daily", "funding", "ctx", "wallets", "leaderboard"])
    ap.add_argument("--coins", nargs="+", default=None, help=f"1m/1h/4h/funding coins (default {DEFAULT_COINS} + wallet coins)")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD: refetch from here (merged, never replacing)")
    ap.add_argument("--top-wallets", type=int, default=0, help="also watch the top-N leaderboard accounts")
    ap.add_argument("--top", type=int, default=1000, help="leaderboard: keep accounts in the top N of any rank")
    a = ap.parse_args()
    what = {"all": ("ctx", "leaderboard", "wallets", "candles", "funding", "daily"),
            "wallets": ("wallets",)}.get(a.cmd, (a.cmd,))
    run(a.coins, a.since, a.top_wallets, a.top, what)


if __name__ == "__main__":
    main()
