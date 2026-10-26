"""Offline checks for the Hyperliquid connector, the `hl` venue and the whale copy-trade simulator,
on real payloads saved in tests/fixtures/hl/ (trimmed; fetched 2026-10-25 from the public info API
and the public leaderboard). Run:  python tests/test_venue_hl.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab import config  # noqa: E402
from lab.data import http  # noqa: E402
from lab.data import hyperliquid_dl as H  # noqa: E402

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "hl"
J = lambda n: json.loads((FX / n).read_text())  # noqa: E731

MAC = J("meta_and_asset_ctxs.json")
C1M = J("candles_1m_BTC.json")
C1D = J("candles_1d_BTC.json")
C4H = J("candles_4h_ETH_oct2025.json")
FUND = J("funding_ETH_oct2025.json")
WHALE = "0x2ea18c23f72a4b6172c55b411823cdc5335923f4"
FILLS = J("fills_0x2ea1_20251010_agg.json")
NOW = C1M[-1]["T"]                      # the last 1m candle is still open at "now" -> must be dropped

CANDLES = {("BTC", "1m"): C1M[:80], ("BTC", "1d"): C1D, ("ETH", "4h"): C4H}
CALLS = []


def fake_post(body, **kw):
    CALLS.append(body)
    t = body["type"]
    if t == "meta":
        return MAC[0]
    if t == "metaAndAssetCtxs":
        return MAC
    if t == "candleSnapshot":
        r = body["req"]
        rows = CANDLES.get((r["coin"], r["interval"]), [])
        return [x for x in rows if r["startTime"] <= x["t"] <= r["endTime"]][-H.MAX_CANDLES:]
    if t == "fundingHistory":
        rows = [x for x in (FUND if body["coin"] == "ETH" else []) if x["time"] >= body["startTime"]]
        return rows[:H.MAX_FUNDING]
    if t == "userFillsByTime":
        rows = [x for x in (FILLS if body["user"] == WHALE else [])
                if body["startTime"] <= x["time"] <= body["endTime"]]
        return rows[:H.MAX_FILLS]
    if t == "clearinghouseState":
        return J("clearinghouse_flat.json") if body["user"] == WHALE else J("clearinghouse_positions.json")
    raise AssertionError(f"unexpected request {body}")


H.post = fake_post
H._now_ms = lambda: NOW
http.get = lambda url, **kw: (FX / "leaderboard.json").read_bytes()


def test_parse_candles():
    df = H.parse_candles(C1M, NOW)
    assert len(df) == len(C1M) - 1                       # still-open candle dropped
    assert str(df["ts"].dt.tz) == config.TZ
    assert (df["available"] - df["ts"] == pd.Timedelta("1min")).all()
    assert df["ts"].is_monotonic_increasing and df["interval"].eq("1m").all()
    r = C1M[0]
    assert df["open"].iloc[0] == float(r["o"]) and df["trades"].iloc[0] == r["n"]
    d = H.parse_candles(C1D, NOW)
    assert (d["trades"].iloc[:3] == 0).all()             # pre-launch oracle back-fill rows
    assert d["date"].iloc[0] == pd.Timestamp("2020-08-19")
    assert (d["available"] - d["ts"] == pd.Timedelta("1D")).all()


def test_candles_1m_incremental():
    H.candles_1m(["BTC"])
    path = config.bars_dir("hyperliquid", "BTC")
    b1 = pd.concat(pd.read_parquet(f) for f in path.glob("*.parquet"))
    assert len(b1) == 80 and str(b1.index.tz) == config.TZ
    assert list(b1.columns[:5]) == ["open", "high", "low", "close", "volume"]
    CANDLES[("BTC", "1m")] = C1M[40:]                     # overlapping later fetch
    H.candles_1m(["BTC"])
    b2 = pd.concat(pd.read_parquet(f) for f in path.glob("*.parquet"))
    assert len(b2) == len(C1M) - 1, len(b2)               # no duplicates, nothing wiped
    assert b2.index.is_unique and b2.index.min() == b1.index.min()


def test_daily_all_perps():
    u = H.universe()
    assert "MATIC" not in u and "BTC" in u                 # delisted skipped
    H.candles(u, "1d")
    H.candles(u, "1d")                                     # rerun: idempotent
    c = pd.read_parquet(H.OUT / "candles.parquet")
    c = c[c["interval"] == "1d"]
    assert len(c) == len(C1D) - 1 and c["coin"].eq("BTC").all()
    assert not c.duplicated(["coin", "interval", "ts"]).any()


def test_funding_paginated():
    old = H.MAX_FUNDING
    H.MAX_FUNDING = 150
    try:
        H.funding(["ETH"])
        n_calls = sum(1 for b in CALLS if b["type"] == "fundingHistory")
        H.funding(["ETH"])                                 # nothing new
    finally:
        H.MAX_FUNDING = old
    f = pd.read_parquet(H.OUT / "funding.parquet")
    assert len(f) == len(FUND) and n_calls >= 3
    assert f["time_ms"].is_unique and str(f["ts"].dt.tz) == config.TZ
    assert (f["available"] == f["ts"]).all()
    assert abs(f["funding_rate"].iloc[0] - float(FUND[0]["fundingRate"])) < 1e-15


def test_asset_ctxs():
    t1 = pd.Timestamp("2026-10-25 01:00", tz=config.TZ)
    t2 = pd.Timestamp("2026-10-25 02:00", tz=config.TZ)
    p = H.OUT / "asset_ctxs.parquet"
    for t in (t1, t2, t2):
        H.upsert(p, H.parse_asset_ctxs(MAC, t), ["fetched_at", "coin"])
    a = pd.read_parquet(p)
    assert len(a) == 2 * len(MAC[0]["universe"])
    btc = a[(a["coin"] == "BTC") & (a["fetched_at"] == t1)].iloc[0]
    assert btc["impact_notional"] == 20_000 and btc["impact_ask"] > btc["impact_bid"]
    assert btc["open_interest_usd"] > 1e9 and btc["available"] == t1
    assert a.loc[a["coin"] == "MATIC", "is_delisted"].all()


def test_fills_and_positions():
    raw = H.parse_fills(J("fills_0xb317_liquidation.json"), "0xB317D2BC2D3d2Df5Fa441B5bAE0AB9d8b07283ae", "x")
    first = raw[raw["dir"] == "Liquidated Cross Long"].iloc[0]
    assert first["liquidation"] and first["liquidation_method"] == "backstop"
    assert first["end_position"] == 0 and first["signed_sz"] < 0      # sold out of the long
    assert raw["address"].iloc[0] == "0xb317d2bc2d3d2df5fa441b5bae0ab9d8b07283ae"
    w = pd.DataFrame({"address": [WHALE, "0x5b5d51203a0f9079f8aeb098a6523a13f298c060"], "label": ["w", "big"]})
    old = H.MAX_FILLS
    H.MAX_FILLS = 50
    try:
        H.wallet_fills(w)
        H.wallet_fills(w)                                    # rerun: continue from last fill, no dups
    finally:
        H.MAX_FILLS = old
    f = pd.read_parquet(H.OUT / "fills.parquet")
    assert len(f) == len(FILLS), (len(f), len(FILLS))
    assert not f.duplicated(["address", "tid", "oid"]).any()
    assert (f["available"] == f["ts"]).all() and f["time_ms"].min() == FILLS[0]["time"]
    assert H.coin_list()[:5] == H.DEFAULT_COINS and "ETH" in H.coin_list()
    H.positions(w)
    p = pd.read_parquet(H.OUT / "positions.parquet")
    flat = p[p["address"] == WHALE]
    assert len(flat) == 1 and flat["kind"].iloc[0] == "account" and flat["account_value"].iloc[0] == 0
    big = p[(p["address"] != WHALE) & (p["kind"] == "position")]
    assert len(big) == 3 and big["szi"].iloc[0] == -2637.9539 and big["leverage"].iloc[0] == 5


def test_leaderboard_and_watchlist():
    H.leaderboard(top=10)
    H.leaderboard(top=10)                                    # same day: replaced, not duplicated
    lb = pd.read_parquet(H.OUT / "leaderboard.parquet")
    ranks = [c for c in lb if c.startswith("rank_")]
    assert len(lb) and (lb[ranks] <= 10).any(axis=1).all() and lb["n_board"].iloc[0] == 40
    assert not lb.duplicated(["date", "address"]).any()
    assert lb.loc[lb["rank_account_value"] == 1, "account_value"].iloc[0] == lb["account_value"].max()
    w = H.read_wallets()
    assert WHALE in set(w["address"]) and len(w) >= 4 and w["source_url"].str.startswith("http").all()
    wl = H.watchlist(top_wallets=3)
    assert len(wl) == len(w) + 3 - wl["address"].duplicated().sum()
    reg = pd.read_parquet(H.OUT / "wallets.parquet")
    assert reg["address"].is_unique and reg["first_watched"].notna().all()


def test_venue():
    H.candles(["ETH"], "4h")
    from lab.alpha import venues as V
    from lab.alpha.venues import _lake, hl
    _lake.reset(); hl._ctx_table.cache_clear()
    v, sym = V.split("hl:BTC")
    assert v.prefix == "hl" and {"1m", "1d"} <= set(v.freqs)
    b = v.bars("BTC", freq="1m")
    assert len(b) == len(C1M) - 1 and str(b.index.tz) == config.TZ and "close" in b
    d = v.bars("BTC", freq="1d")
    assert (d.index.hour == 0).all() and d.index[0] == pd.Timestamp("2020-08-19", tz=config.TZ)
    h4 = v.bars("ETH", freq="4h")
    assert len(h4) == len(C4H) - 0 or len(h4) == len(C4H) - 1
    assert {"BTC", "ETH"} <= set(v.assets())
    c_small, c_big = v.cost("BTC", 80000, 10_000), v.cost("BTC", 80000, 5_000_000)
    assert 2 * hl.TAKER_FEE < c_small < c_big < 0.01, (c_small, c_big)
    assert v.cost("NOPE", 1.0) > v.cost("BTC", 1.0)        # unknown coin -> wide default
    assert pd.Timedelta(v.extra["daily_open"]) == pd.Timedelta("-5h")


def test_wallet_events():
    from lab.alpha import whales
    f = whales.load_fills(WHALE)
    ev = whales.wallet_events(WHALE, min_notional_usd=5e6, fills=f)
    assert len(ev) and set(ev.columns) >= {"asset", "ts", "direction", "notional_usd", "kind"}
    opens = ev[~ev["forced"]]
    first = opens.iloc[0]
    assert first["asset"] == "hl:ETH" and first["direction"] == -1 and first["kind"] == "open"
    assert first["ts"] >= first["first_ts"] and first["notional_usd"] >= 5e6
    assert first["x_total_notional_usd"] >= first["notional_usd"]
    # the trigger is the FIRST fill crossing the threshold: notional before it < threshold
    burst = f[(f["ts"] >= first["first_ts"]) & (f["ts"] < first["ts"])]
    assert burst["notional_usd"].sum() < 5e6
    # the ADL / closes after the crash are buys (+1) that shrink the short
    later = ev[ev["direction"] == 1]
    assert len(later) and later["kind"].isin(["reduce", "close"]).all()
    assert ev.loc[ev["direction"] == 1, "forced"].any()       # auto-deleveraging flagged


def test_copy_trades_and_placebo():
    from lab.alpha import whales
    from lab.alpha.venues import hl
    hl._ctx_table.cache_clear()
    tr = whales.copy_trades(WHALE, latency_s=10, min_notional_usd=5e6)
    assert len(tr) == 1, tr                                   # later adds ignored while copying
    t = tr.iloc[0]
    assert t["direction"] == -1 and t["px_source"] == "4h" and t["asset"] == "hl:ETH"
    assert t["entry_ts"] >= t["signal_ts"] + pd.Timedelta(seconds=10)      # no look-ahead
    assert t["entry_ts"] == pd.Timestamp("2025-10-10 00:00", tz=config.TZ)
    assert t["exit_reason"] == "wallet_exit" and t["exit_ts"] == pd.Timestamp("2025-10-10 20:00", tz=config.TZ)
    assert t["price_ret"] > 0.05                              # ETH fell into the crash
    assert abs(t["ret"] - (t["gross_ret"] - t["cost"])) < 1e-12
    assert abs(t["gross_ret"] - t["price_ret"] - t["funding_ret"]) < 1e-12 and t["funding_ret"] != 0
    assert set(whales.TRADE_COLS) <= set(tr.columns)
    assert t["funding_n"] == 20 and not t["funding_missing"]          # 20 hourly settlements held
    pl = whales.copy_trades(WHALE, latency_s=10, min_notional_usd=5e6, placebo_seed=3)
    pl2 = whales.copy_trades(WHALE, latency_s=10, min_notional_usd=5e6, placebo_seed=3)
    assert len(pl) == len(tr) and pl["placebo"].all() and (pl["direction"] == tr["direction"].values).all()
    assert ((pl["exit_ts"] - pl["entry_ts"]).values == (tr["exit_ts"] - tr["entry_ts"]).values).all()
    assert pl["entry_ts"].iloc[0] >= tr["entry_ts"].min() and pl.equals(pl2)
    fixed = whales.copy_trades(WHALE, latency_s=10, min_notional_usd=5e6, hold=240)
    assert (fixed["exit_ts"] - fixed["entry_ts"] == pd.Timedelta("4h")).all()


def test_copy_trades_1m_latency():
    """Real 1m bars + a hand-made fill pair: entry = first 1m open at/after fill + latency."""
    from lab.alpha import whales
    b = H.parse_candles(C1M, NOW)
    t0 = int(b["ts"].iloc[10].value // 1_000_000) + 30_000        # 30 s into a minute
    px = float(b["close"].iloc[10])
    raw = [{"coin": "BTC", "px": str(px), "sz": "30", "side": "B", "time": t0, "startPosition": "0",
            "dir": "Open Long", "closedPnl": "0", "hash": "0x1", "oid": 1, "crossed": True, "fee": "1",
            "tid": 1, "feeToken": "USDC", "twapId": None},
           {"coin": "BTC", "px": str(px), "sz": "30", "side": "A", "time": t0 + 40 * 60_000,
            "startPosition": "30", "dir": "Close Long", "closedPnl": "0", "hash": "0x2", "oid": 2,
            "crossed": True, "fee": "1", "tid": 2, "feeToken": "USDC", "twapId": None}]
    f = H.parse_fills(raw, "0xabc", "synthetic")
    tr = whales.copy_trades("0xabc", latency_s=5, min_notional_usd=1e6, fills=f, sources=("1m",))
    assert len(tr) == 1
    t = tr.iloc[0]
    assert t["entry_ts"] == b["ts"].iloc[11] and t["direction"] == 1 and t["px_source"] == "1m"
    assert t["exit_ts"] == b["ts"].iloc[51] and t["entry_px"] == b["open"].iloc[11]
    lat = whales.copy_trades("0xabc", latency_s=120, min_notional_usd=1e6, fills=f, sources=("1m",))
    assert lat["entry_ts"].iloc[0] == b["ts"].iloc[13]           # 30 s + 120 s -> two bars later


if __name__ == "__main__":
    test_parse_candles()
    test_candles_1m_incremental()
    test_daily_all_perps()
    test_funding_paginated()
    test_asset_ctxs()
    test_fills_and_positions()
    test_leaderboard_and_watchlist()
    test_venue()
    test_wallet_events()
    test_copy_trades_and_placebo()
    test_copy_trades_1m_latency()
    print("ok")
