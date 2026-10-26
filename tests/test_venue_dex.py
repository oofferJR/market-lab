"""Offline test for the DEX venue: Solana wallet swaps (public RPC + Helius shapes), GeckoTerminal
pools/bars, the dex venue (bars, cost) and the copy-trade simulator.

Fixtures in tests/fixtures/dex/ are REAL payloads captured 2026-10-25:
  rpc_signatures.json            getSignaturesForAddress (wallet 7KyEv..., an active bot)
  rpc_tx_buy_wsol.json           getTransaction jsonParsed, v1 tx: buys DOPE with wSOL on PumpSwap
  rpc_tx_sell_usdc(_2).json      sells DvjbEs... for USDC
  rpc_tx_transfer.json           plain SOL transfer (not a swap)
  rpc_tx_arb_noise.json          multi-hop arb touching the DOPE pool (no swap for its signer)
  gt_token_pools.json            /networks/solana/tokens/{DOPE}/pools (first 6 pools)
  gt_ohlcv_minute/hour/day.json  /pools/{pool}/ohlcv/{tf}
  gt_ohlcv_empty.json            ohlcv before the pool existed
  gt_ohlcv_180d_401.json         the public API's 180-day limit error
  helius_enhanced_page.json      NOT fetched (no key): built from the two real RPC txs above in
                                 Helius's documented enhanced-transaction shape (accountData,
                                 tokenTransfers, nativeTransfers)
Synthetic rows (clearly marked TEST*) are added only to exercise copy-trade exits and rugs.
Run: python tests/test_venue_dex.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_dex_")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import lab  # noqa: F401  (loads stored keys; we remove the ones that matter below)
from lab import config
from lab.data import solana_dl as S
from lab.data import store

for k in ("HELIUS_API_KEY",):
    os.environ.pop(k, None)

FX = pathlib.Path(__file__).parent / "fixtures" / "dex"
W = "7KyEvScKGoBPdroVYAy6v47XWjuuQFtPLjpWgZgMWEi"
DOPE = "33jENUQnjoitkMFpvNJcSHyLAHFWJuHwT6E3E8CNpump"
POOL = "6iep3EgqksbZwgzMBCyAJtiVtVYkCgL9BnPBEwLR8AGQ"
BUY_SIG = "3QsrhtBjnARHBJ3MHmv5ds8fuuego2XXUhx8Uect4RNZJW532pmpvcKxSpAFbhTQJUtGuamVp38t6gqRYFYTKw8F"
BUY_T = 1792905725


def J(name):
    return json.loads((FX / f"{name}.json").read_text())


NOW = pd.Timestamp(1792906680 + 3600, unit="s", tz="UTC")       # 1h after the last minute candle
S._now = lambda: NOW
S.GT_INTERVAL = 0
CALLS = []

TXS = {}
for f in ("rpc_tx_buy_wsol", "rpc_tx_sell_usdc", "rpc_tx_sell_usdc_2", "rpc_tx_transfer"):
    d = J(f)
    TXS[d["result"]["transaction"]["signatures"][0]] = d["result"]
SIGS = J("rpc_signatures")["result"]                           # newest first


def fake_rpc(method, params):
    CALLS.append(("rpc", method))
    if method == "getSignaturesForAddress":
        opt = params[1]
        out = list(SIGS)
        if opt.get("until"):
            i = [s["signature"] for s in out].index(opt["until"])
            out = out[:i]
        return out
    if method == "getTransaction":
        assert params[1]["encoding"] == "jsonParsed" and params[1]["maxSupportedTransactionVersion"] == 1
        return TXS.get(params[0])
    raise AssertionError(method)


def _candles(name, before, limit):
    lst = J(name)["data"]["attributes"]["ohlcv_list"]
    lst = sorted([c for c in lst if c[0] < before], key=lambda c: -c[0])[:limit]
    return {"data": {"attributes": {"ohlcv_list": lst}}, "meta": J(name).get("meta")}


HELIUS_PAGES = []


def fake_request(method, url, *, params=None, payload=None, **kw):
    params = params or {}
    if "helius" in url:
        CALLS.append(("helius", params.get("after-signature")))
        assert params["sort-order"] == "asc" and "gte-time" in params and params["type"] == "SWAP"
        return 200, (HELIUS_PAGES.pop(0) if HELIUS_PAGES else [])
    assert url.startswith(S.GT), url
    path = url[len(S.GT):]
    CALLS.append(("gt", path))
    if "/tokens/" in path:
        return 200, (J("gt_token_pools") if DOPE in path else {"data": []})
    before = params.get("before_timestamp", 2 ** 40)
    if before < (NOW - pd.Timedelta(days=180)).timestamp():
        return 401, J("gt_ohlcv_180d_401")
    if f"/pools/{POOL}/ohlcv/minute" in path:
        return 200, _candles("gt_ohlcv_minute", before, params["limit"])
    if f"/pools/{POOL}/ohlcv/hour" in path:
        return 200, _candles("gt_ohlcv_hour", before, params["limit"])
    return 200, J("gt_ohlcv_empty")


S._rpc = fake_rpc
S._request = fake_request


def n_calls(kind, sub=""):
    return sum(1 for c in CALLS if c[0] == kind and sub in str(c[1]))


def test_parsers():
    buy = S.parse_rpc(J("rpc_tx_buy_wsol"), W, "bot")
    assert len(buy) == 1 and buy[0]["side"] == "buy" and buy[0]["mint"] == DOPE
    assert abs(buy[0]["token_amount"] - 3555.578181) < 1e-9
    # SOL spent = wSOL out 0.129688834 + tip 125,600 lamports (fee 5,000 added back) = 0.129814434
    assert buy[0]["quote_symbol"] == "SOL" and abs(buy[0]["quote_amount"] - 0.129814434) < 1e-12
    sell = S.parse_rpc(J("rpc_tx_sell_usdc"), W, "bot")
    assert len(sell) == 1 and sell[0]["side"] == "sell" and sell[0]["quote_symbol"] == "USDC"
    assert abs(sell[0]["quote_amount"] - 120.785175) < 1e-9 and sell[0]["token_amount"] == 74432.0
    assert S.parse_rpc(J("rpc_tx_transfer"), "8LJVihTZq6nTxLfaSR4ZMK5P5Fq3jwYT7w9TihCByvVC") == []
    assert S.parse_rpc(J("rpc_tx_arb_noise"), "3U2tSmABCEnt9ePiRf2kyqgja3Bh58gtHjHvdWrZv7QF") == []
    # Helius shape (accountData path and transfers-only path) gives the same swaps
    for tx in J("helius_enhanced_page"):
        a = S.parse_helius(tx, W, "bot")
        b = S.parse_helius({k: v for k, v in tx.items() if k != "accountData"}, W, "bot")
        r = S.parse_rpc({"result": TXS[tx["signature"]]}, W, "bot")
        for x in (a, b):
            assert len(x) == 1 and x[0]["side"] == r[0]["side"] and abs(x[0]["quote_amount"] - r[0]["quote_amount"]) < 1e-9
    # Parsed Events envelope is accepted too
    tx = J("helius_enhanced_page")[1]
    env = {"signature": tx["signature"], "parserStatus": "OK",
           "parsed": {**{k: v for k, v in tx.items() if k not in ("signature", "timestamp", "accountData")},
                      "blockTime": tx["timestamp"]}}
    assert S.parse_helius(env, W)[0]["mint"] == DOPE
    # token-for-token and airdrops
    tt = S.infer_swaps("x", 1, 1, {"A": 5.0, "B": -2.0}, 0.0, "w")
    assert {(r["side"], r["mint"], r["quote_mint"]) for r in tt} == {("buy", "A", "B"), ("sell", "B", "A")}
    assert S.infer_swaps("x", 1, 1, {"A": 5.0}, 0.0, "w") == []
    print("parsers ok")


def test_swaps_rpc_and_helius(csv):
    try:
        S.swaps(source="helius", wallets_csv=csv)
        raise AssertionError("expected SystemExit without HELIUS_API_KEY")
    except SystemExit as e:
        assert "HELIUS_API_KEY" in str(e)
    empty = pathlib.Path(os.environ["MARKET_LAB_DATA"]) / "empty.csv"
    empty.write_text("address,label,source_url\n# nothing verified yet\n")
    try:
        S.swaps(wallets_csv=empty)
        raise AssertionError("expected SystemExit on empty wallet list")
    except SystemExit:
        pass

    S.swaps(source="auto", since="2026-10-01", wallets_csv=csv)           # no key -> RPC fallback
    df = pd.read_parquet(S.SWAPS)
    assert len(df) == 3 and set(df["side"]) == {"buy", "sell"}, df
    assert str(df["block_time"].dt.tz) == config.TZ
    assert (df["available"] == df["block_time"].dt.tz_localize(None)).all()        # real-time on-chain
    assert df.loc[df["quote_symbol"] == "USDC", "usd_value"].notna().all()
    assert df.loc[df["quote_symbol"] == "SOL", "usd_value"].isna().all()           # no SOL/USD bars in the lake yet
    assert not df.duplicated(S.SWAP_KEYS).any()
    gets = n_calls("rpc", "getTransaction")
    S.swaps(source="rpc", since="2026-10-01", wallets_csv=csv)            # state: nothing newer
    assert n_calls("rpc", "getTransaction") == gets
    S.STATE.unlink()                                                        # full overlap re-run
    S.swaps(source="rpc", since="2026-10-01", wallets_csv=csv)
    assert len(pd.read_parquet(S.SWAPS)) == 3
    # capped run processes the OLDEST signatures first (no gap on the next run)
    S.STATE.unlink()
    rows = S.rpc_wallet(W, "bot", 0, max_tx=1)
    assert [r["signature"] for r in rows] == [BUY_SIG]

    os.environ["HELIUS_API_KEY"] = "dummy-test-value"
    try:
        HELIUS_PAGES.extend([J("helius_enhanced_page")])
        S.swaps(source="helius", since="2026-10-01", wallets_csv=csv)
    finally:
        os.environ.pop("HELIUS_API_KEY", None)
    df = pd.read_parquet(S.SWAPS)
    assert len(df) == 3 and (df.loc[df["signature"].isin([t["signature"] for t in J("helius_enhanced_page")]), "source"]
                             == "helius").all()
    st = pd.read_parquet(S.STATE)
    assert int(st.loc[st["source"] == "helius", "newest_time"].iloc[0]) == BUY_T
    print("swaps ok")


def test_prices_and_venue():
    S.prices(max_pools=10)
    p = pd.read_parquet(S.POOLS)
    assert S.top_pool("solana", DOPE, p) == POOL and (p["mint"] == DOPE).sum() == 6
    assert S.top_pool("solana", "DvjbEsdca43oQcw2h3HW1CT7N3x5vRcr3QrvTUHnXvgV", p) is None   # "no pool" remembered
    m = sorted((config.BARS / "asset_class=dex" / f"symbol=solana_{POOL}").glob("*.parquet"))
    bars = pd.concat(pd.read_parquet(f) for f in m)
    exp_n = sum(1 for c in J("gt_ohlcv_minute")["data"]["attributes"]["ohlcv_list"] if c[0] >= BUY_T - 1800)
    assert 20 < exp_n < 100   # window starts 30 min before the first trade
    assert len(bars) == exp_n and bars.index.is_unique and str(bars.index.tz) == config.TZ
    assert {"open", "high", "low", "close", "volume"} <= set(bars.columns)
    i0 = len(CALLS)
    S.prices(max_pools=10)                                   # everything covered, pools fresh -> no calls
    assert not [c for c in CALLS[i0:] if c[0] == "gt"], CALLS[i0:]
    bars2 = pd.concat(pd.read_parquet(f) for f in m)
    assert len(bars2) == exp_n

    # 180-day public limit is handled, not raised
    b, cf = S.gt_ohlcv("solana", POOL, "minute", NOW - pd.Timedelta(days=400), NOW - pd.Timedelta(days=300))
    assert b.empty and cf > NOW - pd.Timedelta(days=400)

    from lab.alpha import venues
    v, sym = venues.split(f"dex:solana/{DOPE}")
    one = v.bars(sym, freq="1m")
    assert len(one) == exp_n and one.index.is_monotonic_increasing
    assert 0 < len(v.bars(f"solana/{POOL}", start="2026-10-25 01:30", freq="1m")) < exp_n
    d = v.bars(sym, freq="1d")
    assert len(d) >= 1 and d["close"].notna().all(), d     # only days fully inside hourly coverage
    assert f"solana/{POOL}" in v.assets()
    c1, c10 = v.cost(sym, None, 1_000), v.cost(sym, None, 10_000)
    exp = 2 * (0.003 + 0.005 + 0.20 / 1_000 + 2 * 1_000 / 257496.9907)          # pumpswap, liquidity snapshot
    assert abs(c1 - exp) < 1e-9 and c10 > c1, (c1, exp)
    from lab.alpha.venues import dex as V
    li = V.liquidity_info("solana", POOL, pd.Timestamp(BUY_T, unit="s", tz="UTC"))
    assert li["lookahead"] and li["dex"] == "pumpswap"                  # snapshot taken after the trade
    print("prices + venue ok")


def _add_test_rows():
    t = pd.Timestamp(BUY_T, unit="s", tz="UTC").tz_convert(config.TZ)
    base = {"slot": 0, "network": "solana", "wallet": W, "label": "bot", "n_tokens": 1, "source": "TEST",
            "usd_value": np.nan, "price_usd": np.nan}
    rows = [
        {**base, "signature": "TESTSELL1", "block_time": t + pd.Timedelta(minutes=5), "side": "sell", "mint": DOPE,
         "token_amount": 3555.578181 / 2, "quote_mint": S.SOL, "quote_symbol": "SOL", "quote_amount": 0.07},
        {**base, "signature": "TESTSELL2", "block_time": t + pd.Timedelta(minutes=12), "side": "sell", "mint": DOPE,
         "token_amount": 3555.578181 / 2, "quote_mint": S.SOL, "quote_symbol": "SOL", "quote_amount": 0.08},
        {**base, "signature": "TESTRUG", "block_time": t, "side": "buy", "mint": "TESTRUGMINT",
         "token_amount": 1e6, "quote_mint": S.SOL, "quote_symbol": "SOL", "quote_amount": 1.0},
        {**base, "signature": "TESTNODATA", "block_time": t, "side": "buy", "mint": "TESTNODATAMINT",
         "token_amount": 1e6, "quote_mint": S.SOL, "quote_symbol": "SOL", "quote_amount": 1.0},
    ]
    df = pd.DataFrame(rows)
    df["price_in_quote"] = df["quote_amount"] / df["token_amount"]
    df["available"] = df["block_time"].dt.tz_localize(None)
    store.upsert(S.SWAPS, df[S.SWAP_COLS], S.SWAP_KEYS, sort=["block_time", "signature"])
    pools = pd.DataFrame([{"network": "solana", "mint": m, "pool": pl, "rank": 0, "dex": "pumpswap", "liquidity_usd": 50_000.0,
                           "fetched_at": NOW, "fetched_date": NOW.tz_convert(None).normalize()}
                          for m, pl in (("TESTRUGMINT", "TESTRUGPOOL"), ("TESTNODATAMINT", "TESTNODATAPOOL"))])
    store.upsert(S.POOLS, pools, ["network", "mint", "pool", "fetched_date"])
    # the rug pool's window WAS downloaded and had no candles; placebo pool = a copy of DOPE's bars
    cov = [{"network": "solana", "pool": "TESTRUGPOOL", "tf": "minute", "start": t.tz_convert("UTC") - pd.Timedelta("30min"),
            "end": t.tz_convert("UTC") + pd.Timedelta(days=4), "n_bars": 0, "fetched_at": NOW}]
    c = S.coverage()
    dope_cov = c[(c["pool"] == POOL) & (c["tf"] == "minute")].iloc[0]
    cov.append({**dope_cov.to_dict(), "pool": "TESTPLACEBOPOOL"})
    store.upsert(S.COVER, pd.DataFrame(cov), ["network", "pool", "tf", "start"])
    src = config.BARS / "asset_class=dex" / f"symbol=solana_{POOL}"
    dst = config.BARS / "asset_class=dex" / "symbol=solana_TESTPLACEBOPOOL"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.parquet"):
        pd.read_parquet(f).to_parquet(dst / f.name)
    snaps = pd.DataFrame([{"snapshot": NOW - pd.Timedelta(days=1), "network": "solana", "list": "new_pools",
                           "pool": "TESTPLACEBOPOOL", "created": NOW - pd.Timedelta(days=2), "liquidity_usd": 40_000.0,
                           "dex": "pumpswap"}])
    snaps.to_parquet(S.OUT / "meme_snapshots.parquet", index=False)
    return t


def test_copytrade():
    from lab.alpha import copytrade as C
    t = _add_test_rows()
    bars = pd.concat(pd.read_parquet(f) for f in (config.BARS / "asset_class=dex" / f"symbol=solana_{POOL}").glob("*.parquet")).sort_index()

    def first_open(x):
        b = bars[bars.index >= x]
        return b.index[0], b["open"].iloc[0]

    tr = C.copy_trades(W, latency_s=5, exit="mirror", max_position_usd=500)
    sk = tr.attrs["skipped"]
    assert sk.get("entry_no_data") == 1 and sk.get("no_pool", 0) == 0, sk      # DvjbEs sells have no buy -> no lot
    assert len(tr) == 2, tr
    real = tr[tr["asset"] == f"dex:solana/{POOL}"].iloc[0]
    e_ts, e_px = first_open(t + pd.Timedelta(seconds=5))
    assert real["entry_ts"] == e_ts and abs(real["entry_px"] - e_px) < 1e-15
    x1 = first_open(t + pd.Timedelta(minutes=5, seconds=5))[1]
    x2_ts, x2 = first_open(t + pd.Timedelta(minutes=12, seconds=5))
    assert abs(real["gross_ret"] - ((0.5 * x1 + 0.5 * x2) / e_px - 1)) < 1e-12
    assert real["exit_ts"] == x2_ts and real["n_exits"] == 2 and not real["dead"]
    assert real["cost"] > 0.015 and abs(real["ret"] - (real["gross_ret"] - real["cost"])) < 1e-12
    assert real["liq_lookahead"] and real["notional_usd"] == 500
    rug = tr[tr["asset"] == "dex:solana/TESTRUGPOOL"].iloc[0]
    assert rug["dead"] and rug["ret"] == -1.0 and rug["gross_ret"] == -1.0
    for col in ("entry_ts", "exit_ts"):
        assert str(pd.DatetimeIndex(tr[col]).tz) == config.TZ
    assert (tr["exit_ts"] >= tr["entry_ts"]).all()

    h = C.copy_trades(W, latency_s=5, exit="hold_minutes", hold_minutes=15)
    hr = h[h["asset"] == f"dex:solana/{POOL}"].iloc[0]
    xh = first_open(t + pd.Timedelta(seconds=5) + pd.Timedelta(minutes=15))[1]
    assert abs(hr["gross_ret"] - (xh / e_px - 1)) < 1e-12

    p = C.copy_trades(W, latency_s=5, exit="hold_minutes", hold_minutes=15, placebo_seed=1, dead_gap_minutes=10)
    assert len(p) == 3 and (p["asset"] == "dex:solana/TESTPLACEBOPOOL").all() and p["placebo"].all()   # same count
    p24 = C.copy_trades(W, latency_s=5, exit="hold_minutes", hold_minutes=15, placebo_seed=1)
    assert len(p24) == 0 and p24.attrs["skipped"].get("placebo_unmatched") == 3   # window + 24h gap not downloaded
    pt = C.copy_trades(W, latency_s=5, exit="hold_minutes", hold_minutes=15, placebo_seed=2, placebo="time",
                       dead_gap_minutes=10)
    assert (pt["asset"] == f"dex:solana/{POOL}").any()
    pt2 = C.copy_trades(W, latency_s=5, exit="hold_minutes", hold_minutes=15, placebo_seed=2, placebo="time",
                        dead_gap_minutes=10)
    assert pt["entry_ts"].tolist() == pt2["entry_ts"].tolist()           # seeded = reproducible

    st = C.wallet_stats(W)
    s = st["summary"]
    assert s["unit"] == "SOL" and s["n_closed"] >= 1
    dope = st["per_token"].set_index("mint").loc[DOPE]
    assert abs(dope["realized_pnl"] - (0.15 - 0.129814434)) < 1e-9 and dope["closed"]
    assert abs(dope["hold_hours"] - 12 / 60) < 1e-9
    assert 0 < s["top1_share"] <= 1 and len(st["by_month"]) >= 1
    print("copytrade ok")


def test_evm():
    t = pd.Timestamp("2026-10-20 15:00", tz="UTC")
    tr = pd.DataFrame([
        {"label": "fund", "chain": "base", "wallet": "0xabc", "block": 1, "ts": t, "hash": "0xh1", "log_index": "1",
         "token": "WETH", "contract": "0x4200000000000000000000000000000000000006", "from": "0xabc", "to": "0xpool",
         "amount": 0.5, "direction": "out", "available": t.tz_localize(None)},
        {"label": "fund", "chain": "base", "wallet": "0xabc", "block": 1, "ts": t, "hash": "0xh1", "log_index": "2",
         "token": "MEME", "contract": "0xMEME", "from": "0xpool", "to": "0xabc", "amount": 1000.0, "direction": "in",
         "available": t.tz_localize(None)},
        {"label": "fund", "chain": "base", "wallet": "0xabc", "block": 2, "ts": t, "hash": "0xh2", "log_index": "1",
         "token": "AIR", "contract": "0xAIR", "from": "0xspam", "to": "0xabc", "amount": 5.0, "direction": "in",
         "available": t.tz_localize(None)},
    ])
    tr.to_parquet(S.OUT / "wallet_transfers.parquet", index=False)
    S.evm_swaps()
    S.evm_swaps()
    e = pd.read_parquet(S.EVM_SWAPS)
    assert len(e) == 1 and e["side"].iloc[0] == "buy" and e["mint"].iloc[0] == "0xmeme" and e["network"].iloc[0] == "base"
    assert e["quote_symbol"].iloc[0] == "WETH" and e["quote_amount"].iloc[0] == 0.5
    print("evm ok")


def main():
    csv = pathlib.Path(os.environ["MARKET_LAB_DATA"]) / "sol_wallets.csv"
    csv.write_text(f"address,label,source_url\n{W},bot,https://solscan.io/account/{W}\n")
    test_parsers()
    test_swaps_rpc_and_helius(csv)
    test_prices_and_venue()
    test_copytrade()
    test_evm()
    print("ok")


if __name__ == "__main__":
    main()
