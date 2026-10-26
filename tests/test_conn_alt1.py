"""Offline checks for predmkt_dl (Kalshi + Polymarket), onchain_dl and gdelt_dl.

Real payloads captured on 2026-10-25 live in tests/fixtures/alt1/ (trimmed). The only
synthetic payloads are the Etherscan tokentx success pages (needs a key to capture); the
Etherscan error payloads are real. lab.data.http.get is monkeypatched, nothing hits the net.
Run:  python tests/test_conn_alt1.py
"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config
from lab.data import http

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "alt1"
CALLS = []
ROUTES = []          # (predicate(url, params) -> bool, responder(url, params) -> bytes | None)


def fx(name) -> bytes:
    return (FX / name).read_bytes()


def fake_get(url, *, params=None, **kw):
    params = dict(params or {})
    CALLS.append((url, params))
    for pred, resp in ROUTES:
        if pred(url, params):
            out = resp(url, params)
            if out is None and not kw.get("ok404"):
                raise RuntimeError(f"404 {url}")
            return out
    raise AssertionError(f"unexpected request {url} {params}")


http.get = fake_get

from lab.data import gdelt_dl, onchain_dl, predmkt_dl  # noqa: E402

D = pd.Timestamp


def route(pred, resp):
    ROUTES.append((pred, resp if callable(resp) else (lambda u, p, r=resp: r)))


# ------------------------------------------------------------------ Kalshi
def kalshi_checks():
    ROUTES.clear(); CALLS.clear()
    K = predmkt_dl.KALSHI
    empty = json.dumps({"cursor": "", "markets": []}).encode()
    route(lambda u, p: u == f"{K}/historical/cutoff", fx("kalshi_cutoff.json"))
    route(lambda u, p: u == f"{K}/historical/markets",
          lambda u, p: fx("kalshi_markets_hist.json") if p["series_ticker"] == "KXFED" else empty)
    route(lambda u, p: u == f"{K}/markets",
          lambda u, p: fx("kalshi_markets_live.json") if p["series_ticker"] == "KXFED" else empty)
    route(lambda u, p: u.endswith("/series/KXFED/markets/KXFED-27DEC-T4.00/candlesticks"), fx("kalshi_candles_live.json"))
    route(lambda u, p: u.endswith("/historical/markets/KXFED-26JUN-T3.50/candlesticks"), fx("kalshi_candles_hist.json"))
    route(lambda u, p: u.endswith("/series/KXFED/markets/KXFED-26JUN-T3.50/candlesticks"), None)    # 404 on live tier

    predmkt_dl.kalshi(["KXFED", "KXNOPE"])
    assert all(p.get("limit", 0) <= 1000 for _, p in CALLS)
    assert not any("status" in p for u, p in CALLS if u.endswith("/markets"))
    hist_calls = [u for u, _ in CALLS if "/historical/markets/KXFED-26JUN-T3.50/candlesticks" in u]
    assert len(hist_calls) == 1, "settled-before-cutoff market must use the historical candles path"
    assert not any("/series/KXFED/markets/KXFED-26JUN" in u for u, _ in CALLS), "should go straight to historical"

    px = pd.read_parquet(config.LAKE / "predmkt" / "prices.parquet")
    live = px[px["id"] == "KXFED-27DEC-T4.00"].set_index("date")
    # candle ending 2026-09-29 04:00 UTC (= 00:00 ET) describes NY day 2026-09-28
    r = live.loc[D("2026-09-28")]
    assert abs(r["prob"] - 0.97) < 1e-9 and r["prob_src"] == "trade", r
    assert r["available"] == D("2026-09-29")
    assert r["volume"] == 50051.0 and r["open_interest"] == 50051.0
    assert str(r["ts"].tz) == config.TZ
    # no trade that day: bid/ask mid
    r = live.loc[D("2026-10-22")]
    assert abs(r["prob"] - 0.87) < 1e-9 and r["prob_src"] == "mid"
    assert r["available"] == D("2026-10-23")
    assert live["prob"].notna().all()
    h = px[px["id"] == "KXFED-26JUN-T3.50"].set_index("date")
    assert abs(h.loc[D("2026-05-05"), "prob"] - 0.95) < 1e-9 and h.loc[D("2026-05-05"), "volume"] == 210.19

    mk = pd.read_parquet(config.LAKE / "predmkt" / "markets.parquet").set_index("id")
    assert "result" not in mk.columns and {"final_result", "settled_ts", "settled_date", "final_available"} <= set(mk.columns)
    s = mk.loc["KXFED-26JUN-T3.50"]
    assert s["final_result"] == "yes" and s["settled_date"] == D("2026-06-17") and s["final_available"] == D("2026-06-18")
    a = mk.loc["KXFED-27DEC-T4.00"]
    assert pd.isna(a["final_result"]) and pd.isna(a["settled_ts"]) and a["volume"] == 50070.0
    n_px, n_mk = len(px), len(mk)

    # second run: no duplicates, settled market's candles are not refetched
    CALLS.clear()
    predmkt_dl.kalshi(["KXFED"])
    assert not any("/historical/markets/KXFED-26JUN-T3.50/candlesticks" in u for u, _ in CALLS)
    px2 = pd.read_parquet(config.LAKE / "predmkt" / "prices.parquet")
    assert len(px2) == n_px and len(pd.read_parquet(config.LAKE / "predmkt" / "markets.parquet")) == n_mk
    assert not px2.duplicated(["venue", "id", "date"]).any()

    # legacy integer-cent payloads still parse
    old = predmkt_dl._j
    predmkt_dl._j = lambda url, **k: {"candlesticks": [{"end_period_ts": 1584504000, "price": {"close": 87}, "volume": 10}]}
    c = predmkt_dl.kalshi_candles("KXFED", "X", 0, 1)
    predmkt_dl._j = old
    assert abs(c["prob"].iat[0] - 0.87) < 1e-9 and c["date"].iat[0] == D("2020-03-17")

    # --discover keyword filter
    ROUTES.insert(0, (lambda u, p: u == f"{K}/series", lambda u, p: fx("kalshi_series.json")))
    d = predmkt_dl.kalshi_discover(["tariff"])
    assert set(d["ticker"]) == {"KXEFFTARIFF", "KXTARIFFREVENUE"}
    assert "KXTARIFF" not in predmkt_dl.KALSHI_DEFAULT and "KXEFFTARIFF" in predmkt_dl.KALSHI_DEFAULT
    print("kalshi ok")


# ------------------------------------------------------------------ Polymarket
def poly_checks():
    ROUTES.clear(); CALLS.clear()
    G, C = predmkt_dl.GAMMA, predmkt_dl.CLOB
    route(lambda u, p: u == f"{G}/public-search",
          lambda u, p: fx("poly_search_p1.json") if p.get("page", 1) == 1 else fx("poly_search_p2.json"))
    pm = json.loads(fx("poly_markets.json"))
    route(lambda u, p: u == f"{G}/markets",
          lambda u, p: json.dumps(pm if p["offset"] == 0 else []).encode())

    def hist(u, p):
        assert str(p["market"]).isdigit(), "prices-history needs the clob token id, not the conditionId"
        assert p["interval"] == "max" and p["fidelity"] == 1440
        return fx("poly_history.json")
    route(lambda u, p: u == f"{C}/prices-history", hist)

    predmkt_dl.polymarket(["fed rate"], closed=True)
    sc = [p for u, p in CALLS if u.endswith("/public-search")]
    assert [p["page"] for p in sc] == [1, 2] and all(p["limit_per_type"] == 50 for p in sc)
    assert all("events_status" not in p for p in sc)
    mk = pd.read_parquet(config.LAKE / "predmkt" / "markets.parquet")
    mk = mk[mk["venue"] == "polymarket"].set_index("id")
    assert len(mk) == 5
    closed = mk[mk["status"] == "closed"]
    assert len(closed) == 1 and closed["final_result"].iat[0] == '["0", "1"]' and closed["settled_ts"].notna().all()
    assert mk.loc[mk["status"] == "active", "final_result"].isna().all()
    assert mk.loc[mk["status"] == "active", "settled_ts"].isna().all()
    px = pd.read_parquet(config.LAKE / "predmkt" / "prices.parquet")
    p1 = px[(px["venue"] == "polymarket")].sort_values("ts")
    first = p1[p1["id"] == p1["id"].iat[0]].iloc[0]
    # 2026-06-24 00:00:04 UTC = 2026-06-23 20:00 ET -> NY day 06-23, usable at the 06-24 open
    assert first["date"] == D("2026-06-23") and first["available"] == D("2026-06-24") and first["prob"] == 0.49
    n = len(px)
    predmkt_dl.polymarket(["fed rate"], closed=True)
    assert len(pd.read_parquet(config.LAKE / "predmkt" / "prices.parquet")) == n

    # active only: events_status passed, closed markets dropped
    CALLS.clear()
    ms = predmkt_dl.poly_markets("fed rate", closed=False)
    assert all(p.get("events_status") == "active" for u, p in CALLS if u.endswith("/public-search"))
    assert ms and not any(m.get("closed") for m in ms)
    # no-query listing pages by the returned page size (gamma caps at 100)
    CALLS.clear()
    ms = predmkt_dl.poly_markets(None, closed=False)
    offs = [p["offset"] for u, p in CALLS if u.endswith("/markets")]
    assert offs == [0, len(pm)] and all(p["limit"] == 100 for u, p in CALLS if u.endswith("/markets"))
    # YES token chosen by outcome name, not position
    tok = predmkt_dl._listish(pm[0]["clobTokenIds"])
    m = dict(pm[0], outcomes='["No", "Yes"]')
    CALLS.clear(); predmkt_dl.poly_history(m)
    assert CALLS[-1][1]["market"] == tok[1]
    print("polymarket ok")


# ------------------------------------------------------------------ onchain
def onchain_checks():
    ROUTES.clear(); CALLS.clear()
    onchain_dl._utc_today = lambda: D("2026-10-25")
    route(lambda u, p: "stablecoincharts/all" in u, fx("llama_stable.json"))
    route(lambda u, p: u.endswith("/v2/historicalChainTvl"), fx("llama_tvl.json"))
    route(lambda u, p: "/v2/historicalChainTvl/" in u, fx("llama_tvl_base.json"))
    route(lambda u, p: "overview/dexs" in u, fx("llama_dex.json"))
    onchain_dl.defillama()
    df = pd.read_parquet(config.LAKE / "onchain" / "defillama_daily.parquet")
    assert df["date"].max() == D("2026-10-24"), "today's partial UTC row must be dropped"
    sat = df.set_index("date").loc[D("2026-10-24")]
    assert sat["available"] == D("2026-10-26") and sat["dex_volume_usd"] > 0 and sat["stablecoin_supply_usd"] > 1e11
    assert df.set_index("date").loc[D("2026-10-22"), "available"] == D("2026-10-23")
    assert "fetched_at" in df and df["date"].is_unique
    n = len(df)
    onchain_dl.defillama()
    assert len(pd.read_parquet(config.LAKE / "onchain" / "defillama_daily.parquet")) == n

    # memes + lifecycle
    route(lambda u, p: u.endswith("_pools"), fx("gecko_trending.json"))
    route(lambda u, p: "/ohlcv/day" in u, fx("gecko_ohlcv.json"))
    onchain_dl.memes(pages=1)
    onchain_dl.memes(pages=1)
    snaps = pd.read_parquet(config.LAKE / "onchain" / "meme_snapshots.parquet")
    assert snaps["snapshot"].nunique() == 2 and len(snaps) == 2 * 4 * 2 * 3 and "available" in snaps
    for i in (1, 2, 3):             # one pool per run: the backlog drains, nothing starves
        onchain_dl.lifecycle(max_pools=1)
        lc = pd.read_parquet(config.LAKE / "onchain" / "meme_lifecycle.parquet")
        assert len(lc) == i, len(lc)
    assert not lc.duplicated(["network", "pool"]).any()
    assert {"as_of", "age_days_at_as_of", "x_peak_multiple", "x_dead", "first_seen"} <= set(lc.columns)
    assert "peak_multiple" not in lc.columns and (lc["as_of"] == D("2026-10-24")).all()
    assert (lc["x_days_tracked"] == 14).all(), "today's partial candle must be excluded"
    onchain_dl.lifecycle(max_pools=1)       # 12 (network, pool) pairs in the snapshots: keeps draining
    assert len(pd.read_parquet(config.LAKE / "onchain" / "meme_lifecycle.parquet")) == 4

    # wallets
    os.environ.pop("ETHERSCAN_API_KEY", None)
    try:
        onchain_dl.wallets(); raise AssertionError("missing key must SystemExit")
    except SystemExit:
        pass
    os.environ["ETHERSCAN_API_KEY"] = "offline-test"
    wf = pathlib.Path(os.environ["MARKET_LAB_DATA"]) / "wallets.csv"
    wf.write_text("label,chain,address\nfund,ethereum,0xAbC0000000000000000000000000000000000001\n"
                  "basefund,base,0x0000000000000000000000000000000000000002\n"
                  "basefund2,base,0x0000000000000000000000000000000000000003\n")
    onchain_dl.WALLETS = wf
    addr = "0xabc0000000000000000000000000000000000001"
    # synthetic tokentx history: 1500 transfers, 3 per block, blocks 100..599
    txs = [{"blockNumber": str(100 + i // 3), "timeStamp": str(1790000000 + i * 60), "hash": f"0x{i:064x}",
            "logIndex": str(i % 3), "from": "0xdead", "to": addr, "value": str(10 ** 18), "tokenDecimal": "18",
            "tokenSymbol": "USDC", "contractAddress": "0xc0ffee"} for i in range(1500)]

    def es(u, p):
        if p["chainid"] == 8453:
            return fx("etherscan_free_tier.json")
        assert p["page"] * p["offset"] <= 10000
        sel = [t for t in txs if int(t["blockNumber"]) >= p["startblock"]][:p["offset"]]
        if not sel:
            return json.dumps({"status": "0", "message": "No transactions found", "result": []}).encode()
        return json.dumps({"status": "1", "message": "OK", "result": sel}).encode()
    route(lambda u, p: "etherscan.io" in u, es)
    CALLS.clear()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        onchain_dl.wallets()
    log = out.getvalue()
    assert "WARNING basefund (base)" in log and "Free API access is not supported" in log, log
    assert "basefund2: skipped" in log
    assert sum(1 for u, p in CALLS if "etherscan" in u and p["chainid"] == 8453) == 1
    wt = pd.read_parquet(config.LAKE / "onchain" / "wallet_transfers.parquet")
    assert len(wt) == 1500 and not wt.duplicated(["hash", "log_index"]).any(), len(wt)
    assert "available" in wt and wt["block"].max() == 599
    starts = [p["startblock"] for u, p in CALLS if "etherscan" in u and p["chainid"] == 1]
    assert starts[0] == 0 and starts[1] == 433, starts      # page 1 ended in block 433: re-read it
    # rerun: resumes from the newest stored block, adds nothing new
    CALLS.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        onchain_dl.wallets()
    assert [p["startblock"] for u, p in CALLS if "etherscan" in u and p["chainid"] == 1][0] == 599
    assert len(pd.read_parquet(config.LAKE / "onchain" / "wallet_transfers.parquet")) == 1500
    print("onchain ok")


# ------------------------------------------------------------------ GDELT
def gdelt_checks():
    ROUTES.clear(); CALLS.clear()
    route(lambda u, p: u.endswith("/20261023.export.CSV.zip"), fx("gdelt_20261023.export.CSV.zip"))
    route(lambda u, p: "gdeltproject.org/events/" in u, None)            # not published yet
    gdelt_dl.download("2026-10-22", "2026-10-24")
    assert all(u.startswith("https://") for u, _ in CALLS)
    d = pd.read_parquet(config.NEWS / "gdelt_daily.parquet")
    t = pd.read_parquet(config.NEWS / "gdelt_top.parquet")
    assert len(d) == 1 and d["date"].iat[0] == D("2026-10-23") and d["available"].iat[0] == D("2026-10-26")
    assert d["events"].iat[0] > 300 and 0 <= d["conflict_share"].iat[0] <= 1
    assert len(t) > 0 and (t["available"] == D("2026-10-26")).all()
    nt = len(t)
    gdelt_dl.download("2026-10-20", "2026-10-24")         # overlapping rerun
    assert len(pd.read_parquet(config.NEWS / "gdelt_daily.parquet")) == 1
    assert len(pd.read_parquet(config.NEWS / "gdelt_top.parquet")) == nt
    z = gdelt_dl.add_zscores(pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "articles": 10,
                                           "fight_articles": 1, "conflict_share": 0.1, "tone": -1.0}))
    assert (z["available"] - z["date"]).dt.days.min() >= 1
    print("gdelt ok")


if __name__ == "__main__":
    kalshi_checks()
    poly_checks()
    onchain_checks()
    gdelt_checks()
    print("ok")
