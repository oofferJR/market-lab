"""v3 end-to-end on fake data: every new domain -> lake -> chunks (periods, paths,
experiments) -> sectors -> every new tool -> MCP tool list. Also parser checks on
sample payloads in each source's real format.

    python tests/test_v3.py
"""
import os
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
import asyncio
import io
import json
import pathlib
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_ai_layer as base          # sets MARKET_LAB_DATA to a temp dir, builds v2 fixtures

import numpy as np
import pandas as pd

from lab import config, lake
from lab.data import cex_dl, predmkt_dl, sectors_dl

rng = np.random.default_rng(7)
days = base.days


def v3_fixtures():
    # sectors: tag the fake universe with real-looking SIC codes
    syms = config.STOCKS + config.ETFS + [f"T{i:03d}" for i in range(300)]
    sics = [1040, 2834, 3674, 6022, 3760, 4512, 6798, 7372, 1311, 4911]
    df = pd.DataFrame({"cik": range(len(syms)), "name": [f"{s} CORP" for s in syms], "symbol": syms, "exchange": "NYSE",
                       "sic": [str(sics[i % len(sics)]) for i in range(len(syms))]})
    df["sic_description"] = "x"; df["state"] = "NY"
    df[["industry", "sector"]] = df["sic"].apply(lambda s: pd.Series(sectors_dl.sic_to_industry(s)))
    df.to_parquet(config.FUNDAMENTALS / "sectors.parquet", index=False)
    # prediction markets
    out = config.LAKE / "predmkt"; out.mkdir(exist_ok=True)
    pd.DataFrame({"venue": ["kalshi", "polymarket"], "id": ["KXFED-20MAR", "0xabc"], "event": ["KXFED-20MAR", "fed-cut"],
                  "series": ["KXFED", None], "title": ["Fed cuts rates in March 2020?", "Fed emergency cut before April?"],
                  "subtitle": ["", ""], "open_time": pd.to_datetime(["2020-01-02", "2020-02-01"], utc=True),
                  "close_time": pd.to_datetime(["2020-03-18", "2020-04-01"], utc=True), "result": ["yes", "['1','0']"],
                  "volume": [50000.0, 120000.0]}).to_parquet(out / "markets.parquet", index=False)
    d = pd.date_range("2020-01-02", "2020-03-18", tz="UTC")
    pr = pd.concat([pd.DataFrame({"venue": "kalshi", "id": "KXFED-20MAR", "ts": d, "prob": np.linspace(0.1, 0.99, len(d)),
                                  "volume": 100, "open_interest": 1000}),
                    pd.DataFrame({"venue": "polymarket", "id": "0xabc", "ts": d, "prob": np.linspace(0.05, 0.97, len(d)),
                                  "volume": None, "open_interest": None})])
    pr["date"] = pr["ts"].dt.tz_convert(config.TZ).dt.tz_localize(None).dt.normalize()
    pr.to_parquet(out / "prices.parquet", index=False)
    # crypto funding + defi
    cd = config.LAKE / "crypto_derivs"; cd.mkdir(exist_ok=True)
    ts = pd.date_range(base.START, base.END, freq="8h", tz="UTC")
    pd.DataFrame({"exchange": "okx", "pair": "BTC/USDT:USDT", "ts": ts,
                  "funding_rate": 0.0001 + rng.normal(0, 0.00005, len(ts))}).to_parquet(cd / "funding.parquet", index=False)
    oc = config.LAKE / "onchain"; oc.mkdir(exist_ok=True)
    dd = pd.date_range(base.START, base.END)
    pd.DataFrame({"date": dd, "stablecoin_supply_usd": 3e10 * np.exp(np.cumsum(rng.normal(0.001, 0.003, len(dd)))),
                  "defi_tvl_usd": 1e10, "dex_volume_usd": 1e9, "available": dd + pd.Timedelta(days=1)}
                 ).to_parquet(oc / "defillama_daily.parquet", index=False)
    pd.DataFrame({"network": "solana", "pool": [f"p{i}" for i in range(50)], "name": "MEME / SOL",
                  "created": pd.Timestamp("2021-01-01", tz="UTC"), "days_tracked": 30,
                  "first_price": 1.0, "peak_multiple": rng.lognormal(1, 1.2, 50), "days_to_peak": rng.integers(0, 10, 50),
                  "last_vs_peak": rng.random(50) * 0.3, "last_vs_first": rng.random(50), "last_day_volume": 500.0,
                  "dead": rng.random(50) < 0.8}).to_parquet(oc / "meme_lifecycle.parquet", index=False)
    # ownership
    ow = config.LAKE / "ownership"; ow.mkdir(exist_ok=True)
    pd.DataFrame({"symbol": "NVDA", "owner": ["Jensen Huang", "Director A"], "title": ["CEO", ""],
                  "relationship": ["Officer", "Director"], "trans_date": pd.to_datetime(["2020-03-12", "2020-03-13"]),
                  "filing_date": pd.to_datetime(["2020-03-14", "2020-03-16"]), "trans_code": ["S", "P"],
                  "trans_shares": [50000, 10000], "trans_pricepershare": [240.0, 230.0],
                  "acq_disp": ["D", "A"], "value_usd": [12e6, 2.3e6]}).to_parquet(ow / "insider_trades.parquet", index=False)
    pd.DataFrame({"date": days, "symbol": "NVDA", "short_volume": 4e6, "short_exempt_volume": 1e4,
                  "total_volume": 1e7, "short_ratio": 0.4 + rng.normal(0, 0.05, len(days))}
                 ).to_parquet(ow / "finra_short_volume.parquet", index=False)
    # biotech
    bt = config.LAKE / "biotech"; bt.mkdir(exist_ok=True)
    pd.DataFrame({"date": pd.to_datetime(["2020-12-18", "2020-06-01"]), "application": ["BLA1", "NDA2"],
                  "sponsor": ["MODERNA TX", "VERTEX PHARMS"], "brands": ["SPIKEVAX", "TRIKAFTA"],
                  "submission_type": ["ORIG", "SUPPL"], "class": "", "priority": ["PRIORITY", "STANDARD"],
                  "original_approval": [True, False], "symbol": ["MRNA", "VRTX"]}).to_parquet(bt / "fda_approvals.parquet", index=False)
    pd.DataFrame({"sponsor_query": "MODERNA", "lead_sponsor": "ModernaTX, Inc.", "nct_id": "NCT04470427",
                  "title": "A Study to Evaluate Efficacy of mRNA-1273 Vaccine", "status": "COMPLETED", "phase": "PHASE3",
                  "start": pd.to_datetime(["2020-07-27"]), "primary_completion": pd.to_datetime(["2020-11-15"]),
                  "results_posted": pd.to_datetime(["2021-02-01"]), "conditions": "COVID-19"}
                 ).to_parquet(bt / "clinical_trials.parquet", index=False)
    # attention
    at = config.LAKE / "attention"; at.mkdir(exist_ok=True)
    wv = []
    for topic in ["Stock_market_crash", "Recession", "Bitcoin", "GameStop"]:
        v = 5000 * np.exp(rng.normal(0, 0.1, len(dd)))
        if topic in ("Stock_market_crash", "Recession"):
            v[(dd >= "2020-02-27") & (dd <= "2020-03-20")] *= 15
        if topic == "GameStop":
            v[(dd >= "2021-01-25") & (dd <= "2021-02-03")] *= 40
        wv.append(pd.DataFrame({"date": dd, "topic": topic, "views": v.astype(int), "available": dd + pd.Timedelta(days=1)}))
    pd.concat(wv).to_parquet(at / "wikipedia_views.parquet", index=False)


def parser_checks():
    # Kalshi candle payload shape
    import lab.data.predmkt_dl as P
    P._j = lambda url, **k: {"candlesticks": [{"end_period_ts": 1584489600, "price": {"close": 87}, "volume": 10, "open_interest": 99}]}
    c = P.kalshi_candles("KXFED", "X", 0, 1)
    assert abs(c["prob"].iat[0] - 0.87) < 1e-9
    P._j = lambda url, **k: {"history": [{"t": 1584489600, "p": 0.61}]}
    h = P.poly_history({"clobTokenIds": json.dumps(["123", "456"]), "conditionId": "0x1"})
    assert h["prob"].iat[0] == 0.61
    # Binance futures metrics zip
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("m.csv", "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
                            "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
                            "2024-01-01 00:05:00,BTCUSDT,80000,3.4e9,1.6,1.2,1.9,0.95\n")
    assert cex_dl._zip_csv(b.getvalue())["sum_open_interest"].iat[0] == 80000
    assert sectors_dl.sic_to_industry("1040")[0] == "Gold & silver mining"
    assert sectors_dl.sic_to_industry("2836")[0] == "Pharma & biotech"
    assert sectors_dl.sic_to_industry("3674")[0] == "Semiconductors"
    print("parsers ok")


def main():
    base.fixtures()
    v3_fixtures()
    parser_checks()
    lake.build_daily_futures(); lake.build_daily_crypto()
    from lab.ai import journal, paths, periods, search
    from lab.ai import tools as T
    journal.build()
    periods.build()
    for s in ["ES", "NQ"]:
        paths.signatures(s)
    search.build()
    cat = lake.catalog()
    print(cat[["table", "rows"]].to_string(index=False))
    for v in ["predmkt_prices", "crypto_funding", "defi", "sectors", "sector_returns", "fda_approvals",
              "insider_trades", "short_volume", "wiki_views", "paths", "periods", "meme_lifecycle"]:
        assert v in set(cat["table"]), v

    card = T.day_card("2020-03-16")
    print("\n--- day card ---\n" + card)
    assert "Industries" in card and "Crypto positioning" in card
    print("\n--- episodes ---\n" + T.episodes()[:900])
    print("\n--- episode COVID ---\n" + T.episode("COVID"))
    print("\n--- period ---\n" + T.period("2021-01-20", "2021-02-10"))
    print("\n--- similar_paths ---\n" + T.similar_paths("2020-03-16", "ES", upto_minute=90, k=5))
    print("\n--- sectors ---\n" + T.sectors("2020-03-16", top=4)[:1500])
    print("\n--- prediction markets ---\n" + T.prediction_markets("fed"))
    print("\n--- ownership ---\n" + T.ownership("NVDA", "2020-03-01", "2020-04-30")[:1200])
    print("\n--- biotech ---\n" + T.biotech_catalysts("2020-06-01", "2021-03-01"))
    print("\n--- similar_days sectors+attention ---\n" + T.similar_days("2021-01-27", 5, ["sectors", "attention", "crypto"])[:1200])
    print("\n--- search 'mRNA vaccine' ---\n" + T.search("mRNA vaccine"))
    print("\n--- memecoin sql ---\n" + T.sql("select count(*) pools, median(peak_multiple) med_peak_x, avg(dead::int) share_dead from meme_lifecycle"))
    print("\n--- list_events ---\n" + T.list_events()[:400])
    r = T.run_study("prev_day_sweep_fail", "ES", {"depth_ticks": 4, "window": 15}, {"depth_ticks": [4, 8]},
                    pub_date="2020-06-01", note="test")
    print("\n--- run_study ---\n" + r)
    assert "KILL" in r or "INVESTIGATE" in r or "KEEP" in r
    print("\n--- experiments ---\n" + T.experiments())

    from lab.ai import mcp_server
    names = [t.name for t in asyncio.run(mcp_server.mcp.list_tools())]
    print("\nMCP tools:", len(names), names)
    assert {"period", "episodes", "similar_paths", "run_study", "experiments", "sectors", "prediction_markets",
            "ownership", "biotech_catalysts"} <= set(names)
    print("\nv3 ok")


if __name__ == "__main__":
    main()
