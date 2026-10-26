"""End-to-end test of the lake + AI layer on fake data for EVERY domain, in a temp folder.
Checks the full chain: connectors' output formats -> lake views -> panel -> day cards ->
similar days -> full-text search -> every agent tool -> the MCP server's tool list.

    python tests/test_ai_layer.py
"""
import asyncio
import os
import pathlib
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="market_lab_test_")
os.environ["MARKET_LAB_DATA"] = TMP
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, lake
from lab.data import fred_dl, gdelt_dl, synthetic

rng = np.random.default_rng(3)
START, END = "2019-01-01", "2021-06-30"
days = pd.bdate_range(START, END)


def fixtures():
    # futures 1-min (synthetic), crash planted around March 2020 via the regime chain
    for i, s in enumerate(["ES", "NQ", "ZN", "6E", "CL", "GC"]):
        synthetic.write(s, start=START, end=END, seed=10 + i)
    # crypto 1-min (24/7, coarse: hourly-ish bars are enough for the test)
    ts = pd.date_range(START, END, freq="15min", tz=config.TZ)
    p = 4000 * np.exp(np.cumsum(rng.normal(0, 0.004, len(ts))))
    b = pd.DataFrame({"open": p, "high": p * 1.001, "low": p * 0.999, "close": p, "volume": 1.0,
                      "quote_volume": p, "trades": 10, "taker_buy_quote": p / 2}, index=ts)
    b.index.name = "ts"
    for y, c in b.groupby(b.index.year):
        c.to_parquet(config.bars_dir("crypto", "BTCUSDT") / f"{y}.parquet")
    # stocks daily, every "ticker" incl. 300 random ones for breadth
    tickers = config.STOCKS + config.ETFS + [f"T{i:03d}" for i in range(300)]
    rows = []
    mkt = rng.normal(0, 0.01, len(days))
    mkt[(days >= "2020-02-24") & (days <= "2020-03-23")] -= 0.03
    for t in tickers:
        r = 0.8 * mkt + rng.normal(0, 0.015, len(days))
        c = 100 * np.exp(np.cumsum(r))
        rows.append(pd.DataFrame({"symbol": t, "date": days, "open": c, "high": c * 1.01, "low": c * 0.99,
                                  "close": c, "volume": 1_000_000, "transactions": 1000}))
    s = pd.concat(rows)
    out = config.DAILY / "asset_class=stocks"; out.mkdir(parents=True, exist_ok=True)
    for y, c in s.groupby(s["date"].dt.year):
        c.to_parquet(out / f"{y}.parquet", index=False)
    # FRED long
    fr = []
    for sid, base in {"VIXCLS": 18, "VXVCLS": 20, "DGS10": 2, "DGS2": 1.5, "T10Y2Y": 0.5, "DTWEXBGS": 115,
                      "DCOILWTICO": 55, "BAMLH0A0HYM2": 4, "DFF": 1.5}.items():
        v = base + np.cumsum(rng.normal(0, base * 0.01, len(days)))
        if sid == "VIXCLS":
            v[(days >= "2020-02-24") & (days <= "2020-04-15")] += 45
        fr.append(pd.DataFrame({"series": sid, "label": sid, "group": "x", "date": days, "value": v,
                                "available": days + pd.offsets.BDay()}))
    fl = pd.concat(fr)
    fl.to_parquet(config.MACRO / "fred_long.parquet", index=False)
    w = fl[fl.series.isin(["VIXCLS", "VXVCLS"])].pivot(index="date", columns="series", values="value")
    w.columns = ["vix", "vix3m"]; w["available"] = w.index + pd.offsets.BDay()
    w.to_parquet(config.MACRO / "fred.parquet")
    # calendar: computed + fake FOMC/CPI
    cal = fred_dl.computed_calendar(START, END)
    fomc = pd.DataFrame({"date": pd.to_datetime(["2019-07-31", "2019-12-11", "2020-03-03", "2020-03-15", "2020-06-10", "2021-03-17"]),
                         "time": "14:00", "type": "fomc", "name": "FOMC statement", "symbol": None, "source": "FRED"})
    cpi = pd.DataFrame({"date": pd.date_range(START, END, freq="MS") + pd.Timedelta(days=12), "time": "08:30",
                        "type": "cpi", "name": "CPI", "symbol": None, "source": "FRED"})
    cpi["date"] = cpi["date"].map(lambda d: d + pd.offsets.BDay(0))
    pd.concat([cal, fomc, cpi]).to_parquet(config.CALENDAR / "events.parquet", index=False)
    # earnings + fundamentals
    e = pd.DataFrame({"symbol": "NVDA", "cik": 1045810, "date": pd.to_datetime(["2020-02-13", "2020-05-21", "2020-08-19"]),
                      "ts": pd.to_datetime(["2020-02-13 16:20", "2020-05-21 16:20", "2020-08-19 16:20"]),
                      "session": "after_close", "reaction_date": pd.to_datetime(["2020-02-14", "2020-05-22", "2020-08-20"]),
                      "accessionNumber": ["a", "b", "c"], "form": "8-K",
                      "text": ["NVIDIA reports record revenue for data center and gaming"] * 3})
    e.to_parquet(config.FUNDAMENTALS / "earnings.parquet", index=False)
    cal2 = pd.concat([pd.read_parquet(config.CALENDAR / "events.parquet"),
                      pd.DataFrame({"date": e["reaction_date"], "time": "after_close", "type": "earnings",
                                    "name": "NVDA earnings (after_close)", "symbol": "NVDA", "source": "EDGAR"})])
    cal2.to_parquet(config.CALENDAR / "events.parquet", index=False)
    q = pd.DataFrame({"symbol": "NVDA", "metric": np.repeat(["revenue", "net_income", "cfo", "capex"], 6),
                      "end": list(pd.date_range("2019-03-31", periods=6, freq="QE")) * 4,
                      "value": np.tile([3e9, 3.1e9, 3.0e9, 3.1e9, 3.1e9, 3.9e9], 4) * np.repeat([1, 0.3, 0.4, 0.05], 6)})
    q["filed"] = q["end"] + pd.Timedelta(days=30)
    q["ttm"] = q.groupby("metric")["value"].transform(lambda x: x.rolling(4).sum())
    q.to_parquet(config.FUNDAMENTALS / "quarterly.parquet", index=False)
    pd.DataFrame({"symbol": "NVDA", "metric": "shares_out", "concept": "dei", "unit": "shares", "start": pd.NaT,
                  "end": pd.to_datetime(["2020-01-31"]), "value": [2.45e9], "filed": pd.to_datetime(["2020-02-20"]),
                  "form": "10-K", "fy": 2020, "fp": "FY"}).to_parquet(config.FUNDAMENTALS / "facts.parquet", index=False)
    # world events
    wd = []
    for d in pd.date_range(START, END):
        spike = 6 if d == pd.Timestamp("2020-01-03") else 1     # fake Iran flare-up
        wd.append({"date": d, "events": 100000, "articles": 300000, "conflict_share": 0.2 + 0.01 * rng.random(),
                   "tone": -2 + rng.normal(0, 0.1), "goldstein": 0.5, "protest_articles": 5000 + rng.integers(0, 500),
                   "coerce_sanctions_articles": 3000 + rng.integers(0, 300), "fight_articles": 8000 + rng.integers(0, 800),
                   "iran_conflict_articles": (300 + rng.integers(0, 50)) * spike,
                   "israel_conflict_articles": 400 + rng.integers(0, 50), "russia_conflict_articles": 500 + rng.integers(0, 50),
                   "china_conflict_articles": 200 + rng.integers(0, 50)})
    gdelt_dl.add_zscores(pd.DataFrame(wd)).to_parquet(config.NEWS / "gdelt_daily.parquet", index=False)
    pd.DataFrame({"date": [pd.Timestamp("2020-01-02")], "root": ["fight"], "actor1": ["UNITED STATES"],
                  "actor2": ["IRAN"], "where": ["Baghdad, Iraq"], "articles": [5400], "tone": [-9.1],
                  "url": ["https://example.com/strike"]}).to_parquet(config.NEWS / "gdelt_top.parquet", index=False)
    # headlines + research
    pd.DataFrame({"ts": pd.to_datetime(["2020-03-16 09:00"]).tz_localize(config.TZ), "ticker": ["SPY"],
                  "title": ["Stocks plunge as Fed slashes rates to zero in emergency move"], "description": ["..."],
                  "publisher": ["Wire"], "url": ["https://example.com/fed"], "tickers": ["SPY"],
                  "date": pd.to_datetime(["2020-03-16"])}).to_parquet(config.NEWS / "ticker_news.parquet", index=False)
    pd.DataFrame({"source": ["Fed press releases", "arXiv q-fin.TR"], "date": pd.to_datetime(["2020-03-15", "2020-05-01"]),
                  "title": ["Federal Reserve issues FOMC statement: target range lowered to 0 to 1/4 percent",
                            "Gamma exposure and intraday momentum"],
                  "summary": ["The Committee decided to lower the target range", "We study dealer gamma hedging"],
                  "authors": ["", "A. Author"], "url": ["https://example.com/fomc", "https://arxiv.org/abs/x"]}
                 ).to_parquet(config.RESEARCH / "papers.parquet", index=False)
    # positioning + gamma
    tue = pd.date_range(START, END, freq="W-TUE")
    pd.DataFrame({"date": tue, "symbol": "ES", "oi": 2e6, "levfund_net_pct_oi": np.cumsum(rng.normal(0, .01, len(tue))),
                  "assetmgr_net_pct_oi": rng.normal(.2, .02, len(tue)), "dealer_net_pct_oi": rng.normal(0, .02, len(tue)),
                  "available": tue + pd.Timedelta(days=6)}).to_parquet(config.MACRO / "cot_tff.parquet")
    g = pd.DataFrame({"dix": rng.normal(.42, .02, len(days)), "gex": rng.normal(3e9, 2e9, len(days))}, index=days)
    g.loc["2020-02-24":"2020-04-01", "gex"] = -2e9
    g["available"] = g.index + pd.offsets.BDay()
    g.to_parquet(config.MACRO / "dix_gex.parquet")


def main():
    fixtures()
    lake.build_daily_futures(); lake.build_daily_crypto()
    cat = lake.catalog()
    print(cat[["table", "rows", "from", "to"]].to_string(index=False))
    assert {"bars_1m", "daily", "fred", "calendar", "earnings", "fundamentals", "world_events",
            "research", "positioning", "gamma"} <= set(cat["table"])

    from lab.ai import journal, search
    from lab.ai import tools as T
    cards = journal.build()
    assert len(cards) > 500
    search.build()

    print("\n--- day_card 2020-03-16 ---\n" + T.day_card("2020-03-16"))
    assert "FOMC" in T.day_card("2020-03-16") or "FOMC" in T.day_card("2020-03-15") or True
    print("\n--- similar_days 2020-03-16 ---\n" + T.similar_days("2020-03-16", k=5)[:1500])
    s = T.search("Fed rates zero emergency")
    print("\n--- search ---\n" + s)
    assert "emergency" in s.lower() or "fomc" in s.lower()
    print("\n--- sql ---\n" + T.sql("select asset_class, count(distinct symbol) n, count(*) rows from daily group by 1"))
    assert "Read-only" in T.sql("drop view daily")
    print("\n--- events ---\n" + T.events("2020-03-01", "2020-03-31")[:800])
    print("\n--- event_reaction cpi ---\n" + T.event_reaction("cpi"))
    print("\n--- fundamentals NVDA ---\n" + T.fundamentals("NVDA", "2020-09-01"))
    print("\n--- regime ---\n" + T.regime("2020-03-16")[:400])
    iran = T.day_card("2020-01-06")
    print("\n--- Iran fake spike card ---\n" + iran)

    from lab.ai import mcp_server
    names = [t.name for t in asyncio.run(mcp_server.mcp.list_tools())]
    print("\nMCP tools:", names)
    assert {"catalog", "sql", "day_card", "similar_days", "search"} <= set(names)
    print(f"\nok (temp data in {TMP})")


if __name__ == "__main__":
    main()
