"""One command to refresh everything that's free, then rebuild the lake and the AI layer.
Paid/keyed sources run only if their keys are set. Each step is independent: a failure
is reported and the rest keep going.

    python -m lab.update                 # all free sources + whatever keys you've set
    python -m lab.update --only fred gdelt cards
    python -m lab.update --since 2026-09-01    # incremental refresh

    python -m lab.update --daily --since 2026-10-20  # what a daily scheduled run should do

Steps (keys in parentheses are optional; steps without them are skipped, not failed):
  data:   futures(DATABENTO_API_KEY) crypto crypto_x stocks(MASSIVE_S3_*) news(MASSIVE_API_KEY) sectors
          edgar fred calendar(FRED_API_KEY) macro_extra(EIA_API_KEY for EIA) positioning predmkt
          onchain(ETHERSCAN_API_KEY for wallets) ownership biotech gdelt research openalex
          attention(YOUTUBE_API_KEY, REDDIT_CLIENT_ID/SECRET for those parts) vx nowcast
  build:  lake qa cards periods paths search  (cards refuse to build if qa has a critical failure)
"""
from __future__ import annotations

import argparse
import os
import traceback
from datetime import date

import pandas as pd

from lab import config


def _today():
    return date.today().strftime("%Y-%m-%d")


def step_futures(since):
    if not os.environ.get("DATABENTO_API_KEY"):
        return "skipped (no DATABENTO_API_KEY)"
    from lab.data import databento_dl
    databento_dl.download(config.CORE_FUTURES, since or config.HISTORY_START)   # fetches only missing ranges


def step_crypto(since):
    from lab.data import crypto_dl
    crypto_dl.download(config.CRYPTO, since[:7] if since else None)          # continues from the last stored bar


def step_stocks(since):
    if not os.environ.get("MASSIVE_S3_KEY"):
        return "skipped (no MASSIVE_S3_KEY)"
    from lab.data import massive_dl
    massive_dl.day(since, _today())                        # None = day after the last stored date


def step_news(since):
    if not os.environ.get("MASSIVE_API_KEY"):
        return "skipped (no MASSIVE_API_KEY)"
    from lab.data import massive_dl
    massive_dl.news(config.STOCKS[:25], since, _today())


def step_edgar(since):
    import sys
    from lab.data import edgar_dl
    sys.argv = ["edgar_dl", "--text"]
    edgar_dl.main()


def step_fred(since):
    from lab.data import fred_dl
    fred_dl.series()
    fred_dl.upsert_calendar(fred_dl.computed_calendar(), replace_sources=["computed"])


def step_calendar(since):
    if not os.environ.get("FRED_API_KEY"):
        return "skipped (no FRED_API_KEY)"
    from lab.data import fred_dl
    fred_dl.calendar()


def step_positioning(since):
    from lab.data import macro_dl
    for fn, name in [(macro_dl.cot, "cot_tff.parquet"), (macro_dl.dix_gex, "dix_gex.parquet")]:
        try:
            fn().to_parquet(config.MACRO / name)
        except Exception as e:
            print(f"  {name}: {e}")


def step_gdelt(since):
    from lab.data import gdelt_dl
    gdelt_dl.download(since or "2013-04-01", (pd.Timestamp(_today()) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))


def step_research(since):
    import sys
    from lab.data import research_dl
    sys.argv = ["research_dl"] + (["--arxiv-max", "400"] if since else [])
    research_dl.main()


def _maybe(env, fn, *a):
    if env and not all(os.environ.get(e) for e in env):
        return f"skipped (set {' '.join(env)})"
    try:
        r = fn(*a)
    except SystemExit as e:                       # e.g. optional library not installed
        return f"skipped ({e})"
    return r if isinstance(r, str) else None


def step_sectors(since):
    from lab.data import sectors_dl
    sectors_dl.build(None)


def step_predmkt(since):
    from lab.data import predmkt_dl
    predmkt_dl.kalshi(predmkt_dl.KALSHI_DEFAULT)
    predmkt_dl.polymarket(["fed", "recession", "inflation", "tariff", "iran", "china", "bitcoin", "election",
                           "shutdown", "rate cut", "war", "oil"], closed=True)


def step_crypto_x(since):
    from lab.data import cex_dl
    # since=None: each series continues from its last stored row (empty lake: 2017 / 2020 / 2021-12)
    cex_dl.ohlcv(["coinbase", "kraken", "okx", "bybit", "kucoin", "bitstamp"],
                 ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT"], "1d", since)
    cex_dl.funding(["okx", "bybit"], ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"], since)
    end = (pd.Timestamp(_today()) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    cex_dl.binance_derivs(["BTCUSDT", "ETHUSDT", "SOLUSDT"], since, end)


def step_onchain(since):
    from lab.data import onchain_dl
    onchain_dl.defillama()
    onchain_dl.memes()
    try:
        onchain_dl.lifecycle()
    except SystemExit as e:
        print(e)
    return _maybe(["ETHERSCAN_API_KEY"], onchain_dl.wallets) or "ok"


def step_ownership(since):
    from lab.data import ownership_dl
    y = int((since or "2015")[:4])
    ownership_dl.insiders(y)
    ownership_dl.thirteen_f(max(y, 2018))
    ownership_dl.congress(max(y, 2014))
    ownership_dl.shorts(since or "2018-08-01")


def step_openalex(since):
    import sys
    from lab.data import openalex_dl
    sys.argv = ["openalex_dl"] + (["--max", "100"] if since else [])
    openalex_dl.main()


def step_macro_extra(since):
    from lab.data import macro_extra_dl
    macro_extra_dl.treasury()
    return _maybe(["EIA_API_KEY"], macro_extra_dl.eia) or "ok"


def step_attention(since):
    from lab.data import attention_dl
    msgs = [_maybe(None, attention_dl.wikipedia), _maybe(None, attention_dl.gnews),
            _maybe(["YOUTUBE_API_KEY"], attention_dl.youtube),
            _maybe(["REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET"], attention_dl.reddit),
            _maybe(None, attention_dl.trends)]        # first Trends backfill ~470 requests; resumes after 429s
    return "; ".join(m for m in msgs if m) or "ok"


def step_biotech(since):
    from lab.data import biotech_dl
    biotech_dl.fda(int((since or "2010")[:4]))
    biotech_dl.trials()


def step_vx(since):
    from lab.data import vx_dl
    vx_dl.download(since)


def step_nowcast(since):
    from lab.data import nowcast_dl
    nowcast_dl.download(since)


def step_hyperliquid(since):
    # must run at least every ~3 days: the API only serves the latest 5000 1-min candles
    from lab.data import hyperliquid_dl
    return hyperliquid_dl.run(since=since, top_wallets=0)


def step_dex(since):
    from lab.data import solana_dl
    try:
        solana_dl.swaps(source="auto")      # Helius if HELIUS_API_KEY, else public RPC (capped); keeps its own state
    except SystemExit as e:
        return f"skipped ({e})"
    if (config.LAKE / "onchain" / "wallet_transfers.parquet").exists():
        solana_dl.evm_swaps()
    solana_dl.prices(max_pools=60)


def step_options(since):
    if not os.environ.get("MASSIVE_S3_KEY"):
        return "skipped (no MASSIVE_S3_KEY)"
    from lab.data import options_dl
    options_dl.minute(options_dl.DEFAULT_UND, since, None)     # filtered while streaming; files are GBs
    options_dl.index(None, since, None)


def step_cboe(since):
    from lab.data import cboe_dl
    cboe_dl.run(since)


def step_sentiment(since):
    from lab.data import sentiment_dl
    sentiment_dl.run()


def step_cot_full(since):
    from lab.data import cot_full_dl
    cot_full_dl.run(since)


def step_deribit(since):
    # option snapshots and realised vol only accumulate if this runs daily
    from lab.data import deribit_dl
    deribit_dl.run(since)


def step_treasury_curve(since):
    from lab.data import treasury_curve_dl
    treasury_curve_dl.update(since)


def step_fedtext(since):
    from lab.data import fedtext_dl
    fedtext_dl.update(since)


def step_schedules(since):
    from lab.data import schedule_dl
    schedule_dl.update()


def step_weather(since):
    from lab.data import weather_dl
    weather_dl.update(since)


def step_corpactions(since):
    # Massive (MASSIVE_API_KEY) for every ticker, else Yahoo for the configured universe; rebuilds daily_adj
    from lab.data import corpactions_dl
    corpactions_dl.fetch(since=since)
    corpactions_dl.build()


def step_papers(since):
    """weekly (not in --daily): lake research rows -> papers_full, then every dossier title as a saved query"""
    from lab.data import papers_dl
    papers_dl.main(["import"])
    papers_dl.main(["refresh", "--k", "10", "--fulltext", "2"])


def step_lake(since):
    from lab import lake
    lake.build_daily_futures()
    lake.build_daily_crypto()


def step_qa(since):
    from lab import qa
    res = qa.run()
    crit = (res["severity"] == "critical").sum()
    warn = (res["severity"] == "warn").sum()
    if crit:
        return f"FAILED: {crit} critical, {warn} warnings (cards will not rebuild; see output/qa/latest/summary.md)"
    return f"ok ({warn} warnings)"


def step_cards(since):
    from lab.ai import journal
    journal.build()


def step_periods(since):
    from lab.ai import periods
    periods.build()


def step_paths(since):
    from lab.ai import paths
    for sym in ["ES", "NQ", "RTY", "CL", "GC", "ZN"]:
        try:
            paths.signatures(sym)
        except FileNotFoundError:
            pass


def step_search(since):
    from lab.ai import search
    search.build()


STEPS = {"futures": step_futures, "crypto": step_crypto, "crypto_x": step_crypto_x, "stocks": step_stocks,
         "news": step_news, "sectors": step_sectors, "edgar": step_edgar, "fred": step_fred, "calendar": step_calendar,
         "macro_extra": step_macro_extra, "positioning": step_positioning, "predmkt": step_predmkt,
         "onchain": step_onchain, "ownership": step_ownership, "biotech": step_biotech, "gdelt": step_gdelt,
         "research": step_research, "openalex": step_openalex, "papers": step_papers, "attention": step_attention,
         "vx": step_vx, "nowcast": step_nowcast, "options": step_options, "dex": step_dex, "hyperliquid": step_hyperliquid,
         "cboe": step_cboe, "sentiment": step_sentiment, "cot_full": step_cot_full, "deribit": step_deribit,
         "treasury_curve": step_treasury_curve, "fedtext": step_fedtext, "schedules": step_schedules,
         "weather": step_weather, "corpactions": step_corpactions,
         "lake": step_lake, "qa": step_qa, "cards": step_cards, "periods": step_periods, "paths": step_paths, "search": step_search}
OPT_IN = {"options"}         # heavy: run only with --only options
DAILY = ["vx", "nowcast", "cboe", "sentiment", "cot_full", "deribit", "crypto", "crypto_x", "stocks", "corpactions", "news", "treasury_curve", "fedtext", "schedules", "weather", "fred", "macro_extra", "positioning", "predmkt", "onchain", "dex", "hyperliquid",
         "gdelt", "research", "attention", "lake", "qa", "cards", "periods", "paths", "search"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STEPS))
    ap.add_argument("--since", help="incremental start date YYYY-MM-DD")
    ap.add_argument("--daily", action="store_true", help="only the fast-moving sources (schedule this)")
    a = ap.parse_args()
    report = {}
    for name in (a.only or (DAILY if a.daily else [s for s in STEPS if s not in OPT_IN])):
        print(f"\n=== {name} ===")
        try:
            report[name] = STEPS[name](a.since) or "ok"
        except SystemExit as e:
            report[name] = f"skipped ({e})"
        except Exception as e:
            traceback.print_exc()
            report[name] = f"FAILED: {e}"
    print("\n=== summary ===")
    for k, v in report.items():
        print(f"{k:12s} {v}")


if __name__ == "__main__":
    main()
