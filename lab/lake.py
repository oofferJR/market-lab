"""The lake: every dataset as a DuckDB view over parquet files.

DuckDB runs SQL directly on the parquet files, streaming from disk, so a billion 1-min
rows on a laptop is fine: nothing is loaded into memory unless a query needs it. This is
the answer to "my PC can't handle it": the agent never reads raw rows, it asks questions
in SQL and gets back small answers.

    python -m lab.lake build      # derive daily bars for futures/crypto, list what's loaded
    python -m lab.lake sql "select symbol, count(*) from daily group by 1"
"""
from __future__ import annotations

import argparse
import sys

import duckdb
import pandas as pd

from lab import config
from lab.data import store

VIEWS = {
    # name: (glob relative to LAKE, read options, description)
    "bars_1m": ("bars_1m/**/*.parquet", "hive_partitioning=true, union_by_name=true",
                "1-minute OHLCV. columns: ts (New York time, bar open), open, high, low, close, volume, asset_class (futures, crypto, stocks, index = SPX/NDX/RUT/VIX, hyperliquid, dex), symbol"),
    "daily": ("daily/**/*.parquet", "hive_partitioning=true, union_by_name=true",
              "daily OHLCV for futures (US session, roll flag), crypto (16:00 ET close), crypto_cex (date = UTC candle date), stocks/ETFs (every US ticker). columns: date, symbol, asset_class, open, high, low, close, volume, available (stocks, crypto_cex)"),
    "fred": ("macro/fred_long.parquet", "", "macro & cross-asset series. columns: series, label, group, date (period), value (latest revised vintage), value_first (first release, when FRED_API_KEY was set), available (first-release date; schedule rules incl. 2025 shutdown delays otherwise)"),
    "positioning": ("macro/cot_tff.parquet", "", "CFTC weekly positioning (TFF): symbol, code, market, dealer / asset manager / leveraged fund net as % of open interest, release (publication date), available = next session after release"),
    "gamma": ("macro/dix_gex.parquet", "", "SqueezeMetrics daily: date, spx, dix (dark-pool index), gex (dealer gamma exposure), available = date + 1 bday"),
    "calendar": ("calendar/events.parquet", "", "scheduled events: fomc, cpi, jobs, ppi, gdp, pce, claims, retail_sales, earnings, opex, quad_witching, month_end. columns: date, time, type, name, symbol; also jolts, eci, trade, housing_starts, durable_goods, treasury_auction, cot_release, fomc_minutes from sources BLS/BEA/Census/Treasury/CFTC/Fed with exact ET times (dedupe on date, type)"),
    "earnings": ("fundamentals/earnings.parquet", "union_by_name=true", "earnings releases from SEC 8-K item 2.02 (8-K/A dropped): symbol, date, ts (NY), session (before_open/intraday/after_close), reaction_date (holiday-aware), available, text (press release if downloaded)"),
    "fundamentals": ("fundamentals/quarterly.parquet", "", "quarterly fundamentals per symbol & metric (revenue, net_income, eps_diluted, cfo, capex, rnd...; YTD cash flow de-cumulated): fy, fp, start, end, value, ttm, filed, available (10-Q/10-K acceptance time), accn, source"),
    "facts": ("fundamentals/facts.parquet", "", "raw XBRL facts incl. balance sheet items and shares_out: accn, cik, filed, available"),
    "world_events": ("news/gdelt_daily.parquet", "", "GDELT daily world-event intensity: conflict share, tone, protest/sanctions/fight articles, hotspot conflict (iran, israel, russia, ukraine, china, taiwan...), z_* = z-score vs prior 60 days; covers UTC day `date`, available = date + 1 bday"),
    "world_top_events": ("news/gdelt_top.parquet", "", "top 15 most-covered conflict/coercion events per day with source url; available = date + 1 bday"),
    "ticker_news": ("news/ticker_news.parquet", "", "ticker-tagged news headlines (Massive + Google News): ts (NY), date, ticker, title, description, publisher, url, available (before 09:30 ET = same day, else next business day)"),
    "research": ("research/papers.parquet", "", "papers and central-bank publications: source, date, ts, title, summary, url, available, date_source (published|updated|fetched), date_flag (True = date is a fallback), fetched_at"),
    "options_daily": ("options/day/**/*.parquet", "hive_partitioning=true, union_by_name=true", "daily OHLCV per option contract (Massive OPRA): date, ticker (OCC, no O:), und, expiry, cp, strike, open, high, low, close, volume, transactions, available (= date + 1 bday)"),
    "options_1m": ("options/minute/**/*.parquet", "hive_partitioning=true, union_by_name=true", "1-min option trade aggs for near-dated (dte <= 2 bdays) near-the-money (+-5% of forward) contracts: ts (bar open, known ts+1m), date, ticker, und, expiry, cp, strike, dte, open, high, low, close, volume, transactions, available; no row = no trade that minute"),
    # --- v3 sources
    "predmkt_markets": ("predmkt/markets.parquet", "", "Kalshi + Polymarket markets: venue, id, event, series, title, open/close time, status, volume. final_result = settlement outcome, usable only from final_available (settled_ts/settled_date); never a signal before that"),
    "predmkt_prices": ("predmkt/prices.parquet", "", "prediction-market implied probability over time: venue, id, ts (NY), date, prob (0-1), prob_src (trade|mid), yes_bid, yes_ask, volume, open_interest, available (first session whose open is after the observation)"),
    "crypto_funding": ("crypto_derivs/*funding.parquet", "union_by_name=true", "perpetual funding rates: exchange, pair, ts (New York), funding_rate (positive = longs pay shorts), available"),
    "crypto_positioning": ("crypto_derivs/binance_metrics_daily.parquet", "", "Binance USD-M futures daily per UTC day: open_interest(_usd), top trader & account long/short ratios, taker buy/sell ratio, n_snapshots, available = date + 1 bday"),
    "defi": ("onchain/defillama_daily.parquet", "", "stablecoin supply, DeFi TVL total and by chain, DEX volume (daily; date = naive UTC day; DefiLlama restates history; fetched_at; available = date + 1 bday)"),
    "meme_snapshots": ("onchain/meme_snapshots.parquet", "", "new + trending DEX pools per snapshot: network, pool, name, created, price, fdv, liquidity, 24h volume, buys/sells, available"),
    "meme_lifecycle": ("onchain/meme_lifecycle.parquet", "", "per memecoin pool, measured as_of a run date: first_seen, age_days_at_as_of; OUTCOMES (x_ prefix, hindsight): x_peak_multiple, x_days_to_peak, x_last_vs_peak, x_dead. Pools come from trending lists (selection bias)"),
    "wallet_transfers": ("onchain/wallet_transfers.parquet", "", "token transfers for watched public wallets (config/wallets.csv): label, ts, block, log_index, token, amount, direction, available"),
    "insider_trades": ("ownership/insider_trades.parquet", "", "SEC Form 4/5 insider transactions (amendments collapsed): symbol, owner, owner_cik, issuer_cik, title, document_type, trans_date, trans_code (P=buy, S=sell), shares, price, value_usd, filing_date, available = filing + 1 session"),
    "f13_totals": ("ownership/f13_issuer_totals.parquet", "", "13F per issuer per quarter from ON-TIME filings only: n_managers holding, total_value_usd (dollars), total_shares, deadline, max_filing_date, available = first session after the 45-day deadline"),
    "f13_positions": ("ownership/f13_watchlist_positions.parquet", "", "13F positions of managers in config/managers.txt: value_usd (dollars), filing_date, amendment_type, available"),
    "congress_trades": ("ownership/house_trade_reports.parquet", "", "House periodic transaction reports: member, district, year, filing_type, filing_date, pdf link, available = filing + 1 session"),
    "short_volume": ("ownership/finra_short_volume.parquet", "", "FINRA daily short-sale volume per symbol: short_volume, total_volume, short_ratio, markets, available = date + 1 session. CNMS = off-exchange (TRF/ADF/ORF) volume only, not total consolidated volume"),
    "papers_dated": ("research/openalex.parquet", "", "dated research papers (OpenAlex): date (= first_seen_date: earliest of publication, created, arXiv), publication_date, created_date, title, venue, type, authors, summary, query, url, x_cited_by_at_fetch (hindsight), fetched_at, available"),
    "treasury_auctions": ("macro/treasury_auctions.parquet", "", "US Treasury auction results: cusip, auction_date, security_type/term, offering_amt, total_accepted, bid_to_cover_ratio, high_yield, indirect_share, direct_share, dealer_share, available = next business day"),
    "wiki_views": ("attention/wikipedia_views.parquet", "", "daily Wikipedia page views per topic since 2015 (retail attention); available = date + 2 days rolled to a business day"),
    "google_trends": ("attention/google_trends.parquet", "", "Google Trends interest per term from rolling 90-day windows (point-in-time): term, window_start, window_end, date, interest, is_partial, fetched_at, available = window_end + 1 bday. Use only windows ending on/before the as-of date"),
    "youtube_videos": ("attention/youtube_videos.parquet", "", "YouTube videos per search term/channel: video_id, title, channel, term, published, date, available (stats are in youtube_stats)"),
    "reddit_posts": ("attention/reddit_posts.parquet", "", "Reddit posts (WSB, stocks, crypto subs) with tickers mentioned, date, available (scores are in reddit_snapshots)"),
    "paths": ("journal/paths_*.parquet", "union_by_name=true", "intraday path signature per symbol-day: label (trend_up, v_reversal...), time of high/low, close location, 15-min normalized path"),
    "periods": ("journal/periods.parquet", "", "week / month / episode roll-up cards: kind, start, end, title, text"),
    "experiments": ("experiments/experiments.parquet", "", "every strategy study run: ts, event, symbol, params, verdict, checks, n, excess_ticks, t_stat, trade EV"),
    "sectors": ("fundamentals/sectors.parquet", "", "industry tag per US ticker from SEC SIC code: symbol, name, exchange, sic, sic_description, industry, sector, first_seen, last_seen (tickers delisted before the first run are missing)"),
    "sector_returns": ("journal/sector_returns.parquet", "", "daily equal-weighted return per industry and sector across all liquid US stocks: date, level, name, ret (%), n stocks"),
    "fda_approvals": ("biotech/fda_approvals.parquet", "", "FDA drug approvals (NDA/BLA by default): date, application, app_type, submission_type, submission_number, sponsor, brands, priority, symbol (if matched), available = date + 1 bday"),
    "clinical_trials": ("biotech/clinical_trials.parquet", "", "ClinicalTrials.gov latest state per study for tracked sponsors: nct_id, symbol, title, status, phase, start(_type), primary_completion(_type), completion, first_posted, last_update_posted, results_posted, conditions, fetched_at, available"),
    "regimes": ("journal/regimes_*.parquet", "union_by_name=true", "daily regime + feature table per futures symbol (ex-ante columns; x_* = what the day did)"),
    "crypto_cex_bars": ("crypto_cex_bars/**/*.parquet", "hive_partitioning=true, union_by_name=true", "intraday ccxt candles per exchange: timeframe, ts (NY), symbol, exchange, pair, open, high, low, close, volume, available"),
    "youtube_stats": ("attention/youtube_stats.parquet", "", "YouTube stats snapshots per (video_id, fetched_date): views, likes, comments as of fetch (point-in-time)"),
    "reddit_snapshots": ("attention/reddit_snapshots.parquet", "", "Reddit score/comment snapshots per (post, fetched_date)"),
    "clinical_trials_history": ("biotech/clinical_trials_snapshots.parquet", "", "ClinicalTrials.gov snapshots per (nct_id, fetched_date): status/dates as they looked then; available = last_update_posted + 1 bday"),
    "f13_filings": ("ownership/f13_filings.parquet", "", "one row per 13F filing: manager, period, filing_date, available, deadline, on_time, amendment type, in_totals"),
    "dex_wallet_swaps": ("onchain/*wallet_swaps.parquet", "union_by_name=true", "watched-wallet DEX swaps (Solana via Helius/RPC, EVM via Etherscan transfers): signature, block_time (NY), network, wallet, label, side, mint, token_amount, quote_symbol, quote_amount, price_in_quote, usd_value, available (= block_time, naive NY timestamp)"),
    "dex_pools": ("onchain/dex_pools.parquet", "", "GeckoTerminal pools per traded token, snapshots: network, mint, pool, rank, dex, base_mint, quote_mint, liquidity_usd, fdv_usd, vol_24h_usd, fetched_at (using a snapshot dated after a trade is look-ahead)"),
    "dex_bar_coverage": ("onchain/dex_bar_coverage.parquet", "", "which DEX OHLCV windows were downloaded: network, pool, tf, start, end, n_bars (no candles inside a window = no trades)"),
    "bars_1h": ("bars_1h/**/*.parquet", "hive_partitioning=true, union_by_name=true", "hourly OHLCV (USD) for DEX pools: ts (NY), open, high, low, close, volume, asset_class, symbol=<network>_<pool>"),
    "hl_candles": ("hyperliquid/candles.parquet", "", "Hyperliquid perp candles: coin, interval (1h/4h/1d), ts (bar open NY), close_ts, date (UTC day), open, high, low, close, volume (base), trades (0 = pre-launch oracle backfill), available (= close_ts)"),
    "hl_funding": ("hyperliquid/funding.parquet", "", "Hyperliquid hourly funding: coin, ts, time_ms, funding_rate (per hour, + = longs pay), premium, available (= ts)"),
    "hl_asset_ctxs": ("hyperliquid/asset_ctxs.parquet", "", "Hyperliquid per-run market snapshot: fetched_at, coin, mark/oracle/mid px, impact_bid/ask, impact_notional, premium, funding, open_interest(_usd), day_ntl_vlm, max_leverage, is_delisted; available = fetched_at"),
    "hl_fills": ("hyperliquid/fills.parquet", "", "fills of watched Hyperliquid wallets (config/hl_wallets.csv, aggregated per order per ms): address, label, coin, ts, time_ms, px, sz, side, signed_sz, start_position, end_position, dir, closed_pnl, fee, liquidation, notional_usd, tid, available (= ts; add copy latency)"),
    "hl_positions": ("hyperliquid/positions.parquet", "", "watched-wallet clearinghouse snapshots per run: fetched_at, address, kind (account/position), coin, szi, entry_px, position_value, unrealized_pnl, leverage, liquidation_px, account_value; available = fetched_at"),
    "hl_leaderboard": ("hyperliquid/leaderboard.parquet", "", "daily Hyperliquid leaderboard snapshot: date, fetched_at, address, account_value, pnl/roi/vlm _day/_week/_month/_allTime, rank_*, n_board; point-in-time from first snapshot only (choosing wallets by today's board is look-ahead)"),
    "hl_wallets": ("hyperliquid/wallets.parquet", "", "Hyperliquid watch-list registry: address, label, source, source_url, first_watched"),
    "cboe_indices": ("macro/cboe_indices.parquet", "", "Cboe index histories (VIX1D/9D/3M/6M/1Y, VVIX, SKEW, VXN, RVX, OVX, GVZ, COR1M/3M, DSPX, VIXEQ, single-stock vols, BXM, PUT): series, date, open, high, low, close, available = date + 1 bday"),
    "putcall": ("macro/putcall.parquet", "", "Cboe-exchange daily put/call: product (total, equity, index, etp, vix, spx), date, calls, puts, total, pc_ratio, call_oi/put_oi/total_oi (from 2019-10-07), source, available = date + 1 bday"),
    "sentiment": ("macro/sentiment.parquet", "", "investor sentiment, long: source (aaii, naaim, finra, cnn), series (aaii_bull_bear, naaim_mean, finra_debit $mn, cnn_fg...), date, value, release, available (release-schedule based), fetched_at"),
    "cot_disagg": ("macro/cot_disagg.parquet", "", "CFTC disaggregated commodity positioning: symbol, date (Tuesday), oi, prod/swap/mm/other/nonrept net and net_pct_oi, mm_long/short/spread, prod/swap/mm_z3y (trailing 156 reports), release, available"),
    "cot_legacy": ("macro/cot_legacy.parquet", "", "CFTC legacy commodity positioning since 1986: symbol, date, oi, noncomm/comm/nonrept net and net_pct_oi, noncomm/comm_z3y, release, available"),
    "deribit_dvol": ("deribit/dvol.parquet", "", "Deribit DVOL implied-vol index: currency (BTC, ETH), resolution (1d|1h), ts (candle open, NY), open, high, low, close, available"),
    "deribit_hist_vol": ("deribit/hist_vol.parquet", "", "Deribit hourly realised vol: currency, ts, hv, available (accumulates; the API serves ~16 days)"),
    "deribit_funding": ("deribit/funding.parquet", "", "Deribit perpetual funding: exchange, pair, ts, funding_rate (= interest_8h), interest_1h, interest_8h, index_price, available"),
    "deribit_options": ("deribit/option_snapshots/*.parquet", "union_by_name=true", "Deribit option-chain snapshots (point-in-time, one per run): fetched_at, date, currency, instrument, expiry, strike, cp, mark_iv, mark_price, bid, ask, mid, underlying_price, open_interest, volume, volume_usd, available"),
    "deribit_expiries": ("deribit/expiries.parquet", "", "Deribit listed expiries: currency, kind (option|future), expiry, expiry_date, n_instruments, first_seen, last_seen"),
    "live_signals": ("live/signals.parquet", "", "forward-test signals: run_id, signal_id, signal, asset, symbol, ts (NY), direction, intended_px, meta, logged_at, date, available"),
    "live_orders": ("live/orders.parquet", "", "forward-test PAPER orders: run_id, signal_id, order_id, client_order_id, broker, leg (entry|exit), side, qty, type, limit_price, stop_price, submitted_at, intended_px, modeled_px, modeled_slippage_bps, modeled_latency_s, status"),
    "live_fills": ("live/fills.parquet", "", "forward-test PAPER fills: run_id, signal_id, order_id, fill_id, broker, leg, side, qty, price, ts, intended_px, slippage_bps (+ = cost), modeled_px, modeled_slippage_bps, tick, date, available"),
    "treasury_curve": ("macro/treasury_curve.parquet", "", "US Treasury daily curves: date, curve_type (nominal|real|bill_discount|bill_cey|spread), tenor (1m..30y, 6w, 13w; spreads 2s10s, 3m10y, 5s30s, fly_2s5s10s, be5y, be10y), tenor_years, yield (%; spreads pct points), available = date + 1 bday"),
    "fed_text": ("research/fed_text.parquet", "", "Fed documents with exact release time: doc_id, type (statement|minutes|sep|press_conference|beige_book|speech|testimony), ts (NY), ts_source, available = available_session (first open after ts), title, speaker, meeting_date, url, text, n_words, hawk, dove, hawk_dove (-1..1 dictionary score), diff_changed_share / diff_word_similarity (statement vs previous)"),
    "degree_days": ("macro/degree_days.parquet", "", "NOAA CPC daily degree days (base 65F): date, region (CONUS, div1-9), kind (hdd|cdd), weight (population|utility_gas|electricity), value, normal (1981-2010), anomaly, available = date + 2 days (weekday)"),
    "splits": ("fundamentals/splits.parquet", "", "stock splits: symbol, execution_date, split_from, split_to, ratio, adjustment_type, source (massive|yahoo), available = execution_date"),
    "dividends": ("fundamentals/dividends.parquet", "", "cash dividends: symbol, ex_date, declaration_date, record_date, pay_date, amount (as paid), split_adjusted_amount, distribution_type, source, available (declaration + 1 bday, else ex_date)"),
    "daily_adj": ("daily_adj/**/*.parquet", "hive_partitioning=true, union_by_name=true", "split+dividend BACKWARD-adjusted daily stocks: date, symbol, raw open..volume, adj_open/high/low/close, adj_volume, adj_factor, split_factor, adj_source, available; returns are point-in-time correct, past adj price LEVELS embed later actions (use raw for price filters)"),
    "papers_full": ("research/papers_full.parquet", "", "one row per research paper with full text: paper_id (arxiv:/ssrn:/nber:/nyfed:/doi:/s2:/fed:/bis:/ecb:), source, title, authors, first_seen_date (earliest public version = pub_date for decay tests), date_source, journal_date, venue, doi, url, pdf_url, abstract, text, text_source (latex|pdftotext|python), n_pages, fetched_at, available, aliases, query"),
    "papers_index": ("research/papers_index.parquet", "", "BM25 term index over papers_full: paper_id, field (t title, a abstract, x text), term, tf, dl"),
    "cards": ("journal/cards.parquet", "", "one row per day: date, text (the day card), plus headline numbers"),
    "vx_contracts": ("macro/vx_contracts.parquet", "", "Cboe VIX futures daily per contract since 2004, VIX points (pre-2007-03-26 VXB prices /10): date (trade date), expiry, contract, weekly, open/high/low/close (NaN if no trades), settle, volume, efp, open_interest, days_to_expiry, available = date + 1 bday"),
    "vx_curve": ("macro/vx_curve.parquet", "", "VIX futures term structure per trade date (monthly contracts with expiry > date): f1/f2/f3 settle + _expiry + _dte, vx_30d constant maturity, f2_f1_ratio, slope_f2_f1, term_inverted (f1 > f2), roll; available = date + 1 bday"),
    "inflation_nowcast": ("macro/inflation_nowcast.parquet", "", "Cleveland Fed daily inflation nowcasts since 2013-08, point-in-time: as_of_date, target (cpi/core_cpi/pce/core_pce x _mom/_yoy/_qoq_saar), target_period (YYYY-MM or YYYYQn), kind (nowcast | actual on its release day), value %, available (nowcast +1 bday; actual = release day)"),
}


def connect(read_only_sql=False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, (glob, opts, _) in VIEWS.items():
        path = config.LAKE / glob
        files = list(config.LAKE.glob(glob))
        if not files:
            continue
        o = f", {opts}" if opts else ""
        con.execute(f"create or replace view {name} as select * from read_parquet('{path.as_posix()}'{o})")
    return con


def available_views(con) -> list[str]:
    return [r[0] for r in con.execute("select view_name from duckdb_views() where not internal").fetchall()]


def catalog(con=None) -> pd.DataFrame:
    con = con or connect()
    rows = []
    for v in available_views(con):
        cols = [r[0] for r in con.execute(f"describe {v}").fetchall()]
        dcol = next((c for c in ("date", "ts", "as_of_date", "trade_date", "auction_date", "available", "fetched_at")
                     if c in cols), None)
        q = f"select count(*), min({dcol}), max({dcol}) from {v}" if dcol else f"select count(*), null, null from {v}"
        n, lo, hi = con.execute(q).fetchone()
        rows.append({"table": v, "rows": n, "from": str(lo)[:10] if lo else "", "to": str(hi)[:10] if hi else "",
                     "columns": ", ".join(cols[:14]) + (" ..." if len(cols) > 14 else ""),
                     "about": VIEWS[v][2]})
    return pd.DataFrame(rows)


def build_daily_futures():
    for sym in config.INSTRUMENTS:
        if not list(config.bars_dir("futures", sym).glob("*.parquet")):
            continue
        d = store.daily(store.rth(store.load(sym), sym)).reset_index()
        d["symbol"] = sym
        _write_daily("futures", d[["date", "symbol", "open", "high", "low", "close", "volume", "roll"]])
        print(f"  daily futures {sym}: {len(d):,} sessions")


def build_daily_crypto():
    for p in sorted((config.BARS / "asset_class=crypto").glob("symbol=*")):
        sym = p.name.split("=", 1)[1]
        b = pd.concat(pd.read_parquet(f) for f in sorted(p.glob("*.parquet")))
        # day ends 16:00 New York so crypto lines up with the US equity close
        key = (b.index - pd.Timedelta(hours=16)).normalize().tz_localize(None) + pd.Timedelta(days=1)
        g = b.groupby(key)
        d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                          "close": g["close"].last(), "volume": g["quote_volume"].sum()
                          if "quote_volume" in b else g["volume"].sum()})
        d.index.name = "date"
        d = d.reset_index()
        d["symbol"] = sym
        _write_daily("crypto", d)
        print(f"  daily crypto {sym}: {len(d):,} days")


def _write_daily(asset_class, df):
    out = config.DAILY / f"asset_class={asset_class}"
    out.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for y, chunk in df.groupby(df["date"].dt.year):
        path = out / f"{y}.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            old = old[~old["symbol"].isin(chunk["symbol"].unique())]
            chunk = pd.concat([old, chunk], ignore_index=True)
        chunk.to_parquet(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "catalog", "sql"])
    ap.add_argument("query", nargs="?")
    a = ap.parse_args()
    if a.cmd == "build":
        build_daily_futures()
        build_daily_crypto()
    if a.cmd in ("build", "catalog"):
        with pd.option_context("display.max_colwidth", 60, "display.width", 200):
            print(catalog().drop(columns=["columns", "about"]).to_string(index=False))
    if a.cmd == "sql":
        print(connect().execute(a.query or sys.stdin.read()).df().to_string())


if __name__ == "__main__":
    main()
