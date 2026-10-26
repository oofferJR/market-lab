# market-lab capability map

Status as of 2026-10-26:
- **DONE**: built and tested offline.
- **KEY**: needs an API key (`scripts/set_keys.py`; details in `docs/KEYS.md`).
- **$**: needs a paid plan.
- **NEXT**: worth building, not started.

## 1. Data

| Area | Sources | Status |
|---|---|---|
| CME futures 1-min, 33 contracts incl. ZQ/SR3 | Databento | DONE · KEY · $125 credit |
| US stocks/ETFs daily (all tickers) and 1-min | Massive flat files | DONE · KEY $ |
| Split/dividend-adjusted stock prices | Massive reference | DONE · KEY |
| Options daily + 0DTE minute (SPX/SPXW/SPY/QQQ/IWM), index minute | Massive OPRA / indices | DONE · KEY $ |
| Crypto spot 1-min (Binance), 6 exchanges daily, perp funding, OI and long/short | Binance archive, ccxt | DONE |
| Hyperliquid candles, funding, OI, whale fills and positions, leaderboard | Hyperliquid info API | DONE |
| Solana/EVM wallet swaps, DEX pool bars, memecoin lifecycle | Helius/RPC, GeckoTerminal, Etherscan | DONE · Helius/Etherscan KEY |
| Deribit crypto vol (DVOL, option IV snapshots) | Deribit public API | DONE |
| Prediction markets | Kalshi (both tiers), Polymarket | DONE |
| Macro (~40 series, first-release vintages), release calendar | FRED/ALFRED | DONE · calendar/vintages KEY |
| Treasury daily curve, auctions, TGA | Treasury | DONE (auctions/TGA) · DONE (curve) |
| VIX futures curve since 2004; Cboe indices (VIX9D/1D/VVIX/SKEW...), put/call | Cboe | DONE (VX) · DONE (indices, P/C) |
| Inflation nowcasts (CPI surprise proxy) | Cleveland Fed | DONE |
| Positioning: financial TFF, commodity disaggregated, dealer gamma/DIX | CFTC, SqueezeMetrics | DONE (TFF, DIX) · DONE (disaggregated) |
| Sentiment: AAII, FINRA margin debt, NAAIM (public until 2026-08), CNN Fear & Greed (manual browser save); ICI flows blocked (403) | various | DONE (partial) |
| Fed statements, minutes, speeches with timestamps, tone, text diffs | federalreserve.gov | DONE |
| Official release schedules with exact times (BLS, BEA, Census, Treasury, CFTC) | agencies | DONE |
| Earnings dates and press releases, point-in-time fundamentals, insiders, 13F, Congress, short volume | SEC, House, FINRA | DONE |
| Biotech: FDA approvals, clinical trials history | openFDA, ClinicalTrials.gov | DONE |
| World events, headlines, attention (Wikipedia, Trends, YouTube, Reddit, Google News) | GDELT, others | DONE · some KEY |
| Weather (degree days) | NOAA CPC | DONE |
| Research papers, dated | arXiv, OpenAlex, central banks | DONE |
| Full text plus claim extraction (arXiv, NBER, NY Fed, Fed/BIS/ECB WPs, OpenAlex; SSRN metadata via Crossref, its PDFs blocked by Cloudflare; Semantic Scholar needs a free key) | | DONE |

**Not connected (paid, or only available live):**
- L2/L3 order books (Databento MBP-10/MBO $)
- OPRA quotes ($)
- SPX open interest by strike (Cboe DataShop $)
- crypto liquidations history (Tardis $)
- X/Twitter ($$)
- earnings transcripts and consensus (licensed)
- AIS shipping (paid)

`coverage()` lists these whenever an idea needs them.

## 2. Research engine

- **DONE**:
  - Venues: `fut stk cry hl dex opt pm vx fred`. `idx` is DONE.
  - Events through SQL or Python, the intraday futures harness, trade streams, and lead-lag.
  - A past-only baseline, with time-of-day and any-time modes, and random-date or random-time placebos.
  - A global multiple-testing hurdle and a per-idea frozen holdout.
  - Date-clustered t-stats and Newey-West t-stats.
  - Pre-publication decay checks.
  - Dossiers, the coverage map, and the `/explore` playbook.
- **DONE**:
  - Deflated Sharpe, probability of backtest overfitting (CSCV), and Harvey-Liu haircuts.
  - Benjamini-Hochberg-Yekutieli FDR, block-bootstrap confidence intervals, minimum track-record length.
  - Walk-forward signal combining scored out of sample.
- **NEXT**:
  - Regime-conditional models (fit by regime, test across regimes).
  - Feature store for ML ideas (point-in-time joins built automatically from `available`).
  - Cross-sectional factor engine (rank portfolios, long-short, turnover).
  - Event "storyboards": average path charts around events.

## 3. Backtest performance

The benchmark runs 3.7× faster overall (500-stock studies 8–15×), with identical results.

- **DONE**:
  - A bar cache keyed to file modification times.
  - Vectorized hot loops, with the O(n²) expanding rank replaced.
  - Parallel grid and placebo runs (`MARKET_LAB_WORKERS`).
  - One-query multi-asset loads, a benchmark script, and tests proving results are identical.

## 4. Execution and latency

- **DONE**:
  - Spread and impact estimated from the data (Corwin-Schultz / Abdi-Ranaldo, square-root impact).
  - Latency presets plus "edge decay vs latency" curves.
  - A fill simulator for market/limit/stop orders on 1-min bars, with participation caps and gap-through fills.
  - Re-running any trade stream under realistic execution.
- **DONE**:
  - Prop-firm rules as data with sources: Tradeify, Lucid, Topstep, Apex, TPT, MFFU.
  - Intraday trailing drawdown, and a cross-firm comparison.
- **DONE**:
  - Alpaca paper bridge (paper endpoints only; live is refused) and a local simulated broker.
  - A forward-test logger comparing modeled and paper fills, and live results against the backtest's confidence interval.
- **NEXT**:
  - Tradovate/Rithmic bridge for prop accounts (stub only).
  - Live signal scheduler with alerts.

## 5. Operations

- **DONE**:
  - `lab.update` with 30 steps, a daily list, and incremental, idempotent writers.
  - `lab.qa` gate, Keychain key storage, pinned requirements, and 17 offline test suites.
- **NEXT** (needs a permanent folder):
  - git.
  - A launchd/cron daily refresh.
  - Weekly lake backup, plus a backup of the experiment log.
  - A run-log dashboard.
  - Alerts when QA turns critical.

## 6. Roadmap gates still open (from the brief)

1. Data live: run every connector on real data. Needs keys.
2. Spot-check the five day cards against public records.
3. Regime Atlas notes on real ES/NQ.
4. Run the ten idea-factory events on ES, NQ and RTY, with grids of at most 6 cells.
5. Forward test for at least 3 months on paper or a prop evaluation.
