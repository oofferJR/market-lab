# market-lab

One local data lake for everything that moves markets, chunked so an AI agent (Claude
desktop, Claude Code, any MCP client) can reason over it, plus a strategy-testing harness
built to stop you fooling yourself.

```
SOURCES (30+) ─► connectors lab/data/*_dl.py ─► LAKE data/lake/*.parquet ─► DuckDB views
                                                              │
        ┌──────────────────────┬──────────────────────────────┼───────────────────────┐
        ▼                      ▼                              ▼                       ▼
  timeline chunks        path chunks                   strategy chunks          raw access
  day / week / month /   intraday shape of every       every test logged,       sql() over
  episode cards          day + similar-path search     run_study() via tools    every view
        └──────────────────────┴──────── MCP tools (lab/ai/mcp_server.py) ───────┘
```

**Why it scales on a laptop:** DuckDB queries the parquet files on disk; nothing loads
into memory. The agent never reads raw rows: it reads 2 KB cards, searches a text index,
and asks SQL questions that return small answers.

## 0. The idea explorer (start here)

Open the repo in Claude Code and give it any idea: "copy orangie's wallet", "the Hyperliquid
whale who shorted before the tariff crash", "sell 0DTE SPX straddles at 10:00", "fade the ES
opening gap", or anything else. It follows `docs/EXPLORE.md`, which runs these phases:

1. Write the mechanism and the counterparty.
2. Map the data (`coverage`), and build any missing connector.
3. Describe the phenomenon before testing it.
4. Pre-register the tests, then run them through one honest battery: a past-only baseline, a
   global multiple-testing hurdle, placebos, by-year, the holdout and costs.
5. Stress-test the survivors.
6. Write a verdict into `notes/ideas/<idea>.md`.

Every market is a *venue* (`fut:` `stk:` `cry:` `hl:` `dex:` `opt:` `pm:` `vx:` `fred:`), so the
same tools work on all of them. An idea can be SQL (`test_sql_idea`), a Python `@signal`, an
intraday futures `@event`, or a trade-stream simulator (options, copytrading).

```bash
cp docs/EXPLORE.md .claude/commands/explore.md   # then: /explore <your idea>
.venv312/bin/python scripts/set_keys.py          # enter API keys (Keychain), see docs/KEYS.md
```

## 1. Setup

```bash
python3.12 -m venv .venv312 && source .venv312/bin/activate   # Python >= 3.10
pip install -r requirements.txt          # optional extras: pip install ccxt pytrends praw
python tests/test_ai_layer.py            # whole lake + AI layer on fake data
python tests/test_pipeline.py            # strategy harness on fake data
```

## 2. Everything that's wired in

| Domain | Source | Cost / key |
|---|---|---|
| **Futures 1-min**: equity index, rates (2y-30y), FX (EUR JPY GBP AUD CAD CHF), oil, gas, gasoline, heating oil, gold, silver, copper, platinum, palladium, corn, soy, wheat, cattle, hogs, CME bitcoin | Databento | $125 free credit, `DATABENTO_API_KEY` |
| **Stocks + ETFs**: every US ticker daily, 1-min for your universe, 110 sector/industry/theme/country ETFs | Massive | $29-79 for one month, `MASSIVE_S3_KEY/SECRET` |
| **Industry tag for every US stock** (gold miners, biotech, semis, banks, defense, airlines, REITs, SPACs...) and daily industry returns | SEC EDGAR SIC codes | free |
| **Options** daily per contract | Massive options files | options plan |
| **Crypto 1-min** | Binance archive | free |
| **Crypto across exchanges** (Coinbase, Kraken, OKX, Bybit, KuCoin, Bitstamp + 100 more) and perp funding | CCXT | free (`pip install ccxt`) |
| **Crypto positioning**: open interest, long/short ratios, taker flow, funding | Binance futures archive | free |
| **On-chain**: stablecoin supply, DeFi TVL by chain, DEX volume | DefiLlama | free |
| **Memecoins**: new/trending pools on Solana, Base, ETH, BSC + lifecycle (peak multiple, % dead) | GeckoTerminal | free; schedule daily |
| **Wallet tracking** for public labeled addresses (`config/wallets.csv`) | Etherscan v2 (EVM chains) | free key `ETHERSCAN_API_KEY` |
| **Prediction markets**: Fed, CPI, GDP, recession, elections, wars, shutdowns, BTC | Kalshi + Polymarket public APIs | free |
| **Macro**: ~40 FRED series (curve, dollar, FX spot, oil spot, credit, VIX, liquidity, jobs, inflation) | FRED | free |
| **Release calendar**: FOMC, CPI, NFP, PPI, GDP, PCE, claims, retail sales | FRED API | free key `FRED_API_KEY` |
| **Oil/gas inventories** | EIA | free key `EIA_API_KEY` |
| **Treasury auctions** (bid-to-cover, indirect bids) + **Treasury cash account** | Treasury Fiscal Data | free |
| **Earnings dates** (before/after close) + press-release text, **point-in-time fundamentals** | SEC EDGAR | free, `MARKET_LAB_UA` |
| **Insider trades** (Form 4), **hedge fund holdings** (13F), **Congress trade reports**, **daily short volume** | SEC, House Clerk, FINRA | free |
| **Positioning by trader type** (dealers, asset managers, hedge funds), **dealer gamma** | CFTC, SqueezeMetrics | free |
| **Biotech catalysts**: every FDA approval since 2010, clinical trials (phase, completion, results) | openFDA, ClinicalTrials.gov | free |
| **World events**: conflict/sanctions/protest intensity by hotspot (Iran, Israel, Russia, Ukraine, China, Taiwan...), top events + URLs, 2013+ | GDELT | free |
| **Research, dated**: arXiv q-fin, OpenAlex (250M papers: date, venue, citations, abstract), Fed/NY Fed/ECB/NBER/BIS | arXiv, OpenAlex, RSS | free |
| **Attention**: Wikipedia daily views since 2015 (best free history), Google Trends, YouTube video counts/views, Reddit (WSB etc.) posts + ticker mentions, Google News headlines | Wikimedia, pytrends, YouTube API, Reddit API, RSS | free; `YOUTUBE_API_KEY`, `REDDIT_CLIENT_ID/SECRET` |

Not included (licensed or against site terms): sell-side bank research, earnings-call
transcripts, consensus forecasts, X/Twitter (API is expensive), YouTube transcript scraping,
the FDA's advance PDUFA dates (not published as data).

## 3. Load and refresh

```bash
export MARKET_LAB_UA="Your Name you@email.com"   # SEC and OpenAlex ask for a contact
# add any keys you have (see table); everything else runs without keys
python -m lab.data.databento_dl --estimate       # free cost check before spending credit
python -m lab.update                             # full load: every source + rebuild
python -m lab.update --daily --since 2026-10-20  # fast refresh; schedule this daily
python -m lab.lake catalog                       # what's loaded, row counts, date ranges
```

Memecoin snapshots, Reddit, YouTube, Google News and central-bank RSS only expose
*recent* items, so their history builds up from the day you start the daily refresh.

## 4. The AI layer

**Timeline chunks** — `lab/ai/journal.py`, `lab/ai/periods.py`
- **Day card** for every session: regime; levels known at the open; scheduled events
  (weekend events roll to Monday); every asset's move with its σ; industries best/worst
  across all listed stocks; breadth; leaders/laggards; crypto funding and stablecoin
  growth; attention spikes; world-news spikes with source links; headlines; central-bank
  items; a clearly marked hindsight line.
- **Week, month and episode cards**: cumulative cross-asset moves, drawdown, level shifts,
  σ-day counts, world spikes, scheduled events. Episodes are the named ones (COVID, 2022
  bear, SVB, yen unwind, tariff selloff...) plus auto-detected drawdowns ≥8% and VIX ≥30 spells.

**Path chunks** — `lab/ai/paths.py`: each day's intraday shape (15-min path vs open in ATR
units) with a label (trend, V-reversal, range, open drive held/faded).
`similar_paths(date, upto_minute=90)` answers "days whose first 90 minutes looked like
today: how did they finish?"

**Strategy chunks** — `lab/experiments.py`: `run_study` runs the full battery and logs it;
`experiments()` shows everything tried; the multiple-testing count is global.
`pub_date=` adds the post-publication decay test.

**Analogs** — `similar_days(date, feature_sets=[...])` with sets: cross_asset, vol,
rates_fx, positioning, world, sectors, crypto, attention, events.

### Connect it

Claude Code: open the repo; `.mcp.json` and `CLAUDE.md` are already here, so Claude Code
picks up the tools and the house rules automatically.

Claude desktop (`claude_desktop_config.json`, use your real paths):
```json
{"mcpServers": {"market-lab": {"command": "/path/market-lab/.venv/bin/python",
                               "args": ["/path/market-lab/lab/ai/mcp_server.py"]}}}
```

### Tools

| Tool | For |
|---|---|
| `catalog` | what's loaded, ranges, meaning of each table |
| `day_card`, `day_cards`, `period`, `episodes`, `episode` | what happened, at any zoom level |
| `similar_days`, `similar_paths` | when has this happened before, and what came next |
| `search` | words across cards, periods, papers, releases, headlines, world events, FDA, trials, prediction markets, Reddit, YouTube |
| `sql` | any number (read-only DuckDB) |
| `events`, `event_reaction` | scheduled calendar; how an asset trades on CPI/FOMC/opex/auction/FDA days |
| `sectors` | industry and sector rotation on a day, week, month |
| `fundamentals`, `ownership`, `biotech_catalysts` | valuation as of a date; insiders + short volume; approvals + trials |
| `prediction_markets` | implied probabilities for Fed, CPI, recession, elections, wars |
| `regime` | vol / trend / gamma / curve / positioning regime |
| `list_events`, `run_study`, `experiments` | test strategy ideas and review past tests |

Example prompts:
- "Read the episode card for the 2025 tariff selloff and the day cards for its worst 3
  days. Which industries led the rebound?"
- "Today's ES first 90 minutes: find similar paths and tell me how those days closed vs normal."
- "Did gold miners lead gold around Fed cut announcements since 2019? Use sql."
- "When stablecoin supply growth was in its top decile, what did BTC do over 30 days?"
- "Test prev_day_sweep_fail on ES and NQ with depth 2/4/8; pub_date 2016-01-01."

## 5. Strategy harness (unchanged)

```bash
python scripts/run_atlas.py --sym ES                 # Regime Atlas
python scripts/run_study.py --sym ES --cross NQ RTY  # one idea, six checks, prop sim
```

## Rules the whole system follows

- Every series carries the date it became **available**; nothing is used before publication.
- Same-day relationships explain; only lead-lag relationships are tradable.
- `x_*` columns and the cards' hindsight line are outcomes. Never trade on them.
- Public data shows aggregate behavior, not who placed each trade.
