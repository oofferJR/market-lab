# market-lab: notes for Claude Code

A local market data lake plus a research engine that turns ANY trading idea into a tested
answer, on any market. When asked a market question, use the lake; don't guess from memory.
When given an idea ("copy this wallet", "sell 0DTE", "fade the ES gap", anything), follow
`docs/EXPLORE.md` (also usable as the `/explore` command once copied to `.claude/commands/`).

Private MCP server: `lab/ai/mcp_server.py` (stdio only, keys from the Keychain, outputs redacted, calls audited in
`$MARKET_LAB_DATA/logs/mcp_audit.jsonl`, SQL sandboxed to the lake). Install for Claude Code + desktop: `zsh scripts/install_mcp.sh`.
Never add a tool that returns key values or reads arbitrary files.

Python: `.venv312/bin/python` (3.12; the `mcp` package needs 3.10+). Keys: `scripts/set_keys.py`
(stored in the macOS Keychain or `~/.config/market-lab/keys.env`, loaded on `import lab`).

## How to get answers

1. **MCP tools** (`.mcp.json`; start with `catalog`, `venues`, `coverage`):
   - timeline: `day_card`, `day_cards`, `period`, `episodes`, `episode`
   - analogs: `similar_days` (whole-day cross-asset; same-day moves, so descriptive), `similar_paths`
   - text: `search`; numbers: `sql` (read-only DuckDB over every view)
   - context: `events`, `event_reaction`, `fundamentals`, `regime`, `sectors`, `ownership`,
     `prediction_markets`, `biotech_catalysts`
   - explorer: `coverage`, `venues`, `preview_sql_events` (free dry run), `test_sql_idea`, `test_leadlag`,
     `signals`, `test_signal`, `idea_new`, `idea_read`, `idea_note`, `ideas`
   - literature: `papers_find`, `paper_read`, `paper_claims`, `prior_work`, `paper_replication` (pub_date = first_seen_date)
   - overfitting & combining: `overfit_report` (deflated Sharpe, PBO, haircuts), `combine_signals` (walk-forward)
   - futures harness: `list_events`, `run_study`; log: `experiments`
2. **Python**: `from lab import lake; con = lake.connect()`. Aggregate in DuckDB before pandas;
   never load raw 1-min bars for many symbols.
3. **Testing an idea** (all log to one experiment log with ONE global test count):
   - any market, event + horizon: SQL via `test_sql_idea`, or `@signal` in
     `lab/alpha/ideas/<slug>.py` + `lab.alpha.engine.evaluate`
   - intraday futures with price levels: `@event` in `lab/events.py` + `run_study`
   - path-dependent (options, copytrading, trailing exits): simulator + `lab.alpha.streams.evaluate_trades`
4. **Markets** are venues (`lab/alpha/venues/`), addressed `venue:symbol`: `fut:ES`, `stk:NVDA`,
   `cry:BTCUSDT`, `hl:BTC`, `dex:solana/<pool>`, `opt:<OCC ticker>`, `fred:DGS10`. A new market =
   connector `lab/data/<src>_dl.py` + venue file + `VIEWS` entry + fixture test.

## Rules (non-negotiable; each blocks a known way backtests lie)

- **Point-in-time only.** A signal uses only data whose `available` date is on or before the
  entry. Monthly macro, weekly CFTC, 10-Q numbers and 13F holdings are lagged by their release.
  A bare date in an event means "known at that day's close": the entry is the next session.
- **Never use outcomes as inputs.** `x_*` columns, `final_result`, the cards' "Hindsight" line and
  anything selected by future performance (today's top traders, surviving coins) are outcomes.
- **Beat a baseline, not zero:** a past-only time-of-day baseline, all-days average, or placebo runs.
- **Count every test.** Every grid cell feeds `lab.experiments.total_tests()`; the t hurdle rises
  with it. Grids of at most 6 cells, with values you believe in. Use `preview_sql_events` to check
  definitions for free.
- **Holdout.** Development runs see only sessions before `config.HOLDOUT_START` (2023-01-01).
  `final=True` is the one look at the holdout, only when the user asks and the idea is frozen;
  repeat looks are flagged.
- **KEEP means all six checks.** Never loosen a threshold; report the failure.
- **Before calling an idea real**, run `overfit_report`: deflated Sharpe >= 0.95 and PBO < 0.5 (grids of 6 or fewer
  cells make PBO coarse). Combine only survivors, with `combine_signals`.
- **Always charge costs** (the venue's cost model; for futures, at least 1 tick round trip; stop
  assumed hit first when a bar touches both stop and target).
- **Report sample sizes.** Under about 30 events is an anecdote. Same-day correlation explains;
  only lead-lag relationships can be traded.
- **Data quality gates the cards:** `python -m lab.qa`; `journal.build` refuses on a critical failure.
- **Execution is part of the answer.** Before KEEP on anything intraday, re-run under
  `lab.alpha.execution.with_execution(trades, ExecModel(latency="retail_api"))` and report
  `edge_decay(events, horizon)` ("how fast do I need to be?"). Futures harness: `trades.simulate(..., realistic=True)`.
- **Prop:** `prop.compare_firms(trades, dates)`; rules live in `prop.PLANS` with sources and an `unverified`
  list, so re-check those fields before paying for an evaluation.
- **Live = paper only:** `scripts/forward_test.py`, logged in `live_*`, judged by `lab.live.forward.compare()`
  (slippage within 1 tick; outcomes inside the backtest's 95% CI after 30+ trades). Never add a non-paper endpoint.
- No trading on non-public information; no hedged or mirrored prop accounts.

## Data notes

- `stk:` daily bars are split+dividend adjusted when `daily_adj` is built (`df.attrs["adjusted"]`); use `raw_close`
  for price filters and costs; 1m bars are unadjusted.
- Fed text is in `fed_text` (exact `ts`; daily signals use `available`); Treasury curves are in `treasury_curve`, degree
  days in `degree_days`, and exact-time release schedules in `calendar` (dedupe on date, type).
- Non-tradable conditioning series (Cboe vol indexes, put/call, sentiment, COT, DVOL) are venue `idx:`, on their available date.

## Engineering conventions

- One connector per source in `lab/data/<source>_dl.py`: a CLI, incremental and idempotent
  (`lab.data.store.upsert`, never overwrite history), one lake domain, an `available` column.
  Cached downloads that gain rows need `max_age_days`.
- **Speed:** bars read through `lab/alpha/venues/_lake.py`, and the futures Grid/features used by `run_study`, are
  cached in `$MARKET_LAB_DATA/cache/` (keyed by each source parquet's path+mtime+size and a hash of the building code;
  safe to delete; `MARKET_LAB_CACHE=0` disables; `python -m lab.alpha.cache clear`). Grid cells, placebos and per-asset
  stats run in `MARKET_LAB_WORKERS` forked processes (default min(8, CPUs); 1 = serial; results identical).
  Benchmark: `python scripts/bench.py [--compare old.json]`. Multi-symbol studies read daily bars for all assets in ONE
  DuckDB query (`_lake.prefetch_daily`, automatic in `engine.label`), never one query per symbol.
- Every new table gets a `VIEWS` entry in `lab/lake.py` with a one-line column description.
- Keys come from the environment (`lab.keys` loads stored ones); a missing key means the step is
  skipped with a reason, never a crash.
- Every feature ships with an offline fixture test. Tests: `tests/test_*.py` (plain scripts).
  These must keep passing: `test_pipeline` (null world KILL, planted edge KEEP), `test_harness`,
  `test_alpha`, `test_qa`, `test_ai_layer`, `test_v3`, `test_execution`, `test_live`, `test_stats`, `test_perf`, `test_literature`, plus every `test_conn_*`/`test_venue_*`/`test_data_pack*`.

## Layout

- `lab/data/*_dl.py` connectors; `lab/update.py` runs them (`--daily` for the scheduled refresh)
- `lab/lake.py` views; `lab/qa.py` data quality; `lab/keys.py` key storage
- `lab/alpha/` the universal engine: `venues/`, `engine.py` (events), `streams.py` (trade streams),
  `coverage.py`, `dossier.py` (notes/ideas/), `ideas/` (one module per idea), plus venue study helpers
- `lab/ai/` panel, journal (day cards), periods, paths, analogs, search, tools, explore_tools, mcp_server
- `lab/events.py lab/study.py lab/robustness.py lab/trades.py lab/prop.py lab/report.py lab/experiments.py`
  the intraday futures harness
- `notes/ideas/` dossiers; `docs/EXPLORE.md` explorer playbook; `docs/KEYS.md` keys

## Refresh

`python -m lab.update --daily` (each source continues from its last stored row); full rebuild
`python -m lab.update`.
