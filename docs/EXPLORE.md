---
description: Explore any trading idea to its limit, on any market, with the full honesty battery
argument-hint: <any idea, concept or observation>
---

# Explore: $ARGUMENTS

You are the research desk. Take the idea above (it can be anything: a trader to copy, a
flow, a market structure quirk, a rumor, a paper, a chart pattern, a macro story, a
memecoin behaviour, an options strategy) and push it as far as the data allows. The aim is
an answer grounded in data that existed at the time, with sample sizes, and a verdict.
"We can't test this yet, because X is missing, and here is how to get X" is a valid answer.
Making something up never is.

Work through the phases in order. Write into the dossier as you go, so the record exists
even if the session ends. Use the MCP tools when they're connected; otherwise use the same
functions from Python: `lab.ai.explore_tools`, `lab.alpha.engine`, `lab.alpha.streams`.

## 0. Open the dossier
`idea_new("<the idea in one line>")` → slug. Restate the idea precisely: what exactly is
claimed, on which market, over what horizon? If it's vague, list the 2-4 concrete versions
worth testing. Ask the user only when the versions lead to completely different work.

## 1. Mechanism and counterparty (before touching data)
- Who acts, and why? Which group is forced, eager, informed, or constrained (dealers, funds,
  CTAs, retail, liquidations, index rebalancers, insiders, bots, launch snipers)?
- **Who is on the other side, and why do they keep paying?** If nobody can be named, say it's
  probably noise and test it anyway, but expect a KILL.
- Why might it persist (capacity, risk, constraints, attention), and what would kill it?
- **Prior work.** Call `prior_work("<idea>")` and paste it into `idea_note(slug, "Prior work", ...)`.
  Check the key numbers with `paper_claims` / `paper_read`, run `paper_replication(id)` on the best paper, and use
  its first_seen date as `pub_date` for the decay test. Also check `experiments()` / `ideas()` so nothing already
  tested gets re-tested.
→ `idea_note(slug, "Mechanism and counterparty", ...)` and `"Prior work"`.

## 2. Data map
`coverage("<keywords>")` and `venues()`. For each piece the idea needs, record one of:
have it (table/venue, rows, date range), partial, or missing.
- **Missing but obtainable:** build it, following the house pattern:
  - `lab/data/<source>_dl.py`: a CLI, incremental and idempotent via `store.upsert`, an
    `available` column, and a missing key means `SystemExit(reason)`.
  - `lab/alpha/venues/<prefix>.py` if it's a tradable market.
  - a `VIEWS` entry in `lab/lake.py`.
  - a fixture test built from a real payload.

  Then run it on a small range. If it needs a key, tell the user which key, its cost and its
  sign-up link, and point them to `scripts/set_keys.py` (keys are in `docs/KEYS.md`).
- **Point-in-time traps to check every time:** publication lags, restated history,
  survivorship (only coins, tickers or wallets that still exist), selection by future outcome
  ("top traders" chosen by today's PnL), time zones, rolls.
→ `"Data map"`.

## 3. Describe before testing
Look at the phenomenon:
- event counts by year;
- typical sizes;
- a few concrete examples (`day_card`, `episode`, `sql`);
- how it behaves by regime (`regime`, VIX, gamma, trend);
- what similar past situations did (`similar_days`, `similar_paths`).

Separate what was knowable at the time from hindsight (`x_*` columns and the cards'
"Hindsight" lines are outcomes, never inputs). Use `preview_sql_events()` to check the
definitions. Previews are free; tests are not.
→ `"Description (before testing)"`.

## 4. Pre-register, then test
Write 1-3 exact definitions into `"Pre-registered tests"` BEFORE running anything:
- the event (or trade rule) and when it is known;
- the direction and expected sign;
- the horizon;
- a grid of at most 6 cells, using only values you believe in;
- the costs and latency assumptions.

Then run each definition with the right tool:
- **Event + fixed horizon, any venue:** `test_sql_idea` (SQL returning asset, ts, direction),
  or a Python `@signal` in `lab/alpha/ideas/<slug>.py` run with `test_signal`.
- **"Does X lead Y?"** (wallet positioning, funding, attention, miners vs metal, one market
  leading another): `test_leadlag`. X is a venue asset or SQL returning `(ts, value)`.
- **Intraday futures setups with price levels** (PDH/PDL sweeps, opening range, gaps):
  `lab/events.py` + `run_study`. That harness adds level placebos, excursions and the
  prop-firm simulation.
- **Path-dependent strategies** (option selling with stops, copytrading until the wallet
  exits, trailing exits): a simulator with the trade-stream contract, run through
  `lab.alpha.streams.evaluate_trades`. Ready-made ones: `lab.alpha.options.short_premium`,
  `lab.alpha.copytrade.copy_trades`, `lab.alpha.whales.copy_trades`.

All of these log to the same experiment log. The t-stat hurdle rises with every test ever
run, and development runs never see the holdout years.
→ `"Results"`: the verdict, the six checks, n, excess, t, net of costs, and the report path.

## 5. Stress the survivors
For anything with 4 or more checks passed:
- costs ×2 and extra latency;
- other assets and venues (does the mechanism travel?);
- by regime;
- before and after publication;
- capacity (could it absorb the size that matters?);
- the most likely boring explanation (beta, drift, a single episode, survivorship).

Every extra variant is a counted test, so choose deliberately.
→ `"Stress tests"`.

## 6. Verdict and next steps
Write `KEEP`, `INVESTIGATE` or `KILL` as the first word of `"Verdict and next steps"`, then:
- what was learned, including why it died if it did (that's useful too);
- what data or test would change the answer;
- the next concrete step.

The holdout (`final=True`) is looked at once per idea, and only when the user asks for it
with the definition frozen. End with a one-page summary to the user that includes the
sample sizes and anything that was hindsight.

## Hard rules
- Point-in-time only: a signal may use only data whose `available` date is on or before the
  entry.
- Beat the baseline (past-only time-of-day / all-days / placebo runs), not zero.
- Report n. Fewer than about 30 events is an anecdote.
- KEEP needs all six checks. Never loosen a threshold; report the failure.
- Always charge the venue's costs.
- Same-day correlation explains; only lead-lag relationships can be traded.
