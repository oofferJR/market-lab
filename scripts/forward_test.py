"""Forward-test a registered signal or a futures event on PAPER (never live money).

  # a registered @signal (lab/alpha/ideas) on Alpaca paper, polling every 60 s:
  python scripts/forward_test.py --signal my_idea --broker alpaca --qty 1 --hold 15min
  # a futures event from lab/events.py on the local simulated broker (Alpaca has no futures;
  # prop accounts route via Tradovate/Rithmic/NinjaTrader, only a stub exists here):
  python scripts/forward_test.py --event prev_day_sweep_fail --sym ES --broker sim
  # offline replay of recent lake bars through the whole loop (sim broker, bar clock):
  python scripts/forward_test.py --event prev_day_sweep_fail --sym ES --broker sim --replay 2024-05-01 2024-05-31
  # realized vs modeled slippage and outcome vs the backtest CI:
  python scripts/forward_test.py --compare RUN_ID

Logs go to data/lake/live/{signals,orders,fills}.parquet.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from lab import config  # noqa: E402
from lab.alpha import engine as E  # noqa: E402
from lab.live import forward as F  # noqa: E402
from lab.live.broker import get_broker  # noqa: E402


def futures_events_fn(event: str, sym: str, params: dict, lookback_days: int = 30, now_fn=None):
    """Events of a lab/events.py @event on the last `lookback_days` of 1-min bars."""
    from lab import regimes
    from lab.events import REGISTRY
    from lab.grid import Grid

    def fn():
        b = E.bars(f"fut:{sym}", "1m")
        now = now_fn() if now_fn else pd.Timestamp.now(tz=config.TZ)
        b = b[(b.index >= now - pd.Timedelta(days=lookback_days)) & (b.index <= now)]
        if b.empty:
            return pd.DataFrame(columns=["asset", "ts", "direction"])
        raw = b.copy()
        if "instrument_id" not in raw:
            raw["instrument_id"] = 1                       # roll flag unknown on live bars
        g = Grid.from_bars(raw, sym)
        ev = REGISTRY[event](g, regimes.build(sym, raw), **params)
        if ev is None or not len(ev):
            return pd.DataFrame(columns=["asset", "ts", "direction"])
        s, _ = config.session(sym)
        ts = (pd.DatetimeIndex(g.dates[ev["row"].to_numpy()]) + pd.Timedelta(hours=int(s[:2]), minutes=int(s[3:]))
              + pd.to_timedelta((ev["minute"] + 1).to_numpy(), unit="min"))     # known at the close of bar `minute`
        return pd.DataFrame({"asset": f"fut:{sym}", "ts": ts.tz_localize(config.TZ), "direction": ev["direction"].to_numpy()})
    return fn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signal"); ap.add_argument("--event"); ap.add_argument("--sym", default="ES")
    ap.add_argument("--params", default="{}", help="JSON params for the signal/event")
    ap.add_argument("--broker", default="sim", choices=["sim", "alpaca"])
    ap.add_argument("--latency", default="retail_api", help="sim broker latency preset")
    ap.add_argument("--qty", type=float, default=1.0); ap.add_argument("--hold", default="15min")
    ap.add_argument("--poll", type=int, default=60); ap.add_argument("--once", action="store_true")
    ap.add_argument("--bars", default="lake", choices=["lake", "alpaca"], help="where recent 1-min bars come from")
    ap.add_argument("--replay", nargs=2, metavar=("START", "END"), help="sim only: replay lake bars with a bar clock")
    ap.add_argument("--run-id"); ap.add_argument("--compare", metavar="RUN_ID")
    a = ap.parse_args(argv)

    if a.compare:
        print(json.dumps(F.compare(a.compare), indent=1, default=str))
        return
    if not (a.signal or a.event):
        ap.error("give --signal NAME or --event NAME (or --compare RUN_ID)")
    params = json.loads(a.params)
    clock = {"now": None}
    now_fn = (lambda: clock["now"]) if a.replay else None

    broker = get_broker(a.broker, **({"latency": a.latency} if a.broker == "sim" else {}))
    if a.bars == "alpaca" or a.broker == "alpaca":
        alp = broker if a.broker == "alpaca" else get_broker("alpaca")

        def bars_fn(asset):
            sym = F.broker_symbol(asset, "alpaca")
            b = alp.bars(sym, start=pd.Timestamp.now(tz=config.TZ) - pd.Timedelta(days=3))
            E._BARS[(asset, "1m")] = b                     # signals reading engine.bars see live bars
            return b
    else:
        def bars_fn(asset):
            b = E.bars(asset, "1m")
            return b[b.index <= clock["now"]] if a.replay else b
    if a.broker == "sim":
        broker.bars_fn = bars_fn
        if a.replay:
            broker.clock = now_fn

    if a.signal:
        E.load_ideas()
        sig = E.SIGNALS[a.signal]
        events_fn, name = (lambda: sig.fn(**{**sig.defaults, **params})), f"signal:{a.signal}"
    else:
        events_fn, name = futures_events_fn(a.event, a.sym, params, now_fn=now_fn), f"event:{a.event}:{a.sym}"

    log = F.ForwardLogger(a.run_id, broker=broker.name)
    if a.replay:
        if a.broker != "sim":
            ap.error("--replay needs --broker sim")
        asset = f"fut:{a.sym}" if a.event else None
        full = E.bars(asset, "1m") if asset else None
        lo, hi = pd.Timestamp(a.replay[0], tz=config.TZ), pd.Timestamp(a.replay[1], tz=config.TZ)
        clock["now"] = lo
        run = F.Runner(events_fn, broker, log, name, bars_fn, a.qty, a.hold, start=lo)
        ticks = full.index[(full.index >= lo) & (full.index <= hi)] if full is not None else pd.date_range(lo, hi, freq="15min")
        for t in ticks[:: max(1, a.poll // 60)]:
            clock["now"] = t
            run.step(t)
        clock["now"] = hi + pd.Timedelta(a.hold) * 2
        run.step(clock["now"])
    else:
        run = F.Runner(events_fn, broker, log, name, bars_fn, a.qty, a.hold)
        while True:
            print(run.step())
            if a.once:
                break
            time.sleep(a.poll)
    print("run_id:", log.run_id)
    print(json.dumps(F.compare(log.run_id), indent=1, default=str))


if __name__ == "__main__":
    main()
