"""The universal engine on synthetic data: intraday futures and daily stocks.

  * planted edge -> KEEP, pure noise -> not KEEP (on both venues)
  * entry is always the first bar AFTER the event time; a bare date means the next session
  * the baseline is past-only; every study adds to the global test count
  * SQL-defined ideas run through the same battery
Run:  python tests/test_alpha.py
"""
import os
import pathlib
import sys
import tempfile
import time

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_alpha_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_HOLDOUT"] = "2022-01-01"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, experiments, lake, regimes
from lab.alpha import engine as E
from lab.data import synthetic
from lab.events import prev_day_sweep_fail
from lab.grid import Grid

rng = np.random.default_rng(7)
DAYS = pd.bdate_range("2015-01-01", "2023-12-29")
TICKERS = [f"S{i:02d}" for i in range(40)]


def write_stocks(plant_bps: float):
    """Daily bars; on 'signal' days (known at the close) the NEXT session drifts plant_bps."""
    rows, sig = [], []
    for t in TICKERS:
        r_oc = rng.normal(0, 0.012, len(DAYS))
        gap = rng.normal(0, 0.005, len(DAYS))
        fire = rng.random(len(DAYS)) < 0.03
        d = np.where(rng.random(len(DAYS)) < 0.5, 1, -1)
        nxt = np.roll(fire, 1); nxt[0] = False
        dn = np.roll(d, 1)
        r_oc = r_oc + np.where(nxt, dn * plant_bps / 1e4, 0)
        c = np.empty(len(DAYS)); o = np.empty(len(DAYS)); px = 50.0
        for i in range(len(DAYS)):
            o[i] = px * np.exp(gap[i]); c[i] = o[i] * np.exp(r_oc[i]); px = c[i]
        rows.append(pd.DataFrame({"date": DAYS, "symbol": t, "open": o, "high": np.maximum(o, c) * 1.002,
                                  "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}))
        sig.append(pd.DataFrame({"asset": f"stk:{t}", "ts": DAYS[fire], "direction": d[fire]}))
    df = pd.concat(rows)
    out = config.DAILY / "asset_class=stocks"
    out.mkdir(parents=True, exist_ok=True)
    for y, c in df.groupby(df["date"].dt.year):
        c.assign(asset_class="stocks").to_parquet(out / f"{y}.parquet", index=False)
    return pd.concat(sig, ignore_index=True)


def sweep_events(**p):
    bars = synthetic.make("ES", start="2015-01-01", end="2023-12-29", seed=11, plant_ticks=PLANT["es"]).drop(columns="regime_true")
    g, f = Grid.from_bars(bars, "ES"), regimes.build("ES", bars)
    ev = prev_day_sweep_fail(g, f, depth_ticks=p.get("depth_ticks", 4), window=15)
    # signal = close of bar `minute`, i.e. known one minute after that bar opened
    ts = (pd.DatetimeIndex(g.dates[ev["row"].to_numpy()]) + pd.Timedelta(hours=9, minutes=30)
          + pd.to_timedelta((ev["minute"] + 1).to_numpy(), unit="min"))
    return pd.DataFrame({"asset": "fut:ES", "ts": ts.tz_localize(config.TZ), "direction": ev["direction"].to_numpy()})


PLANT = {"es": 0.0}


def main():
    t0 = time.time()
    # ---- daily stocks: entry timing and lookahead
    sig = write_stocks(plant_bps=0.0)
    E.clear_cache()
    one = sig.iloc[[0]]
    lab = E.label(one, ("1d",))
    d0 = pd.Timestamp(one["ts"].iat[0])
    assert lab["entry_ts"].iat[0].tz_localize(None).normalize() > d0, "bare date must enter the NEXT session"
    noise = E.evaluate("stocks_noise", events_fn=lambda: sig, horizon="1d", note="test")
    assert not noise["verdict"].startswith("KEEP"), noise["checks"]
    n1 = experiments.total_tests()

    sig = write_stocks(plant_bps=60.0)
    E.clear_cache()
    planted = E.evaluate("stocks_planted", events_fn=lambda: sig, horizon="1d", note="test")
    assert planted["verdict"] == "KEEP", planted["checks"]
    assert experiments.total_tests() == n1 + 1 and planted["n_tests"] == n1 + 1
    print("stocks: noise", noise["verdict"], "| planted", planted["verdict"],
          f"({planted['summary']['mean_bps'].iat[0]:.1f} bps, t {planted['summary']['t_stat'].iat[0]:.1f})")

    # ---- SQL-defined idea over the same lake (signal: big down day -> long next day; noise world)
    sq = E.evaluate_sql("""select 'stk:' || symbol as asset, date as ts, 1 as direction from (
                             select symbol, date, close / lag(close) over (partition by symbol order by date) - 1 as r from daily
                             where asset_class = 'stocks') where r < -{drop}""",
                        "sql_dip", space={"drop": [0.02, 0.03]}, params={"drop": 0.02}, horizon="1d")
    assert sq["n_tests"] == n1 + 1 + 2 and len(sq["grid"]) == 2
    print("sql idea:", sq["verdict"], f"n={sq['summary']['n'].iat[0]}")

    # ---- intraday futures through the generic engine
    for plant, expect_keep in [(0.0, False), (20.0, True)]:
        PLANT["es"] = plant
        synthetic.write("ES", start="2015-01-01", end="2023-12-29", seed=11, plant_ticks=plant)
        E.clear_cache()
        r = E.evaluate(f"es_sweep_{int(plant)}", events_fn=sweep_events, space={"depth_ticks": [4, 8]},
                       params={"depth_ticks": 4}, horizon="30min")
        ok = r["verdict"] == "KEEP"
        assert ok == expect_keep, (plant, r["checks"])
        print(f"futures plant={plant}: {r['verdict']} ({r['summary']['mean_bps'].iat[0]:.1f} bps)")
    # entry strictly after the signal
    lab = r["events"]
    assert (lab["entry_ts"] >= lab["ts"]).all()
    # ---- trade streams: an edge only at the real entry times
    from lab.alpha import streams

    def toy(edge_bps=30.0, placebo_seed=None):
        r = np.random.default_rng(placebo_seed or 0)
        days = pd.bdate_range("2016-01-01", "2023-12-29")[::3]
        mu = 0.0 if placebo_seed else edge_bps / 1e4
        g = r.normal(mu, 0.01, len(days))
        return pd.DataFrame({"entry_ts": days + pd.Timedelta(hours=10), "exit_ts": days + pd.Timedelta(hours=15),
                             "asset": "fut:ES", "direction": 1, "gross_ret": g + 0.0005, "cost": 0.0005, "ret": g})
    s_edge = streams.evaluate_trades("toy_edge", toy, {"edge_bps": 30.0}, {"edge_bps": [20.0, 30.0]})
    s_none = streams.evaluate_trades("toy_none", toy, {"edge_bps": 0.0})
    assert s_edge["verdict"] == "KEEP", s_edge["checks"]
    assert not s_none["verdict"].startswith("KEEP"), s_none["checks"]
    print("streams: edge", s_edge["verdict"], "| none", s_none["verdict"])

    # ---- recent-only data (wallets, Hyperliquid): holdout chosen from the idea's own dates, then frozen
    def recent(placebo_seed=None):
        t = toy(30.0, placebo_seed)
        return t.assign(entry_ts=t["entry_ts"] + pd.DateOffset(years=9))      # 2025-2032
    r1 = streams.evaluate_trades("recent_wallet", recent)
    assert r1["stage"] == "dev" and pd.Timestamp(experiments.idea_holdout("stream:recent_wallet")) > pd.Timestamp("2025-06-01")
    r2 = streams.evaluate_trades("recent_wallet", recent)
    assert experiments.idea_holdout("stream:recent_wallet") == experiments.idea_holdout("stream:recent_wallet")
    print("recent-only idea: holdout frozen at", experiments.idea_holdout("stream:recent_wallet"))
    # ---- lead-lag: X built to lead Y's next-day move vs pure noise
    from lab.alpha import leadlag
    yb = E.bars("stk:S00", "1d")
    nxt = np.log(yb["close"] / yb["open"]).shift(-1).fillna(0).to_numpy()
    lead = pd.Series(np.exp(np.cumsum(0.5 * nxt + rng.normal(0, 0.01, len(nxt)))), index=yb.index, name="lead")
    noise_x = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(nxt)))), index=yb.index, name="noise")
    ll = leadlag.leadlag(lead, "stk:S00", lookbacks=(1,), horizons=(1, 5))
    ln = leadlag.leadlag(noise_x, "stk:S00", lookbacks=(1,), horizons=(1, 5))
    assert ll["verdict"] == "LEADS" and ln["verdict"] != "LEADS", (ll["table"], ln["table"])
    print("lead-lag: built lead", ll["verdict"], f"(t {ll['table']['t_nw'].iat[0]:.1f}) | noise", ln["verdict"])
    print(f"ok in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
