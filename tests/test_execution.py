"""Realistic execution + prop rules, offline.

  * spread estimators recover a known spread from synthetic 1-min bars; futures floor = 1 tick
  * cost model: impact grows with size, urgency scales, cache round-trips
  * fill rules: limit needs a trade-THROUGH, participation partials, queue haircut,
    marketable limits, stop gap-through at the worse open, stop-limit gap leaves no fill
  * latency: edge-decay curve is monotone on a planted edge that decays within 5 minutes
  * with_execution re-prices a trade stream (latency drift + costs)
  * trades.simulate keeps old defaults and adds intraday paths; realistic fills cost more
  * prop: pass/fail scenarios per plan, intraday trailing vs EOD, DLL, consistency, sources
Run:  python tests/test_execution.py
"""
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_exec_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, prop, trades
from lab.alpha import engine as E
from lab.alpha import execution as X

TZ = config.TZ


def quote_bars(spread_bps, sig_min_bps, days=20, seed=0, tick=None, px0=5000.0, start="2024-01-02"):
    """Trades every second at mid +- half spread (Roll model); OHLC of trade prices per minute."""
    rng = np.random.default_rng(seed)
    out = []
    for d in pd.bdate_range(start, periods=days):
        n = 390 * 60
        mid = px0 * np.exp(np.cumsum(rng.normal(0, sig_min_bps / 1e4 / np.sqrt(60), n)))
        p = mid * (1 + np.where(rng.random(n) < 0.5, 1, -1) * spread_bps / 2e4)
        if tick:
            p = np.round(p / tick) * tick
        m = p.reshape(390, 60)
        idx = pd.date_range(d + pd.Timedelta("9h30m"), periods=390, freq="1min", tz=TZ)
        out.append(pd.DataFrame({"open": m[:, 0], "high": m.max(1), "low": m.min(1), "close": m[:, -1],
                                 "volume": 1000.0}, index=idx))
        px0 = mid[-1]
    return pd.concat(out)


def test_estimators():
    for true, vol in [(4, 3), (10, 5)]:
        b = quote_bars(true, vol, days=15, seed=true)
        m = X.CostModel.from_bars("stk:SYN", b)
        r = m.table[(m.table.bucket == -1) & (m.table.regime == -1)].iloc[0]
        assert abs(r.ar_bps - true) / true < 0.25, (true, r.ar_bps)
        assert abs(r.cs_bps - true) / true < 0.35, (true, r.cs_bps)
        assert abs(r.spread_bps - true) / true < 0.25, (true, r.spread_bps)
        hs = m.half_spread_bps(b.index[-1])
        assert abs(hs - true / 2) / (true / 2) < 0.3, hs
    # futures: spread can never be below one tick
    b = quote_bars(0.1, 0.5, days=10, seed=3)
    m = X.CostModel.from_bars("fut:ES", b)
    floor = 0.25 / b["close"].median() * 1e4
    assert (m.table["spread_bps"] >= floor - 1e-9).all()
    # regimes are point-in-time (-1 until 20 days of history)
    assert (m.days["regime"].iloc[:20] == -1).all()
    return b


def test_costs():
    b = quote_bars(4, 3, days=30, seed=1)
    m = X.CostModel.from_bars("stk:SYN", b)
    ts = b.index[-100]
    small, big = m.cost_bps(ts, 1e4), m.cost_bps(ts, 1e8)
    assert big > small > 0
    assert m.cost_bps(ts, 1e4, urgency="high") > m.cost_bps(ts, 1e4) > m.cost_bps(ts, 1e4, urgency="low")
    # square root: 4x size -> 2x impact
    i1, i4 = m.impact_bps(ts, 1e7), m.impact_bps(ts, 4e7)
    assert abs(i4 / i1 - 2) < 1e-6
    m.save()
    m2 = X.CostModel.load("stk:SYN")
    assert m2 is not None and abs(m2.cost_bps(ts, 1e6) - m.cost_bps(ts, 1e6)) < 1e-9
    X._MODELS.clear()
    assert abs(X.cost_bps("stk:SYN", ts, 1e6) - m.cost_bps(ts, 1e6)) < 1e-9     # loaded from the cache file


def bars_from(rows, start="2024-03-04 10:00"):
    idx = pd.date_range(start, periods=len(rows), freq="1min", tz=TZ)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


def test_fills():
    tk = 0.25
    b = bars_from([(100.5, 100.75, 100.25, 100.5, 100), (100.5, 100.5, 100.0, 100.25, 100),   # touches 100.00 only
                   (100.25, 100.5, 99.75, 100.0, 100), (100.0, 100.25, 99.5, 99.75, 100),
                   (99.75, 100.0, 99.5, 99.75, 100)])
    t0 = b.index[0]
    o = X.Order(side=1, qty=25, type="limit", ts=t0, limit=100.0)
    f = X.simulate_order(o, b, None, tick=tk, participation=0.1)
    assert len(f) and f["ts"].iat[0] == b.index[2], "touching the limit is not a fill; trading through by a tick is"
    assert (f["price"] == 100.0).all() and abs(f["qty"].sum() - 25) < 1e-9
    assert len(f) == 3 and f["qty"].iat[0] == 10, "participation cap 10% of 100 per bar -> 10/10/5"
    fh = X.simulate_order(o, b, None, tick=tk, participation=0.1, queue_haircut=0.5)
    assert fh["qty"].iat[0] == 5 and fh.attrs["unfilled"] > 0, "queue haircut halves the fillable size"
    # never traded through -> no fill
    f2 = X.simulate_order(X.Order(1, 1, "limit", ts=t0, limit=99.25), b, None, tick=tk)
    assert f2.empty and f2.attrs["unfilled"] == 1
    # marketable limit fills immediately, never worse than the limit
    f3 = X.simulate_order(X.Order(1, 1, "limit", ts=t0, limit=101.0), b, None, tick=tk, participation=None)
    assert f3["reason"].iat[0] == "limit_marketable" and f3["price"].iat[0] <= 101.0
    # stop with gap-through: buy stop 101, next bar opens at 101.5 -> fill at 101.5 (worse), not 101
    g = bars_from([(100.5, 100.75, 100.25, 100.5, 100), (101.5, 101.75, 101.25, 101.5, 100)])
    f4 = X.simulate_order(X.Order(1, 1, "stop", ts=g.index[0], stop=101.0), g, None, tick=tk, participation=None)
    assert f4["price"].iat[0] == 101.5 and f4["reason"].iat[0] == "stop_gap" and f4["slippage_bps"].iat[0] > 0
    # sell stop gapping down
    gd = bars_from([(100.5, 100.75, 100.25, 100.5, 100), (99.0, 99.25, 98.75, 99.0, 100)])
    f5 = X.simulate_order(X.Order(-1, 1, "stop", ts=gd.index[0], stop=100.0), gd, None, tick=tk, participation=None)
    assert f5["price"].iat[0] == 99.0
    # stop-limit: gap beyond the limit -> no fill in that bar
    f6 = X.simulate_order(X.Order(1, 1, "stop_limit", ts=g.index[0], stop=101.0, limit=101.25), g, None, tick=tk,
                          participation=None)
    assert f6.empty, "stop-limit must not fill when price gapped beyond its limit"
    # market with latency moves the fill into the later price and charges spread with a model
    up = bars_from([(100 + i, 100 + i + 0.5, 100 + i - 0.25, 100 + i + 1, 1000) for i in range(5)])
    m = X.CostModel.from_bars("fut:ES", quote_bars(2, 2, days=3, seed=9))
    f7 = X.simulate_order(X.Order(1, 1, "market", ts=up.index[0]), up, m, tick=tk, lat=30.0, participation=None)
    assert f7["latency_bps"].iat[0] > 0 and f7["spread_bps"].iat[0] > 0
    assert f7["price"].iat[0] >= 100.5, "30 s into a bar going 100 -> 101 plus spread"


def planted_world(days=120, plant_bps=8.0, seed=5):
    """1-min ES bars; after each event price drifts `plant_bps` in its direction over 5 minutes."""
    rng = np.random.default_rng(seed)
    idx, ev = [], []
    rets = []
    for d in pd.bdate_range("2023-01-02", periods=days):
        t = pd.date_range(d + pd.Timedelta("9h30m"), periods=390, freq="1min", tz=TZ)
        r = rng.normal(0, 2e-4, 390)
        for m in rng.choice(np.arange(5, 370), 3, replace=False):
            dd = 1 if rng.random() < 0.5 else -1
            r[m:m + 5] += dd * plant_bps / 5 / 1e4
            ev.append((t[m], dd))
        idx.append(t); rets.append(r)
    idx = idx[0].append(idx[1:])
    r = np.concatenate(rets)
    c = 4000 * np.exp(np.cumsum(r))
    o = np.r_[4000, c[:-1]]
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.00005, "low": np.minimum(o, c) * 0.99995, "close": c,
                      "volume": 500.0}, index=idx)
    events = pd.DataFrame({"asset": "fut:ES", "ts": [e[0] for e in ev], "direction": [e[1] for e in ev]})
    return b, events


def test_latency():
    b, events = planted_world()
    E.clear_cache()
    E._BARS[("fut:ES", "1m")] = b
    dec = X.edge_decay(events, "15min")
    print(dec[["latency", "n", "mean_bps", "t_stat", "retained", "drift_bps", "edge_after_drift_bps"]].round(2).to_string())
    m = dec["mean_bps"].to_numpy()
    assert m[0] > 5 and dec["t_stat"].iat[0] > 4, "planted edge must be visible at 0 latency"
    assert np.all(np.diff(m) <= 0.05), "edge must not grow with latency"
    assert m[-1] < 0.3 * m[0], "after 5 minutes the planted edge is gone"
    d = dec["drift_bps"].to_numpy()
    assert np.all(np.diff(d) >= -0.05) and d[0] == 0, "missed drift grows with latency"
    assert X.required_speed(dec, 0.5) == "1min"
    # presets
    for k, lo, hi in [("retail_api", 0.2, 0.8), ("manual", 2, 10), ("colo", 0, 0.005)]:
        s = X.PRESETS[k].sample(2000, np.random.default_rng(0))
        assert s.min() >= lo - 1e-9 and s.max() <= hi + 1e-9, k
    assert X.PRESETS["copytrade_onchain"].median() >= 12
    a = X.apply_latency(events.head(50), b, "manual")
    assert (a["drift_bps"].mean() > 0) and (a["latency_s"] >= 2).all()
    # with_execution on a stream: 5-minute holds right after each event
    tr = events.assign(entry_ts=events["ts"], exit_ts=events["ts"] + pd.Timedelta(minutes=5))
    p0, _ = X.price_at(b, tr["entry_ts"]); p1, _ = X.price_at(b, tr["exit_ts"])
    tr["gross_ret"] = tr["direction"] * np.log(p1 / p0); tr["cost"] = 0.0; tr["ret"] = tr["gross_ret"]
    cm = X.CostModel.from_bars("fut:ES", b)
    fast = X.with_execution(tr, X.ExecModel(latency="zero", models={"fut:ES": cm}, bars_fn=lambda a: b))
    slow = X.with_execution(tr, X.ExecModel(latency="manual", models={"fut:ES": cm}, bars_fn=lambda a: b))
    assert {"ret_orig", "drift_bps", "slip_bps", "fee_bps", "latency_s", "exec_ok"} <= set(slow.columns)
    assert slow["exec_ok"].all() and abs(fast["drift_bps"]).max() < 1e-9
    assert slow["ret"].mean() < fast["ret"].mean() < tr["ret"].mean(), "latency and costs must cost money"
    rep = X.execution_report(tr, slow)
    assert rep["delta_bps"] < 0
    E.clear_cache()


def test_trades_paths():
    from lab.data import synthetic
    from lab.grid import Grid
    bars = synthetic.make("ES", start="2020-01-01", end="2020-03-31", seed=2)
    g = Grid.from_bars(bars.drop(columns="regime_true"), "ES")
    rng = np.random.default_rng(0)
    rows = rng.integers(0, len(g.dates), 120)
    lab = pd.DataFrame({"row": rows, "minute": rng.integers(0, 300, 120), "direction": rng.choice([-1, 1], 120),
                        "date": g.dates[rows]}).assign(year=lambda d: d["date"].dt.year)
    base = trades.simulate(g, lab, 8, 12, max_minutes=30)
    real = trades.simulate(g, lab, 8, 12, max_minutes=30, realistic=True)
    assert {"pnl_ticks", "pnl_usd", "exit", "mae_usd", "mfe_usd", "entry_minute"} <= set(base.columns)
    assert (base["mae_usd"] <= base["pnl_usd"] + 1e-9).all() and (base["mfe_usd"] >= base["pnl_usd"] - 1e-9).all()
    assert real["pnl_ticks"].mean() < base["pnl_ticks"].mean(), "stop slippage + latency must cost"
    s = trades.summary(base)
    assert s["n"] == len(base)
    ci = trades.expectancy_ci(base)
    assert ci["mean_ci"][0] <= ci["mean"] <= ci["mean_ci"][1]
    # prop with intraday paths from real trades runs for every plan
    cmp = prop.compare_firms(base, g.dates, n_accounts=300)
    assert len(cmp) == len(prop.PLANS) and cmp["intraday_paths"].all()


def _tr(dates, pnl, mae=None, mfe=None):
    df = pd.DataFrame({"date": dates, "pnl_usd": pnl})
    if mae is not None:
        df["mae_usd"], df["mfe_usd"] = mae, mfe
    return df


def test_prop():
    dates = pd.bdate_range("2020-01-01", periods=200)
    keys = ("firm", "contracts", "ev_per_account", "stdev", "pass_rate", "avg_payouts", "p_lose_fee")
    winner = _tr(dates, np.full(200, 400.0), np.full(200, -50.0), np.full(200, 450.0))
    loser = _tr(dates, np.full(200, -300.0))
    for k, p in prop.PLANS.items():
        assert p.source_url and p.checked, k
        w = prop.simulate(winner, dates, k, n_accounts=200)
        assert all(x in w for x in keys)
        assert w["pass_rate"] == 1.0 and w["avg_payouts"] >= 1 and w["ev_per_account"] > 0, (k, w)
        lo = prop.simulate(loser, dates, k, n_accounts=200)
        assert lo["pass_rate"] == 0.0 and lo["avg_payouts"] == 0, (k, lo)
        fee_months = max(1, int(np.ceil(lo["median_eval_days"] / 21)))
        assert abs(lo["ev_per_account"] + (p.fee * fee_months if p.monthly else p.fee)) < 1e-6, (k, lo)
    # Lucid: payout <= 50% of profit and <= $2,000, at most 5 payouts
    w = prop.simulate(winner, dates, "lucid_flex_50k", n_accounts=100)
    assert w["avg_payouts"] <= 5 and w["avg_paid_gross"] <= 5 * 2000 + 1e-6
    # intraday trailing vs EOD: big unrealized run-up then round trip to +$100
    spiky = _tr(dates, np.full(200, 100.0), np.full(200, 0.0), np.full(200, 2100.0))
    base = dict(fee=100, consistency=None, lock_floor=None, funded_lock_floor=None, target=3000)
    eod = prop.Plan("eod", dd_type="eod", **base)
    intra = prop.Plan("intra", dd_type="intraday", **base)
    assert prop.simulate(spiky, dates, eod, n_accounts=100)["pass_rate"] == 1.0
    r = prop.simulate(spiky, dates, intra, n_accounts=100)
    assert r["pass_rate"] == 0.0 and r["intraday_paths"], "intraday trailing must see the giveback"
    # without paths the same day looks harmless to intraday rules too (and is flagged)
    assert not prop.simulate(_tr(dates, np.full(200, 100.0)), dates, intra, n_accounts=50)["intraday_paths"]
    # daily loss limit: hard breach fails, soft only flattens the day
    mixed = _tr(dates, np.where(np.arange(200) % 10 == 0, -1500.0, 500.0))
    hard = prop.Plan("hard", dll=1000, dll_mode="hard", dd=3000, **base)
    soft = prop.Plan("soft", dll=1000, dll_mode="soft", dd=3000, **base)
    assert prop.simulate(mixed, dates, soft, n_accounts=300)["pass_rate"] > prop.simulate(mixed, dates, hard, n_accounts=300)["pass_rate"]
    # consistency: rare huge days pass slower / less often with a 40% rule
    lumpy = _tr(dates, np.where(np.arange(200) % 40 == 0, 3500.0, 0.0))
    c40 = prop.Plan("c40", consistency=0.4, **{k: v for k, v in base.items() if k != "consistency"})
    cnone = prop.Plan("cnone", **base)
    a, b2 = prop.simulate(lumpy, dates, c40, n_accounts=300), prop.simulate(lumpy, dates, cnone, n_accounts=300)
    assert a["median_eval_days"] > b2["median_eval_days"]
    # monthly fees accrue while the eval runs (Topstep)
    slow = _tr(dates, np.full(200, 60.0))
    t = prop.simulate(slow, dates, "topstep_50k", n_accounts=50)
    assert t["avg_fees"] >= 49 * 2 + 149
    tbl = prop.rules_table()
    assert {"plan", "source_url", "checked", "unverified"} <= set(tbl.columns)


def main():
    test_estimators(); print("estimators ok")
    test_costs(); print("costs ok")
    test_fills(); print("fills ok")
    test_latency(); print("latency ok")
    test_trades_paths(); print("trades ok")
    test_prop(); print("prop ok")
    print("ok")


if __name__ == "__main__":
    main()
