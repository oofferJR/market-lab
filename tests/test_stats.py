"""Overfitting statistics and the walk-forward signal combiner.

  * deflated Sharpe reproduces Bailey & Lopez de Prado (2014)'s worked example
  * PSR at the minimum track record length is exactly 1 - alpha
  * BH / BHY on the Benjamini-Hochberg (1995) p-values; adjusted p match scipy
  * Harvey-Liu haircuts: known Bonferroni numbers, Holm with other p-values, no haircut for 1 trial
  * PBO ~ 0.5 for pure-noise variants, ~ 0 for one real edge among noise
  * stationary bootstrap: CI covers the truth, dependence widens it
  * combine: 3 weak independent edges -> every method beats every single signal OOS; logged
  * no lookahead: changing future data never changes past weights (embargo respected)
  * overfit_report / combine_signals on a registered signal over synthetic stock bars
Run:  python tests/test_stats.py
"""
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_stats_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ["MARKET_LAB_HOLDOUT"] = "2021-01-01"
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import json
import math

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from lab import config, experiments
from lab.alpha import combine as C
from lab.alpha import engine as E
from lab.alpha import stats as S


def test_sharpe_family():
    # Bailey & Lopez de Prado (2014), section 5: SR 2.5 annualized over 5 years of daily data,
    # skew -3, kurtosis 10, 100 trials whose annualized Sharpes have variance 0.5.
    d = S.deflated_sharpe_detail(2.5 / math.sqrt(250), 1250, -3, 10, n_trials=100, sr_trials_var=0.5 / 250)
    assert abs(d["sr0"] - 0.1132) < 5e-4, d
    assert abs(d["dsr"] - 0.9004) < 2e-3, d
    assert abs(S.expected_max_sharpe(100, 0.5) - 1.79) < 0.01
    assert S.expected_max_z(1) == 0 and S.expected_max_z(10) < S.expected_max_z(1000)
    # PSR at MinTRL is exactly 1 - alpha
    for sr, sk, ku in [(0.1, 0, 3), (0.05, -1, 6)]:
        n = S.min_track_record_length(sr, sk, ku, 0.0, 0.05)
        assert abs(S.probabilistic_sharpe(sr, n, sk, ku, 0.0) - 0.95) < 1e-9
    assert S.min_track_record_length(-0.1) == float("inf")
    r = np.random.default_rng(0).normal(0.001, 0.01, 2520)
    assert abs(S.sharpe(r) - r.mean() / r.std(ddof=1) * math.sqrt(252)) < 1e-12
    # empty log: DSR falls back to the null variance and 1 trial
    assert S.trials_t_variance() == (1.0, 0)
    print("sharpe family: DSR example", round(d["dsr"], 4), "SR0", round(d["sr0"], 4))


def test_multiple_testing():
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
         0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0]                 # Benjamini & Hochberg (1995)
    bh, bhy = S.bhy_threshold(p, method="bh"), S.bhy_threshold(p)
    assert bh["n_reject"] == 4 and bh["threshold"] == 0.0095
    assert bhy["n_reject"] == 3 and bhy["threshold"] == 0.0019
    assert np.allclose(bhy["adjusted"], false_discovery_control(p, method="by"))
    assert np.allclose(bh["adjusted"], false_discovery_control(p, method="bh"))
    shuffled = np.random.default_rng(1).permutation(p)                   # order-free
    assert S.bhy_threshold(shuffled)["reject"].sum() == 3
    # Harvey-Liu: SR 1.0 over 10 years -> t 3.16, p 0.00157; 10 trials -> Bonferroni p 0.0157
    h = S.haircut_sharpe(1.0, n_trials=10, years=10)
    assert abs(h["t"] - math.sqrt(10)) < 1e-12 and abs(h["bonferroni"]["p_adj"] - 10 * h["p"]) < 1e-12
    assert abs(h["bonferroni"]["sr_adj"] - 0.7643) < 1e-3 and abs(h["bonferroni"]["haircut"] - 0.2357) < 1e-3
    assert S.haircut_sharpe(1.0, n_trials=1, years=10)["bonferroni"]["haircut"] < 1e-12
    # Holm with the other tests' p-values: ours ranks 2nd of 10 -> (10 - 2 + 1) p, bounded below by rank 1
    hh = S.haircut_sharpe(1.0, n_trials=10, years=10, pvalues=[1e-6] + [0.5] * 8)
    assert abs(hh["holm"]["p_adj"] - 9 * h["p"]) < 1e-12 and hh["holm"]["haircut"] < h["bonferroni"]["haircut"]
    print("multiple testing: BH 4 / BHY 3 rejections; Bonferroni haircut", round(h["bonferroni"]["haircut"], 3))


def test_pbo():
    noise, edge = [], []
    for s in range(10):
        M = np.random.default_rng(s).normal(0, 1, (2000, 30))
        noise.append(S.pbo(M)["pbo"])
        M[:, 0] += 0.12                                                   # one real edge (daily SR 0.12)
        edge.append(S.pbo(M)["pbo"])
    assert 0.35 < np.mean(noise) < 0.65, noise
    assert np.mean(edge) < 0.1, edge
    r = S.pbo(np.random.default_rng(3).normal(0, 1, (640, 8)), n_splits=16)
    assert r["n_combos"] == 12870 and len(r["logits"]) == 12870 and r["n_variants"] == 8
    print(f"PBO: noise mean {np.mean(noise):.2f}, one edge among noise {np.mean(edge):.2f}")


def test_bootstrap():
    rng = np.random.default_rng(5)
    x = rng.normal(0.05, 1, 3000)
    b = S.block_bootstrap_ci(x, n_boot=1000)
    assert b["mean_ci"][0] < 0.05 < b["mean_ci"][1] and b["sharpe_ci"][0] < b["sharpe"] < b["sharpe_ci"][1]
    e = rng.normal(0, 1, 3000)
    ar = np.zeros(3000)
    for i in range(1, 3000):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    w_iid = np.diff(S.block_bootstrap_ci(ar, block=1, n_boot=1000)["mean_ci"])[0]
    w_blk = np.diff(S.block_bootstrap_ci(ar, block=30, n_boot=1000)["mean_ci"])[0]
    assert w_blk > 1.8 * w_iid, (w_iid, w_blk)
    idx = S.stationary_bootstrap_indices(100, 5, 10)
    assert idx.shape == (5, 100) and idx.min() >= 0 and idx.max() < 100
    print(f"bootstrap: AR(0.8) mean CI width iid {w_iid:.3f} vs block {w_blk:.3f}")


# ---------------------------------------------------------------- combine
DAYS = pd.bdate_range("2004-01-01", "2020-12-31")


def edge_events(seed, mu_bps=9.0, p=0.4, horizon="1d"):
    r = np.random.default_rng(seed)
    fire = r.random(len(DAYS)) < p
    d = DAYS[fire]
    k = r.integers(1, 3, len(d))                                          # 1-2 events per firing day
    dd = np.repeat(d, k)
    return pd.DataFrame({"asset": "stk:X", "date": dd, f"net_{horizon}": r.normal(mu_bps, 100, len(dd))})


def test_combine():
    # daily_pnl: per-date mean, zeros only after alignment
    ev = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-06"]), "net_1d": [10.0, 20.0, -5.0]})
    s = C.daily_pnl(ev)
    assert s.tolist() == [15.0, -5.0] and s.attrs["lag"] == 0
    X = C.pnl_matrix([ev, ev.assign(net_1d=1.0)], ["a", "b"])
    assert X.loc["2020-01-03", "a"] == 0.0 and X.loc["2020-01-02", "a"] == 15.0 and len(X) == 3
    # trades: ret is a fraction, lag = longest entry-to-exit span in sessions
    tr = pd.DataFrame({"entry_ts": pd.to_datetime(["2020-01-02 10:00", "2020-01-06 10:00"]).tz_localize(config.TZ),
                       "exit_ts": pd.to_datetime(["2020-01-03 15:00", "2020-01-09 15:00"]).tz_localize(config.TZ),
                       "ret": [0.001, -0.002]})
    st_ = C.daily_pnl(tr)
    assert np.allclose(st_.to_numpy(), [10.0, -20.0]) and st_.attrs["lag"] == 3
    assert C.daily_pnl(edge_events(0, horizon="5d")).attrs["lag"] == 4

    # three weak independent edges
    streams = {f"edge{i}": edge_events(10 + i) for i in range(3)}
    n0 = experiments.total_tests()
    res = C.combine(streams, holdout="2030-01-01", note="test")
    t = res["table"]
    singles = [t.loc[f"edge{i}", "sharpe_ann"] for i in range(3)]
    for m in C.METHODS:
        assert all(res["beats_singles"][m].values()), (m, t["sharpe_ann"])
    assert res["done"] and experiments.total_tests() == n0 + 3
    h = experiments.history("combine:edge0+edge1+edge2")
    assert len(h) == 1 and json.loads(h["space"].iat[0]) == {"method": list(C.METHODS)}
    assert abs(res["corr"].loc["edge0", "edge1"]) < 0.1
    assert res["n_tests"] == n0 + 3 and 0 <= t.loc["combo:equal", "dsr"] <= 1
    assert abs(res["contribution"]["equal"].sum() - 1) < 1e-9
    md = C.summary_md(res)
    assert "beats every single signal" in md and pathlib.Path(res["report"]).exists()
    print(f"combine: singles OOS Sharpe {np.round(singles, 2)} -> equal {t.loc['combo:equal', 'sharpe_ann']:.2f}, "
          f"inverse_vol {t.loc['combo:inverse_vol', 'sharpe_ann']:.2f}, ridge {t.loc['combo:ridge', 'sharpe_ann']:.2f}")

    # dev runs never see the holdout
    r2 = C.combine(streams, holdout="2018-01-01", methods="equal", log=False)
    assert r2["oos_end"] < pd.Timestamp("2018-01-01") and r2["stage"] == "dev"
    print("combine: holdout respected; logged as", h["verdict"].iat[0])


def test_no_lookahead():
    streams = {"a": edge_events(1, horizon="5d"), "b": edge_events(2, mu_bps=3, horizon="5d"), "c": edge_events(3, horizon="5d")}
    X = C.pnl_matrix(list(streams.values()), list(streams))
    assert max(X.attrs["lags"].values()) == 4
    r0 = 2000
    Y = X.copy()
    Y.attrs = dict(X.attrs)
    Y.iloc[r0:] = np.random.default_rng(9).normal(0, 500, Y.iloc[r0:].shape)     # rewrite the future
    for m in C.METHODS:
        for win in ("expanding", "rolling"):
            a = C.walk_forward(X, m, refit=10, window=win)
            b = C.walk_forward(Y, m, refit=10, window=win)
            assert a["embargo"] == 4
            past = a["weights"].index <= X.index[r0]
            pd.testing.assert_frame_equal(a["weights"][past], b["weights"][past])
            pd.testing.assert_series_equal(a["pnl"][a["pnl"].index < X.index[r0]], b["pnl"][b["pnl"].index < X.index[r0]])
            if m != "equal":                                      # the test is sensitive: later weights do move
                assert not np.allclose(a["weights"][~past].to_numpy(), b["weights"][~past].to_numpy())
    # the embargo itself: data in the last `embargo` rows before a refit must not matter
    a = C.walk_forward(X, "ridge", refit=10)
    r = X.index.get_loc(a["weights"].index[5])
    Z = X.copy(); Z.attrs = dict(X.attrs)
    Z.iloc[r - 4:r] = 1e4
    b = C.walk_forward(Z, "ridge", refit=10)
    assert np.allclose(a["weights"].iloc[5], b["weights"].iloc[5])
    print("no lookahead: past weights unchanged when the future is rewritten (embargo 4 sessions)")


# ---------------------------------------------------------------- tools on a registered signal
SDAYS = pd.bdate_range("2014-01-01", "2020-12-31")
TICK = [f"T{i:02d}" for i in range(12)]
FIRES = {}


def write_stocks():
    rng = np.random.default_rng(3)
    rows = []
    for j, tk in enumerate(TICK):
        fire = rng.random(len(SDAYS)) < 0.08
        d = np.where(rng.random(len(SDAYS)) < 0.5, 1, -1)
        nxt = np.roll(fire, 1); nxt[0] = False
        r_oc = rng.normal(0, 0.012, len(SDAYS)) + np.where(nxt, np.roll(d, 1) * 0.004, 0)
        gap = rng.normal(0, 0.004, len(SDAYS))
        o = np.empty(len(SDAYS)); c = np.empty(len(SDAYS)); px = 50.0
        for i in range(len(SDAYS)):
            o[i] = px * np.exp(gap[i]); c[i] = o[i] * np.exp(r_oc[i]); px = c[i]
        rows.append(pd.DataFrame({"date": SDAYS, "symbol": tk, "open": o, "high": np.maximum(o, c) * 1.002,
                                  "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}))
        FIRES[tk] = (fire, d)
    df = pd.concat(rows)
    out = config.DAILY / "asset_class=stocks"
    out.mkdir(parents=True, exist_ok=True)
    for y, c in df.groupby(df["date"].dt.year):
        c.assign(asset_class="stocks").to_parquet(out / f"{y}.parquet", index=False)


def _events(tickers, every=1):
    parts = []
    for tk in tickers:
        fire, d = FIRES[tk]
        idx = np.nonzero(fire)[0][::every]
        parts.append(pd.DataFrame({"asset": f"stk:{tk}", "ts": SDAYS[idx], "direction": d[idx]}))
    return pd.concat(parts, ignore_index=True)


@E.signal("toy_a", story="planted next-day drift, first half of the tickers")
def toy_a(every=1):
    return _events(TICK[:6], every)


@E.signal("toy_b", story="planted next-day drift, second half of the tickers")
def toy_b(every=1):
    return _events(TICK[6:], every)


def test_tools():
    from lab.ai import stats_tools as T
    write_stocks()
    E.clear_cache()
    assert "no logged runs" in T.overfit_report("toy_a")
    r = E.evaluate("toy_a", space={"every": [1, 2, 3]}, horizon="1d", note="test")
    E.evaluate("toy_b", horizon="1d", note="test")
    md = T.overfit_report("toy_a")
    assert "deflated Sharpe" in md and "PBO (CSCV" in md and "Harvey-Liu" in md, md
    X, why = T.grid_pnl_for("signal:toy_a")
    assert X.shape[1] == 3 and X.index.max() < pd.Timestamp("2021-01-01"), why
    assert "PBO needs" in T.overfit_report("toy_b", recompute=False)
    assert "SQL" in T.grid_pnl_for("signal:not_registered", row=pd.Series({"params": "{}", "space": "{}", "horizon": "1d"}))[1]
    n0 = experiments.total_tests()
    out = T.combine_signals(["toy_a", "toy_b"], "equal,inverse_vol")
    assert "COMBINE" in out and experiments.total_tests() == n0 + 2, out
    assert "unknown method" in T.combine_signals(["toy_a", "toy_b"], "magic")
    print("tools: overfit_report + combine_signals ok;", r["verdict"], "| toy_a main-cell report:")
    print("\n".join(l for l in md.splitlines() if l.startswith(("| deflated", "- PBO", "- main"))))


if __name__ == "__main__":
    test_sharpe_family()
    test_multiple_testing()
    test_pbo()
    test_bootstrap()
    test_combine()
    test_no_lookahead()
    test_tools()
    print("ok")
