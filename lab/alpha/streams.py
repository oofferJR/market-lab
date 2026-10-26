"""Battery for PATH-DEPENDENT strategies that produce trades directly: option selling with
stops, copy-trading a wallet until it exits, anything an event + fixed horizon can't express.

A simulator is any function `sim(**params, placebo_seed=None) -> trades` returning one row per
trade: entry_ts, exit_ts, asset, direction, gross_ret, cost, ret (= gross_ret - cost, as a
fraction), plus descriptive columns. With `placebo_seed` set it must run the SAME rules on
randomized entry times; those runs are the baseline the real stream has to beat.

Checks (same spirit and the same global multiple-testing count as every other study):
  1. |t| of (ret - placebo mean), clustered by entry date, beats the global hurdle
  2. plateau over the parameter grid
  3. real mean return beats >= 80% of placebo runs
  4. >= 60% of years positive (net)
  5. validation split (dev) or holdout (final, one logged look): excess > 0 with t > 1.5
  6. positive after costs
"""
from __future__ import annotations

import itertools
import json
from typing import Callable

import numpy as np
import pandas as pd

from lab import config
from lab.alpha.engine import _dsr, _md, in_period, required_t, stat

N_PLACEBO = 8


def _prep(tr: pd.DataFrame) -> pd.DataFrame:
    if tr is None or tr.empty:
        return pd.DataFrame(columns=["entry_ts", "ret", "date", "year"])
    tr = tr.copy()
    t = pd.DatetimeIndex(pd.to_datetime(tr["entry_ts"]))
    t = t.tz_localize(config.TZ) if t.tz is None else t.tz_convert(config.TZ)
    tr["entry_ts"] = t
    tr["date"] = t.tz_localize(None).normalize()
    tr["year"] = tr["date"].dt.year
    tr["ret_bps"] = tr["ret"] * 1e4
    return tr


def evaluate_trades(name: str, sim: Callable[..., pd.DataFrame], params: dict | None = None,
                    space: dict | None = None, holdout: str | None = None, final: bool = False,
                    note: str = "", story: str = "", counterparty: str = "", log: bool = True,
                    n_placebo: int = N_PLACEBO) -> dict:
    from lab import experiments
    params, space = params or {}, space or {}
    real_all = _prep(sim(**params))
    holdout, auto_hold = experiments.resolve_holdout(f"stream:{name}", real_all["date"] if len(real_all) else [], holdout)
    lo_hi = (None, holdout)

    real = in_period(real_all, *lo_hi)
    hold = in_period(real_all, holdout, None) if final else real_all.iloc[0:0]
    plac = [in_period(_prep(sim(**params, placebo_seed=k)), *lo_hi) for k in range(1, n_placebo + 1)]
    plac_means = [p["ret_bps"].mean() for p in plac if len(p)]
    base = float(np.nanmean(plac_means)) if plac_means else 0.0
    real["excess_bps"] = real["ret_bps"] - base
    hold = hold.assign(excess_bps=hold["ret_bps"] - base) if len(hold) else hold

    rows = []
    for combo in (itertools.product(*space.values()) if space else [()]):
        p = {**params, **dict(zip(space.keys(), combo))}
        t = real if p == params else in_period(_prep(sim(**p)), *lo_hi)
        t = t.assign(excess_bps=t["ret_bps"] - base) if len(t) else t
        rows.append({**dict(zip(space.keys(), combo)), **stat(t, "excess_bps")})
    grid = pd.DataFrame(rows)
    n_prior = experiments.total_tests()
    n_tests = n_prior + len(grid)
    req_t = required_t(n_tests)
    g = grid.dropna(subset=["t_stat"])
    plateau = float((np.sign(g["mean_bps"]) == np.sign(g.loc[g["t_stat"].abs().idxmax(), "mean_bps"])).mean()) if len(g) else np.nan

    main = stat(real, "excess_bps")
    net = stat(real, "ret_bps")
    dsr = _dsr(real, "ret_bps", n_tests)
    beats = float(np.mean([net["mean_bps"] > m for m in plac_means])) if plac_means and net["mean_bps"] == net["mean_bps"] else np.nan
    by_year = real.groupby("year")["ret_bps"].agg(["count", "mean", "sum"]) if len(real) else pd.DataFrame()
    share_pos = float((by_year["mean"] > 0).mean()) if len(by_year) else np.nan
    if final:
        oos, oos_label = stat(hold, "excess_bps"), f"holdout (>= {holdout}) excess > 0 with t > 1.5"
    else:
        cut = real["date"].quantile(0.65) if len(real) else None
        oos, oos_label = stat(in_period(real, cut, None), "excess_bps"), "validation (latest 35% of pre-holdout trades) excess > 0 with t > 1.5"

    checks = {
        f"|t| >= {req_t:.2f} vs placebo (date-clustered; hurdle after {n_tests} tests: {n_prior} earlier + {len(grid)} here)":
            bool(main["t_stat"] == main["t_stat"] and abs(main["t_stat"]) >= req_t and main["mean_bps"] > 0),
        "plateau: >= 70% of grid has the same sign": bool(plateau >= 0.7) if plateau == plateau else False,
        f"placebo: real beats >= 80% of {len(plac_means)} randomized-entry runs": bool(beats >= 0.8) if beats == beats else False,
        ">= 60% of years positive": bool(share_pos >= 0.6) if share_pos == share_pos else False,
        oos_label: bool(oos["mean_bps"] == oos["mean_bps"] and oos["mean_bps"] > 0 and (oos["t_stat"] or 0) > 1.5),
        "positive after costs": bool(net["mean_bps"] == net["mean_bps"] and net["mean_bps"] > 0),
    }
    passed = sum(checks.values())
    verdict = "KEEP" if passed == len(checks) else "INVESTIGATE" if passed >= 4 else "KILL"
    if main["n"] < 30:
        verdict += " (anecdote: n < 30)"
    eq = real["ret"].cumsum() if len(real) else pd.Series(dtype=float)
    perf = {"trades": len(real), "win_rate": float((real["ret"] > 0).mean()) if len(real) else np.nan,
            "mean_ret_bps": net["mean_bps"], "placebo_mean_bps": base,
            "worst_trade_bps": float(real["ret_bps"].min()) if len(real) else np.nan,
            "max_drawdown_sum_ret": float((eq - eq.cummax()).min()) if len(eq) else np.nan}
    assets = sorted(real_all["asset"].unique()) if "asset" in real_all and len(real_all) else []
    symbol = ",".join(assets) if len(assets) <= 5 else f"{len(assets)} assets"
    looks = experiments.holdout_looks(f"stream:{name}", symbol) if final else 0

    out = config.OUT / "alpha"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{pd.Timestamp.now():%Y%m%d_%H%M%S}.md"
    path.write_text("\n".join([
        f"# {name}: {verdict} ({passed}/6)", "",
        f"Stage: **{'final' if final else 'dev'}** (holdout {holdout}{', chosen from this idea own data and frozen' if auto_hold else ''})" + (f". WARNING: holdout viewed {looks} time(s) before." if looks else ""), "",
        f"**Story:** {story or '_not stated_'}", "", f"**Who is on the other side:** {counterparty or '_not stated_'}", "",
        f"Params `{json.dumps(params, default=str)}` grid `{json.dumps(space, default=str)}`", "", f"Note: {note}" if note else "",
        "## Checks", *[f"- {'PASS' if v else 'FAIL'} {k}" for k, v in checks.items()], "",
        f"Deflated Sharpe {dsr:.2f} (probability the true Sharpe beats the best of {n_tests} noise trials; want >= 0.95).", "",
        "## Performance (pre-holdout)", _md(pd.DataFrame([perf])), "",
        "## Placebo run means (bps)", ", ".join(f"{m:.1f}" for m in plac_means), "",
        "## Grid", _md(grid), "", "## By year", _md(by_year), "", "## Out-of-sample part", _md(pd.DataFrame([oos]))]) + "\n")
    res = {"name": name, "verdict": verdict, "checks": checks, "grid": grid, "perf": perf, "by_year": by_year,
           "placebo_means": plac_means, "oos": oos, "n_tests": n_tests, "required_t": req_t,
           "stage": "final" if final else "dev", "trades": real_all, "report": str(path), "prior_holdout_looks": looks,
           "dsr": dsr}
    if log:
        experiments.log_record({
            "ts": pd.Timestamp.now(), "event": f"stream:{name}", "symbol": symbol,
            "params": json.dumps(params, default=str), "space": json.dumps(space or {"_": [0]}, default=str),
            "horizon": "path", "verdict": verdict, "checks": json.dumps(checks), "n": main["n"],
            "excess_bps": main["mean_bps"], "t_stat": main["t_stat"], "hit_rate": perf["win_rate"],
            "net_bps": net["mean_bps"], "unit": "bps", "report": str(path), "note": note, "stage": res["stage"],
            "n_tests": n_tests, "required_t": req_t, "holdout": holdout,
            "prior_holdout_looks": looks if final else None, "story": story, "counterparty": counterparty, "dsr": dsr})
    return res
