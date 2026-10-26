"""Only AFTER an event shows a real excess: turn it into trades with a stop, a target and a
time stop, pay realistic costs, and see what the P&L stream looks like.

Defaults reproduce the original simple model (entry at the next bar's open, stops filled
exactly at the stop, `cost_ticks` round trip). `realistic=True` (or the individual knobs)
adds what live trading actually does to a fill:
  latency_s        entry happens latency_s after the next bar opens (price interpolated
                   open->close inside the bar; > 60 s moves to later bars)
  stop_gap         a bar that OPENS beyond the stop fills at that open (worse), not at the stop
  stop_slip_ticks  extra ticks paid on stop exits (stops are market orders)
Every trade also carries its intraday path: mae_usd / mfe_usd (worst / best unrealized P&L
while open, incl. costs) for prop-firm intraday trailing drawdown, plus entry/exit minute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lab import config
from lab.grid import Grid

REALISTIC = dict(latency_s=0.5, stop_gap=True, stop_slip_ticks=1.0)


def simulate(grid: Grid, lab: pd.DataFrame, stop_ticks: float, target_ticks: float,
             max_minutes=60, cost_ticks=1.0, contracts=1, *, latency_s: float = 0.0,
             stop_gap: bool = False, stop_slip_ticks: float = 0.0, realistic: bool = False) -> pd.DataFrame:
    """cost_ticks = round-trip commission + slippage, in ticks (ES: ~$4.50 commission is
    0.36 tick; add slippage on stop fills). If stop and target are both inside one bar
    we assume the STOP hit first (pessimistic on purpose)."""
    if realistic:
        latency_s = latency_s or REALISTIC["latency_s"]
        stop_gap = True
        stop_slip_ticks = stop_slip_ticks or REALISTIC["stop_slip_ticks"]
    tk = grid.tick
    mult = config.INSTRUMENTS[grid.sym][2]
    usd = tk * mult * contracts
    out = []
    for _, e in lab.iterrows():
        r, m, d = int(e["row"]), int(e["minute"]), int(e["direction"])
        a = m + 1 + int(latency_s // 60)
        if a >= grid.n_min:
            continue
        frac = (latency_s % 60) / 60
        entry = grid.open[r, a] + frac * (grid.close[r, a] - grid.open[r, a])
        if latency_s:
            entry = np.round(entry / tk) * tk
        stop, tgt = entry - d * stop_ticks * tk, entry + d * target_ticks * tk
        end = min(a + max_minutes, grid.n_min - 1)
        exit_px, why, exit_m = grid.close[r, end], "time", end
        worst = best = 0.0
        for j in range(a, end + 1):
            hi, lo, op = grid.high[r, j], grid.low[r, j], grid.open[r, j]
            if j == a and latency_s:
                op = entry
                hi, lo = max(entry, grid.close[r, j]), min(entry, grid.close[r, j])
            hit_stop = lo <= stop if d > 0 else hi >= stop
            hit_tgt = hi >= tgt if d > 0 else lo <= tgt
            if hit_stop:
                gapped = stop_gap and ((op <= stop) if d > 0 else (op >= stop))
                exit_px = (op if gapped else stop) - d * stop_slip_ticks * tk
                why, exit_m = ("stop_gap" if gapped else "stop"), j
                worst = min(worst, d * (exit_px - entry) / tk)
                break
            worst = min(worst, d * ((lo if d > 0 else hi) - entry) / tk)
            if hit_tgt:
                exit_px, why, exit_m = tgt, "target", j
                best = max(best, target_ticks)
                break
            best = max(best, d * ((hi if d > 0 else lo) - entry) / tk)
        ticks = d * (exit_px - entry) / tk - cost_ticks
        out.append({"date": e["date"], "year": e["year"], "direction": d, "exit": why,
                    "pnl_ticks": ticks, "pnl_usd": ticks * usd,
                    "entry_minute": a, "exit_minute": exit_m,
                    "mae_usd": (min(worst, ticks + cost_ticks) - cost_ticks) * usd,
                    "mfe_usd": (max(best, 0.0) - cost_ticks) * usd})
    return pd.DataFrame(out)


def summary(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"n": 0}
    w, l = tr[tr["pnl_ticks"] > 0], tr[tr["pnl_ticks"] <= 0]
    eq = tr["pnl_usd"].cumsum()
    gross_loss = -l["pnl_usd"].sum()
    return {"n": len(tr), "win_rate": len(w) / len(tr),
            "avg_win_ticks": w["pnl_ticks"].mean(), "avg_loss_ticks": l["pnl_ticks"].mean(),
            "ev_ticks": tr["pnl_ticks"].mean(), "ev_usd": tr["pnl_usd"].mean(),
            "total_usd": tr["pnl_usd"].sum(),
            "profit_factor": w["pnl_usd"].sum() / gross_loss if gross_loss > 0 else np.inf,
            "max_drawdown_usd": float((eq - eq.cummax()).min()),
            "exit_mix": tr["exit"].value_counts(normalize=True).round(3).to_dict()}


def expectancy_ci(tr: pd.DataFrame, col: str = "pnl_usd", n_boot: int = 2000, seed: int = 0,
                  cluster: str | None = "date") -> dict:
    """95% bootstrap CIs (resampling whole days when `cluster`) for win rate and mean P&L per
    trade: the yardstick forward/paper results are compared against (lab.live.forward.compare)."""
    if tr is None or tr.empty:
        return {"n": 0}
    x = tr[[col] + ([cluster] if cluster and cluster in tr else [])].dropna(subset=[col])
    rng = np.random.default_rng(seed)
    groups = [g[col].to_numpy() for _, g in x.groupby(cluster)] if cluster and cluster in x else [np.array([v]) for v in x[col]]
    means, wins = [], []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        means.append(pick.mean()); wins.append((pick > 0).mean())
    return {"n": len(x), "mean": float(x[col].mean()), "mean_ci": tuple(np.percentile(means, [2.5, 97.5]).tolist()),
            "win_rate": float((x[col] > 0).mean()), "win_ci": tuple(np.percentile(wins, [2.5, 97.5]).tolist())}
