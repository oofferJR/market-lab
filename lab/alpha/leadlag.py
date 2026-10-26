"""Does X lead Y? The honest version of "whale positioning / miners / funding / attention
predicts price".

  leadlag("stk:GDX", "stk:GLD", lookbacks=(1, 5), horizons=(1, 5))
  leadlag(my_series, "hl:BTC", ...)      # any pd.Series indexed by AVAILABLE time

For each (lookback L, horizon H): the signal is X's change over the last L bars, known at the
close of day t; the outcome is Y's return over the NEXT H bars (entry at t+1's open). Reported:
a predictive slope with a Newey-West t-stat (overlapping horizons are autocorrelated), the
same-day correlation (explains, not tradable), and the REVERSE direction (does Y lead X?) as
a sanity check. Every (L, H) cell counts toward the global multiple-testing hurdle, and only
pre-holdout data is used unless final=True.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lab import config
from lab.alpha.engine import bars, required_t


def _series(x, freq="1d") -> pd.Series:
    if isinstance(x, pd.Series):
        s = x.copy()
        s.index = pd.DatetimeIndex(pd.to_datetime(s.index))
        s.index = s.index.tz_localize(config.TZ) if s.index.tz is None else s.index.tz_convert(config.TZ)
        return s.sort_index().groupby(s.index.normalize()).last()
    b = bars(x, freq)
    return b["close"].groupby(b.index.normalize()).last()


def _nw_t(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[float, float]:
    """OLS slope of y on x with a Newey-West (Bartlett) standard error."""
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    n = len(y)
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xu[l:].T @ Xu[:-l] / n
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X / n)
    V = XtX_inv @ S @ XtX_inv / n
    se = np.sqrt(max(V[1, 1], 1e-30))
    return float(beta[1]), float(beta[1] / se)


def leadlag(x, y: str, lookbacks=(1, 5), horizons=(1, 5), name: str | None = None, x_is_level=False,
            holdout: str | None = None, final: bool = False, log: bool = True, note: str = "") -> dict:
    from lab import experiments
    xs = _series(x)
    yb = bars(y, "1d")
    yo = yb["open"].groupby(yb.index.normalize()).first()
    yc = yb["close"].groupby(yb.index.normalize()).last()
    idx = yc.index
    xs = xs.reindex(idx, method="ffill")                     # last value known on each Y session
    name = name or f"leadlag:{x if isinstance(x, str) else getattr(x, 'name', 'series')}->{y}"
    holdout, _ = experiments.resolve_holdout(name, idx.tz_localize(None), holdout)
    hi = pd.Timestamp(holdout).tz_localize(config.TZ)
    rows = []
    for L in lookbacks:
        sig = (xs - xs.shift(L)) if x_is_level else np.log(xs / xs.shift(L))
        for H in horizons:
            fwd = np.log(yc.shift(-H) / yo.shift(-1)) * 1e4        # enter next open, hold H sessions
            back = np.log(yc / yc.shift(H)) * 1e4                    # Y's PAST H-day move (for the reverse test)
            xfwd = (xs.shift(-H) - xs) if x_is_level else np.log(xs.shift(-H) / xs)
            same = np.log(yc / yc.shift(L))
            d = pd.DataFrame({"sig": sig, "fwd": fwd, "back": back, "xfwd": xfwd, "same": same})
            d = d[d.index < hi] if not final else d[d.index >= hi]
            d = d.replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < 60:
                rows.append({"lookback": L, "horizon": H, "n": len(d)})
                continue
            z = (d["sig"] - d["sig"].mean()) / d["sig"].std()
            b, t = _nw_t(z.to_numpy(), d["fwd"].to_numpy(), lags=max(H, 1) + 2)
            rb, rt = _nw_t(((d["back"] - d["back"].mean()) / d["back"].std()).to_numpy(), d["xfwd"].to_numpy(), lags=max(H, 1) + 2)
            rows.append({"lookback": L, "horizon": H, "n": len(d),
                         "bps_per_sd": b, "t_nw": t, "same_day_corr": float(d["sig"].corr(d["same"])),
                         "reverse_t_nw": rt})
    tab = pd.DataFrame(rows)
    n_prior = experiments.total_tests()
    n_tests = n_prior + len(tab)
    req = required_t(n_tests)
    best = tab.loc[tab["t_nw"].abs().idxmax()] if "t_nw" in tab and tab["t_nw"].notna().any() else None
    verdict = ("LEADS" if best is not None and abs(best["t_nw"]) >= req else "NO RELIABLE LEAD")
    out = {"name": name, "verdict": verdict, "table": tab, "required_t": req, "n_tests": n_tests,
           "holdout": holdout, "stage": "final" if final else "dev"}
    if log:
        experiments.log_record({
            "ts": pd.Timestamp.now(), "event": name, "symbol": y, "params": json.dumps({"x_is_level": x_is_level}),
            "space": json.dumps({"lookback": list(lookbacks), "horizon": list(horizons)}), "horizon": "leadlag",
            "verdict": verdict, "checks": json.dumps({f"|t_nw| >= {req:.2f} after {n_tests} tests": verdict == "LEADS"}),
            "n": int(tab["n"].max()) if len(tab) else 0, "t_stat": float(best["t_nw"]) if best is not None else None,
            "unit": "bps_per_sd", "note": note, "stage": out["stage"], "n_tests": n_tests, "required_t": req,
            "holdout": holdout})
    return out
