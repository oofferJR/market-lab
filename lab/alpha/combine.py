"""Combine weak signals honestly: a walk-forward meta-model, judged strictly out of sample.

Input: signals as event frames (`lab.alpha.engine.evaluate(...)["events"]`, or `label(...)`
output), trade frames (`lab.alpha.streams.evaluate_trades(...)["trades"]`), or the result dicts
themselves. Each becomes a DAILY P&L series: the per-date mean of the signal's net return in
bps (`net_<horizon>` for events, `ret` * 1e4 for trades) on its entry date, 0 on days with no
event. That is the P&L of putting one unit of capital on the signal each day it fires.

Walk-forward: the first `min_train` days are training only. Every `refit` days, weights are fit
on PAST rows only and applied to the next `refit` days. A P&L entered on day d is not known
until its trade is closed, so training also skips the last `embargo` rows (default: the longest
holding period among the signals, in sessions: horizon "5d" -> 4, intraday -> 0, trades -> the
longest entry-to-exit span). Window: "expanding" or "rolling" (`window` rows).

Methods
  equal        1/N
  inverse_vol  w ~ 1 / sd(signal daily P&L) over the training window
  ridge        ridge regression of a constant on the signals' lagged daily P&L
               (Britten-Jones 1999: OLS of 1 on returns gives mean-variance weights; the ridge
               penalty, alpha * trace(X'X)/N, shrinks them towards weights proportional to mean
               P&L). Negative weights are clipped to 0 by default (shorting a signal = betting
               the story is wrong, which is a different idea that was never tested).
Weights are normalized to sum(|w|) = 1, so turnover is comparable across methods.

Reported: OOS mean / Sharpe / t per method and per single signal over the SAME OOS days,
PSR, deflated Sharpe (n_trials = global test count + the methods tried here), a stationary
bootstrap CI for each method's Sharpe, the signals' correlation matrix, each signal's share of
the combined OOS P&L, turnover, and `beats_singles`: whether each method's OOS Sharpe beats
every single signal's (the roadmap's "done" criterion; picking the best method afterwards is
itself a selection, which is why DSR counts every method). Each run is logged to the global
experiment log with space = {"method": [...]}, so the methods count toward the hurdle.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from lab import config
from lab.alpha import stats as S

METHODS = ("equal", "inverse_vol", "ridge")
PPY = 252


# ---------------------------------------------------------------- streams -> daily P&L
def _frame(stream):
    if isinstance(stream, dict):
        for k in ("events", "trades"):
            if k in stream and isinstance(stream[k], pd.DataFrame):
                return stream[k]
        raise ValueError("result dict has no 'events' or 'trades' frame")
    return stream


def _ny_dates(x: pd.Series) -> pd.Series:
    t = pd.DatetimeIndex(pd.to_datetime(x))
    t = t.tz_convert(config.TZ).tz_localize(None) if t.tz is not None else t
    return pd.Series(t.normalize(), index=x.index)


def _dates(df: pd.DataFrame) -> pd.Series:
    if "date" in df:
        return pd.to_datetime(df["date"]).dt.normalize()
    for c in ("entry_ts", "ts"):
        if c in df:
            return _ny_dates(df[c])
    raise ValueError("stream needs a date, entry_ts or ts column")


def _pnl_col(df: pd.DataFrame, col: str | None):
    """(values in bps, column used, holding lag in sessions)."""
    if col is None:
        if "ret_bps" in df:
            col = "ret_bps"
        elif "ret" in df:
            col = "ret"
        else:
            nets = [c for c in df.columns if str(c).startswith("net_")]
            if not nets:
                raise ValueError("stream needs net_<horizon> (events), ret/ret_bps (trades) or an explicit col")
            col = nets[0]
    v = df[col].astype(float) * (1e4 if col == "ret" else 1.0)
    lag = 0
    if str(col).startswith(("net_", "excess_", "fwd_")):
        h = str(col).split("_", 1)[1]
        if h.endswith("d") and h[:-1].isdigit():
            lag = max(int(h[:-1]) - 1, 0)       # engine: daily exit at the close of session entry + n - 1
    elif "exit_ts" in df and "entry_ts" in df:
        e, x = _ny_dates(df["entry_ts"]).to_numpy("datetime64[D]"), _ny_dates(df["exit_ts"]).to_numpy("datetime64[D]")
        ok = ~(np.isnat(e) | np.isnat(x))
        lag = int(np.busday_count(e[ok], x[ok]).max()) if ok.any() else 0
    return v, col, max(lag, 0)


def daily_pnl(stream, col: str | None = None) -> pd.Series:
    """Per-date mean net return (bps) of one signal on the dates it fired (no zero filling;
    `pnl_matrix` aligns signals on a common calendar and fills 0)."""
    df = _frame(stream)
    if df is None or not len(df):
        return pd.Series(dtype=float)
    v, used, lag = _pnl_col(df, col)
    s = v.groupby(_dates(df).to_numpy()).mean().dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index, name="date")
    s.attrs.update({"col": used, "lag": lag})
    return s


def pnl_matrix(streams, names=None, col: str | None = None, calendar=None) -> pd.DataFrame:
    """T x N daily P&L (bps) on a common calendar (business days spanning all signals plus every
    date any signal fired), 0 on no-event days. attrs['lags'] = holding lag per signal."""
    if isinstance(streams, dict) and not ({"events", "trades"} & set(streams)):
        names, streams = list(streams), list(streams.values())
    streams = list(streams)
    names = list(names) if names is not None else [f"s{i}" for i in range(len(streams))]
    if len(names) != len(streams):
        raise ValueError("names and streams differ in length")
    ser = {n: daily_pnl(s, col) for n, s in zip(names, streams)}
    nonempty = [s for s in ser.values() if len(s)]
    if not nonempty:
        return pd.DataFrame(columns=names)
    if calendar is None:
        lo, hi = min(s.index.min() for s in nonempty), max(s.index.max() for s in nonempty)
        calendar = pd.bdate_range(lo, hi).union(pd.DatetimeIndex(sorted(set().union(*[set(s.index) for s in nonempty]))))
    X = pd.DataFrame({n: s.reindex(calendar).fillna(0.0) for n, s in ser.items()}, index=pd.DatetimeIndex(calendar, name="date"))
    X.attrs["lags"] = {n: int(s.attrs.get("lag", 0)) for n, s in ser.items()}
    return X


# ---------------------------------------------------------------- weight fitting
def _normalize(w: np.ndarray, n: int) -> np.ndarray:
    w = np.nan_to_num(np.asarray(w, float))
    a = np.abs(w).sum()
    return w / a if a > 0 else np.full(n, 1.0 / n)


def fit_weights(method: str, train: np.ndarray, ridge_alpha: float = 1.0, nonneg: bool = True) -> np.ndarray:
    """Weights from a training block (rows = past days, cols = signals)."""
    n = train.shape[1]
    if method == "equal" or len(train) < 2:
        return np.full(n, 1.0 / n)
    if method == "inverse_vol":
        sd = train.std(axis=0, ddof=1)
        return _normalize(np.where(sd > 0, 1.0 / np.where(sd > 0, sd, 1), 0.0), n)
    if method == "ridge":
        G = train.T @ train
        lam = ridge_alpha * max(np.trace(G), 1e-12) / n
        w = np.linalg.solve(G + lam * np.eye(n), train.T @ np.ones(len(train)))
        if nonneg:
            w = np.clip(w, 0, None)
        return _normalize(w, n)
    raise ValueError(f"unknown method {method!r}; use {METHODS}")


def walk_forward(X: pd.DataFrame, method: str, min_train: int = 252, refit: int = 21, window: str = "expanding",
                 window_len: int = 504, embargo: int | None = None, ridge_alpha: float = 1.0,
                 nonneg: bool = True) -> dict:
    """Out-of-sample combined P&L. Weights used on day t come from rows < (refit day - embargo).
    Returns pnl (OOS combined series), weights (row per refit, indexed by first day applied),
    daily_weights (OOS days x signals), turnover (mean sum|dw| per refit)."""
    A = X.to_numpy(float)
    T, n = A.shape
    if embargo is None:
        embargo = max(X.attrs.get("lags", {}).values(), default=0)
    if T <= min_train + embargo:
        raise ValueError(f"need more than min_train + embargo = {min_train + embargo} days; have {T}")
    W = np.zeros((T, n))
    refits, wrows = [], []
    for r in range(min_train + embargo, T, refit):
        hi = r - embargo                                   # exclusive: rows known before day r
        lo = 0 if window == "expanding" else max(0, hi - window_len)
        w = fit_weights(method, A[lo:hi], ridge_alpha, nonneg)
        W[r:r + refit] = w
        refits.append(X.index[r]); wrows.append(w)
    start = min_train + embargo
    oos = X.index[start:]
    pnl = pd.Series((W[start:] * A[start:]).sum(axis=1), index=oos, name=method)
    wdf = pd.DataFrame(wrows, index=pd.DatetimeIndex(refits, name="refit"), columns=X.columns)
    dw = wdf.diff().abs().sum(axis=1).iloc[1:]
    return {"pnl": pnl, "weights": wdf, "daily_weights": pd.DataFrame(W[start:], index=oos, columns=X.columns),
            "turnover": float(dw.mean()) if len(dw) else 0.0, "embargo": int(embargo), "oos_start": oos[0]}


# ---------------------------------------------------------------- the report
def _perf(x: pd.Series, n_trials: int, sr_var_t: float, boot: bool = True) -> dict:
    m = S.moments(x)
    out = {"days": len(x), "active_days": int((x != 0).sum()), "mean_bps_day": float(x.mean()) if len(x) else np.nan,
           "sharpe_ann": S.sharpe(x, PPY), "t": m["sr"] * math.sqrt(m["n"]) if m["sr"] == m["sr"] else np.nan}
    if m["sr"] == m["sr"]:
        out["psr"] = S.probabilistic_sharpe(m["sr"], m["n"], m["skew"], m["kurt"])
        out["dsr"] = S.deflated_sharpe(m["sr"], m["n"], m["skew"], m["kurt"], n_trials, sr_var_t / m["n"])
    else:
        out["psr"] = out["dsr"] = np.nan
    if boot:
        b = S.block_bootstrap_ci(x, n_boot=500, periods_per_year=PPY)
        out["sharpe_ci_lo"], out["sharpe_ci_hi"] = b["sharpe_ci"]
    return out


def combine(streams, names=None, methods=METHODS, min_train: int = 252, refit: int = 21, window: str = "expanding",
            window_len: int = 504, embargo: int | None = None, ridge_alpha: float = 1.0, nonneg: bool = True,
            holdout: str | None = None, final: bool = False, col: str | None = None, log: bool = True,
            note: str = "") -> dict:
    """Walk-forward combination of signals; see the module docstring. Development runs
    (final=False) use only days before the holdout (explicit, else the earliest holdout of any
    result dict passed, else config.HOLDOUT_START); final=True also reports the holdout part."""
    from lab import experiments
    methods = [methods] if isinstance(methods, str) else list(methods)
    if isinstance(streams, dict) and not ({"events", "trades"} & set(streams)):
        names, streams = list(streams), list(streams.values())
    streams = list(streams)
    if holdout is None:
        hs = [s["holdout"] for s in streams if isinstance(s, dict) and s.get("holdout")]
        holdout = min(hs) if hs else config.HOLDOUT_START
    X = pnl_matrix(streams, names, col)
    lags = X.attrs.get("lags", {})
    if not final:
        X = X[X.index < pd.Timestamp(holdout)]
        X.attrs["lags"] = lags
    if X.shape[1] < 2:
        raise ValueError("combine needs at least two signals")

    n_prior = experiments.total_tests()
    n_trials = max(n_prior + len(methods), 1)
    vt, k_logged = S.trials_t_variance()
    runs = {m: walk_forward(X, m, min_train, refit, window, window_len, embargo, ridge_alpha, nonneg) for m in methods}
    oos_idx = runs[methods[0]]["pnl"].index
    singles = X.loc[oos_idx]

    rows = []
    for m, r in runs.items():
        rows.append({"series": f"combo:{m}", **_perf(r["pnl"], n_trials, vt), "turnover": r["turnover"]})
    for c in X.columns:
        rows.append({"series": c, **_perf(singles[c], n_trials, vt), "turnover": 0.0})
    table = pd.DataFrame(rows).set_index("series")

    single_sr = {c: table.loc[c, "sharpe_ann"] for c in X.columns}
    beats = {m: {c: bool(table.loc[f"combo:{m}", "sharpe_ann"] > s) for c, s in single_sr.items()} for m in methods}
    winners = [m for m in methods if all(beats[m].values())]
    contrib = pd.DataFrame({m: (r["daily_weights"] * singles).sum() for m, r in runs.items()})
    contrib = contrib / contrib.sum().replace(0, np.nan)
    corr = X.corr()
    hold = None
    if final:
        hold = pd.DataFrame([{"series": f"combo:{m}", **_perf(r["pnl"][r["pnl"].index >= pd.Timestamp(holdout)], n_trials, vt, False)}
                             for m, r in runs.items()]).set_index("series")

    best = max(methods, key=lambda m: table.loc[f"combo:{m}", "sharpe_ann"] if table.loc[f"combo:{m}", "sharpe_ann"] == table.loc[f"combo:{m}", "sharpe_ann"] else -np.inf)
    verdict = (f"COMBINE: beats every single signal OOS ({', '.join(winners)})" if winners
               else f"COMBINE: no method beats every single signal OOS (best {best})")
    res = {"verdict": verdict, "table": table, "beats_singles": beats, "done": bool(winners), "best_method": best,
           "corr": corr, "contribution": contrib, "runs": runs, "matrix": X, "holdout": holdout,
           "stage": "final" if final else "dev", "n_tests": n_trials, "required_t": None, "holdout_table": hold,
           "oos_start": oos_idx[0], "oos_end": oos_idx[-1], "embargo": runs[methods[0]]["embargo"],
           "v_t": vt, "k_logged": k_logged}
    from lab.alpha.engine import required_t
    res["required_t"] = required_t(n_trials)
    res["report"] = _report(res, list(X.columns), methods, dict(min_train=min_train, refit=refit, window=window,
                                                                  window_len=window_len, ridge_alpha=ridge_alpha, nonneg=nonneg), note)
    if log:
        b = table.loc[f"combo:{best}"]
        experiments.log_record({
            "ts": pd.Timestamp.now(), "event": "combine:" + "+".join(map(str, X.columns)), "symbol": ",".join(map(str, X.columns))[:200],
            "params": json.dumps({"min_train": min_train, "refit": refit, "window": window, "window_len": window_len,
                                  "embargo": res["embargo"], "ridge_alpha": ridge_alpha, "nonneg": nonneg}),
            "space": json.dumps({"method": methods}), "horizon": "daily", "verdict": verdict,
            "checks": json.dumps({f"{m} beats {c}": v for m, d in beats.items() for c, v in d.items()}),
            "n": int(b["days"]), "excess_bps": float(b["mean_bps_day"]), "t_stat": float(b["t"]),
            "net_bps": float(b["mean_bps_day"]), "unit": "bps/day", "report": res["report"], "note": note,
            "stage": res["stage"], "n_tests": n_trials, "required_t": res["required_t"], "holdout": holdout})
    return res


def _md(df, r=3):
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return "_n/a_"
    return df.round(r).to_markdown()


def summary_md(res: dict) -> str:
    t = res["table"][["days", "active_days", "mean_bps_day", "sharpe_ann", "sharpe_ci_lo", "sharpe_ci_hi", "t", "psr", "dsr", "turnover"]]
    beats = pd.DataFrame(res["beats_singles"]).T
    lines = [f"**{res['verdict']}** ({res['stage']}; OOS {res['oos_start']:%Y-%m-%d} to {res['oos_end']:%Y-%m-%d}, "
             f"embargo {res['embargo']} sessions; DSR counts {res['n_tests']} trials, V_t={res['v_t']:.2f})", "",
             "## Out-of-sample performance (daily P&L, bps)", _md(t), "",
             "## Does each method beat each single signal (OOS Sharpe)?", beats.to_markdown(), "",
             "## Share of combined OOS P&L by signal", _md(res["contribution"]), "",
             "## Signal correlation (daily P&L, full dev sample, descriptive)", _md(res["corr"], 2)]
    if res.get("holdout_table") is not None:
        lines += ["", "## Holdout part only", _md(res["holdout_table"])]
    lines += ["", "Notes: weights at each refit use only rows before (refit day - embargo). DSR uses the global "
              "test count plus the methods tried here; a DSR below 0.95 means the OOS Sharpe is within what the search "
              "itself could produce. Picking the best method after the fact is a selection too."]
    return "\n".join(lines)


def _report(res, names, methods, params, note) -> str:
    out = config.OUT / "alpha"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"combine_{pd.Timestamp.now():%Y%m%d_%H%M%S_%f}.md"
    path.write_text("\n".join([f"# combine {' + '.join(map(str, names))}", "", f"Methods {methods}; params `{json.dumps(params)}`",
                               f"Note: {note}" if note else "", "", summary_md(res)]) + "\n")
    return str(path)


# ---------------------------------------------------------------- recompute per-cell P&L for PBO
def grid_pnl(fn, space: dict, params: dict | None = None, horizon: str = "1d", latency: str = "0s",
             baseline: str = "time_of_day", holdout: str | None = None, col: str | None = None) -> pd.DataFrame:
    """Re-run an event function over its grid WITHOUT logging (these cells are already counted)
    and return the T x N daily net-P&L matrix (pre-holdout), one column per cell: the input
    `stats.pbo` needs, since the experiment log keeps only each run's headline numbers."""
    import itertools
    from lab.alpha import engine as E
    params = params or {}
    holdout = holdout or config.HOLDOUT_START
    cols, streams = [], []
    for combo in (itertools.product(*space.values()) if space else [()]):
        p = {**params, **dict(zip(space.keys(), combo))}
        lab = E.in_period(E.label(fn(**p), (horizon,), latency, baseline), None, holdout)
        streams.append(lab if lab is not None and len(lab) else pd.DataFrame({"date": [], f"net_{horizon}": []}))
        cols.append(json.dumps(dict(zip(space.keys(), combo)), default=str) if space else "base")
    return pnl_matrix(streams, cols, col or f"net_{horizon}")
