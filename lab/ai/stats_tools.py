"""Agent tools for overfitting diagnostics and signal combination (markdown out, never raw rows).

  overfit_report(event_name)       deflated Sharpe, expected best-of-N t, Harvey-Liu haircuts,
                                   BHY across the whole log, and (when the idea can be re-run)
                                   PBO + bootstrap CI from recomputed per-cell daily P&L
  combine_signals(names, method)   walk-forward combination of registered signals (logged)
  grid_pnl_for(event_name, sql)    the T x N per-cell daily P&L matrix the log does not keep
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import stats as st

from lab.alpha import stats as S


def _key(event_name: str) -> str | None:
    from lab import experiments
    h = experiments.history()
    if not len(h):
        return None
    names = set(h["event"].astype(str))
    for k in (event_name, f"signal:{event_name}", f"stream:{event_name}", f"combine:{event_name}"):
        if k in names:
            return k
    return None


def _cells(space) -> int:
    try:
        return int(np.prod([len(v) for v in json.loads(space).values()]))
    except Exception:
        return 1


def _jl(x) -> dict:
    try:
        return json.loads(x) if isinstance(x, str) and x else {}
    except Exception:
        return {}


def grid_pnl_for(event_name: str, sql: str | None = None, row: pd.Series | None = None) -> tuple[pd.DataFrame | None, str]:
    """Recompute the per-cell daily P&L of a logged idea's latest grid (pre-holdout, not logged:
    these cells are already counted). Works for registered python signals (`signal:<name>`), SQL
    ideas when the SQL is passed (`sql=`; the log does not store it) and futures-harness events.
    Returns (matrix or None, explanation)."""
    from lab import config, experiments
    from lab.alpha import combine as C
    key = _key(event_name) or event_name
    if row is None:
        h = experiments.history(key)
        if not len(h):
            return None, f"no logged runs for {event_name}"
        row = h.sort_values("ts").iloc[-1]
    params, space = _jl(row.get("params")), _jl(row.get("space"))
    space = {k: v for k, v in space.items() if k != "_"}
    holdout = str(row.get("holdout"))[:10] if row.get("holdout") is not None and str(row.get("holdout")) not in ("None", "nan") else config.HOLDOUT_START
    horizon = row.get("horizon")
    kind, _, name = key.partition(":") if ":" in key else ("futures", "", key)
    try:
        if kind == "signal":
            from lab.alpha import engine as E
            E.load_ideas()
            fn = None
            if sql:
                from lab.ai import tools
                import re

                def fn(**p):
                    q = sql.format(**p) if p else sql
                    if not re.match(r"^\s*(select|with)\b", q, re.I) or tools.FORBIDDEN.search(q):
                        raise ValueError("signal SQL must be a single read-only SELECT/WITH")
                    return tools._db().execute(q).df()
            elif name in E.SIGNALS:
                fn = E.SIGNALS[name].fn
                params = {**E.SIGNALS[name].defaults, **params}
            if fn is None:
                return None, (f"`{name}` is not a registered python signal (probably a SQL idea): the log keeps params and "
                              "grid but not the SQL. Pass `sql=` (the same query with {param} placeholders) to recompute.")
            base = {k: v for k, v in params.items() if k not in space}
            X = C.grid_pnl(fn, space, base, str(horizon or "1d"), baseline=str(row.get("baseline") or "time_of_day")
                           if str(row.get("baseline")) not in ("None", "nan") else "time_of_day", holdout=holdout)
            return X, f"recomputed {X.shape[1]} cell(s), {len(X)} days, net_{horizon} bps (pre-holdout {holdout})"
        if kind == "futures":
            from lab.events import REGISTRY
            from lab import study
            if name not in REGISTRY:
                return None, f"`{name}` is not a futures-harness event"
            import itertools
            g, f = experiments._data(str(row.get("symbol") or "ES"))
            hz = int(horizon)
            cols, streams = [], []
            for combo in (itertools.product(*space.values()) if space else [()]):
                p = {**params, **dict(zip(space.keys(), combo))}
                lab = study.label(g, REGISTRY[name](g, f, **p), horizons=(hz,))
                lab = lab[lab["date"] < pd.Timestamp(holdout)] if len(lab) else pd.DataFrame({"date": [], f"excess_{hz}": []})
                streams.append(lab); cols.append(json.dumps(dict(zip(space.keys(), combo))) if space else "base")
            X = C.pnl_matrix(streams, cols, f"excess_{hz}")
            return X, f"recomputed {X.shape[1]} cell(s), {len(X)} days, excess ticks at {hz}m, no costs (pre-holdout {holdout})"
        return None, (f"`{key}` is a {kind} run; its simulator/inputs are not stored in the log. Re-run each variant "
                      "yourself and pass the trade frames to `lab.alpha.combine.pnl_matrix`, then `lab.alpha.stats.pbo`.")
    except Exception as e:
        return None, f"recompute failed: {type(e).__name__}: {e}"


def overfit_report(event_name: str, recompute: bool = True, sql: str | None = None) -> str:
    """Deflated-Sharpe / PBO style diagnostics for one logged idea, from what the log holds."""
    from lab import experiments
    from lab.alpha.engine import required_t
    key = _key(event_name)
    if key is None:
        return f"no logged runs for `{event_name}` (see experiments())"
    allh = experiments.history()
    h = allh[allh["event"] == key].sort_values("ts")
    row = h.iloc[-1]
    N = max(experiments.total_tests(), 1)
    idea_cells = int(sum(_cells(s) for s in h["space"]))
    vt, k = S.trials_t_variance()
    t = float(row["t_stat"]) if row.get("t_stat") == row.get("t_stat") and row.get("t_stat") is not None else float("nan")
    n = int(row["n"]) if row.get("n") == row.get("n") and row.get("n") is not None else 0
    unit = row.get("unit") if "unit" in row and isinstance(row.get("unit"), str) else ("ticks" if "excess_ticks" in row and row.get("excess_ticks") == row.get("excess_ticks") else "bps")
    out = [f"# Overfitting report: {key}", "",
           f"Latest run {pd.Timestamp(row['ts']):%Y-%m-%d %H:%M}, stage {row.get('stage')}, verdict **{row.get('verdict')}**; "
           f"{len(h)} logged run(s) of this idea using {idea_cells} grid cell(s); {N} tests in the whole log.", ""]
    if not (t == t) or n < 3:
        out.append("The latest run has no usable t-stat / sample size, so nothing can be deflated.")
        return "\n".join(out)

    sr = t / math.sqrt(n)
    emax = math.sqrt(vt) * S.expected_max_z(N)
    d_glob = S.deflated_sharpe_detail(sr, n, 0.0, 3.0, N, vt / n)
    d_idea = S.deflated_sharpe_detail(sr, n, 0.0, 3.0, max(idea_cells, 1), vt / n)
    tl = S._arr(allh["t_stat"]) if "t_stat" in allh else np.array([])
    pv = 2 * st.norm.sf(np.abs(tl))
    bhy = S.bhy_threshold(pv)
    others = allh.drop(index=row.name)["t_stat"] if "t_stat" in allh else pd.Series(dtype=float)
    p_others = 2 * st.norm.sf(np.abs(S._arr(others)))
    hc = S.haircut_sharpe(t, N, years=1.0, pvalues=p_others if len(p_others) else None)   # t units: sr=t over "1 year"
    rows = [
        ("headline t (date-clustered)", f"{t:.2f} on n={n}"),
        ("Bonferroni hurdle for all tests (what the battery uses)", f"{required_t(N):.2f}"),
        (f"expected best t of {N} noise trials (EVT, sqrt(V_t)={math.sqrt(vt):.2f})", f"{emax:.2f}"),
        ("deflated Sharpe, all tests in the log", f"{d_glob['dsr']:.3f}"),
        (f"deflated Sharpe, this idea's {idea_cells} cell(s) only", f"{d_idea['dsr']:.3f}"),
        ("PSR vs 0 (no multiple-testing adjustment)", f"{d_glob['psr0']:.3f}"),
        ("Harvey-Liu haircut t: Bonferroni / Holm / BHY", " / ".join(f"{hc[m]['t_adj']:.2f} ({hc[m]['haircut']:.0%} off)" for m in ("bonferroni", "holm", "bhy"))),
        (f"BHY t cut-off across all {bhy['m']} logged headline t-stats", f"{bhy['t_threshold']:.2f} ({bhy['n_reject']} pass; Bonferroni would pass {int((pv <= 0.05 / max(len(pv), 1)).sum())})"),
        ("this idea passes BHY across the log", str(bool(abs(t) >= bhy["t_threshold"]))),
    ]
    out += ["| diagnostic | value |", "|---|---|", *[f"| {a} | {b} |" for a, b in rows], "",
            "Read: DSR = probability the true Sharpe beats the best a noise search of that size would show; "
            "want >= 0.95. Approximations: per-observation SR = t / sqrt(n) (t is date-clustered, so n overstates the "
            "independent observations; DSR in t units barely depends on it); skew 0 and kurtosis 3 assumed (fat tails and "
            f"negative skew LOWER the DSR); cross-trial variance V_t = {vt:.2f} from {k} logged t-stats, floored at 1 "
            "(the null). The log keeps one headline t per run, not every cell, and no per-period returns."]

    if not recompute:
        out += ["", "PBO needs per-period P&L for every grid cell, which the log does not store: run with "
                "recompute=True (python signals and futures events; SQL ideas need `sql=`)."]
        return "\n".join(out)
    X, why = grid_pnl_for(key, sql=sql, row=row)
    out += ["", "## Recomputed from the data (not logged; these cells were already counted)", why]
    if X is None or not len(X):
        return "\n".join(out)
    main = X.iloc[:, 0]
    base = {kk: vv for kk, vv in _jl(row.get("params")).items()}
    for c in X.columns:                        # the column matching the run's params, if any
        cd = _jl(c) if c != "base" else {}
        if cd and all(base.get(kk) == vv for kk, vv in cd.items()):
            main = X[c]
            break
    m = S.moments(main)
    b = S.block_bootstrap_ci(main, n_boot=1000)
    if m["sr"] == m["sr"]:
        dd = S.deflated_sharpe_detail(m["sr"], m["n"], m["skew"], m["kurt"], N, vt / m["n"])
        out += [f"- main cell daily P&L: {m['n']} days, annualized Sharpe {S.sharpe(main):.2f} "
                f"(stationary-bootstrap 95% CI {b['sharpe_ci'][0]:.2f} to {b['sharpe_ci'][1]:.2f}, block {b['block']}), "
                f"skew {m['skew']:.2f}, kurtosis {m['kurt']:.1f}",
                f"- deflated Sharpe with the measured skew/kurtosis: {dd['dsr']:.3f} (SR0 {dd['sr0'] * math.sqrt(252):.2f} annualized)",
                f"- min track record for PSR 0.95 at this Sharpe: {S.min_track_record_length(m['sr'], m['skew'], m['kurt']):.0f} days"]
    if X.shape[1] >= 2:
        splits = 16 if len(X) >= 320 else max(2, (len(X) // 20) // 2 * 2)
        p = S.pbo(X, n_splits=splits)
        out += [f"- PBO (CSCV, {p['n_splits']} blocks, {p['n_combos']} splits, {p['n_variants']} cells): **{p['pbo']:.2f}**; "
                f"median logit {p['logit_median']:.2f}; OOS Sharpe of the in-sample winner vs its IS Sharpe: slope "
                f"{p['degradation']['slope']:.2f}; P(winner loses OOS) {p['prob_oos_loss']:.2f}",
                "  (PBO near 0.5 or above = picking the best cell is no better than picking at random; with "
                "<= 6 cells it is coarse and one sample's PBO is noisy)"]
    else:
        out.append("- PBO needs >= 2 grid cells; this run had a one-cell grid.")
    return "\n".join(out)


def combine_signals(names: list | str, method: str = "all", min_train: int = 252, refit: int = 21,
                    window: str = "expanding", note: str = "", final: bool = False) -> str:
    """Walk-forward combination of registered python signals (names as in signals()), each at
    its latest logged params and horizon (defaults/1d if never logged). The run is logged and
    its methods count toward the global hurdle."""
    from lab import config, experiments
    from lab.alpha import combine as C
    from lab.alpha import engine as E
    if isinstance(names, str):
        names = [x.strip() for x in names.split(",") if x.strip()]
    if len(names) < 2:
        return "give at least two signal names"
    methods = list(C.METHODS) if method in (None, "", "all") else [m.strip() for m in str(method).split(",")]
    bad = [m for m in methods if m not in C.METHODS]
    if bad:
        return f"unknown method(s) {bad}; use {list(C.METHODS)} or 'all'"
    E.load_ideas()
    streams, holds = {}, []
    for nm in names:
        nm = nm.removeprefix("signal:")
        sig = E.SIGNALS.get(nm)
        if sig is None:
            return f"`{nm}` is not a registered python signal (signals() lists them); SQL ideas: pass event frames to lab.alpha.combine.combine"
        h = experiments.history(f"signal:{nm}")
        last = h.sort_values("ts").iloc[-1] if len(h) else None
        params = {**sig.defaults, **(_jl(last["params"]) if last is not None else {})}
        hz = str(last["horizon"]) if last is not None and last.get("horizon") else "1d"
        bl = str(last.get("baseline")) if last is not None and str(last.get("baseline")) not in ("None", "nan") else "time_of_day"
        try:
            streams[nm] = E.label(sig.fn(**params), (hz,), baseline=bl)
        except Exception as e:
            return f"error building {nm}: {type(e).__name__}: {e}"
        hd = experiments.idea_holdout(f"signal:{nm}")
        if hd:
            holds.append(hd)
    try:
        r = C.combine(streams, methods=methods, min_train=min_train, refit=refit, window=window,
                      holdout=min(holds) if holds else config.HOLDOUT_START, final=final, note=note)
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
    return C.summary_md(r) + f"\n\nreport: {r['report']}"
