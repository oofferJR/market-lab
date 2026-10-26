"""One-page verdict per idea: KEEP / INVESTIGATE / KILL, with every check shown."""
from __future__ import annotations

import base64
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab import config, prop, robustness as rb, study, trades
from lab.events import REGISTRY


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def _tbl(df, r=3):
    return df.round(r).to_html() if isinstance(df, pd.DataFrame) and not df.empty else "<p>n/a</p>"


def run_study(name, grid, feats, params: dict, space: dict, h=30, dose_col=None,
              stop_ticks=None, target_ticks=None, cross: pd.DataFrame | None = None, tag="",
              n_prior_tests: int = 0, holdout: str | None = config.HOLDOUT_START, final: bool = False,
              holdout_looks: int = 0) -> dict:
    """See _run_study. Every grid cell and placebo variant is computed up front in one parallel
    batch (MARKET_LAB_WORKERS processes) and each event definition runs once; same numbers."""
    dev = (None, holdout) if holdout else None
    plist = rb.grid_params(space, {k: v for k, v in params.items() if k not in space})
    if "level_offset_ticks" in REGISTRY[name].__code__.co_varnames:
        plist += rb.placebo_params(params)
    with rb.session(name, grid, feats, h, dev, plist, params=params):
        return _run_study(name, grid, feats, params, space, h, dose_col, stop_ticks, target_ticks, cross, tag,
                          n_prior_tests, holdout, final, holdout_looks)


def _run_study(name, grid, feats, params: dict, space: dict, h=30, dose_col=None,
               stop_ticks=None, target_ticks=None, cross: pd.DataFrame | None = None, tag="",
               n_prior_tests: int = 0, holdout: str | None = config.HOLDOUT_START, final: bool = False,
               holdout_looks: int = 0) -> dict:
    """Development mode (default): every number, grid, placebo and the validation split use
    only events BEFORE `holdout`, so iterating on an idea never peeks at the holdout years.
    `final=True` is the one look at the holdout: the out-of-sample check then uses events
    on/after `holdout`. `n_prior_tests` (experiments.total_tests()) raises the t hurdle for
    everything tried before; `holdout_looks` = earlier final looks at this event+symbol."""
    sym = grid.sym
    out_dir = config.OUT / f"study_{name}_{sym}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = (None, holdout) if holdout else None

    ev = rb.events(name, grid, feats, params)
    lab_all = study.label(grid, ev)
    lab_all.to_csv(out_dir / "events.csv", index=False)
    lab = rb.in_period(lab_all, dev)                 # everything below sees only the dev period
    hold = lab_all[lab_all["date"] >= pd.Timestamp(holdout)] if (holdout and final and len(lab_all)) else lab_all.iloc[0:0]
    summ = study.summary(lab)
    exc = study.excursions(lab) if len(lab) else pd.DataFrame()

    gs = rb.grid_search(name, grid, feats, space, h, fixed={k: v for k, v in params.items() if k not in space},
                        period=dev, n_prior_tests=n_prior_tests)
    gs.to_csv(out_dir / "grid_search.csv", index=False)
    req_t, plat, n_tests = gs.attrs["required_t"], rb.plateau_score(gs), gs.attrs["n_tests"]
    if "level_offset_ticks" in REGISTRY[name].__code__.co_varnames:
        pl, pl_kind = rb.placebo(name, grid, feats, params, h=h, period=dev), "fake price levels"
    else:
        pl, pl_kind = rb.placebo_dates(name, grid, feats, params, h=h, period=dev), "random other days"
    yr = rb.by_year(lab, h) if len(lab) else pd.DataFrame()
    if final:
        sp = pd.DataFrame([{"part": "in_sample", "years": _span(lab), **rb._stat(lab, h)},
                           {"part": "out_of_sample", "years": _span(hold), **rb._stat(hold, h)}]).set_index("part")
        oos_label = f"holdout (>= {holdout}) excess > 0 with t > 1.5"
    else:
        sp = rb.split_test(lab, h) if len(lab) else pd.DataFrame()
        oos_label = "validation (late pre-holdout years) excess > 0 with t > 1.5"
    reg = rb.by_regime(lab, feats, h) if len(lab) else {}
    dose = study.dose_response(lab, dose_col, h) if dose_col and len(lab) else pd.DataFrame()

    # trades: default stop/target from the excursion data (median MAE / MFE)
    if stop_ticks is None and len(exc):
        stop_ticks = max(4.0, float(np.ceil(exc.loc[0.75, "MAE_ticks"])))
    if target_ticks is None and len(exc):
        target_ticks = max(4.0, float(np.ceil(exc.loc[0.5, "MFE_ticks"])))
    tr = trades.simulate(grid, lab, stop_ticks, target_ticks, max_minutes=h) if len(lab) else pd.DataFrame()
    ts = trades.summary(tr)
    props = [prop.simulate(tr, grid.dates, f, n_accounts=3000) for f in prop.FIRMS] if len(tr) else []

    main = summ.loc[h] if h in summ.index else None
    checks = {
        f"|t| at {h}m >= {req_t:.2f} (hurdle after {n_tests} tests: {n_prior_tests} earlier + {len(gs)} in this grid)":
            bool(main is not None and abs(main["t_stat"]) >= req_t),
        "plateau: >= 70% of grid has the same sign": bool(plat >= 0.7) if not np.isnan(plat) else False,
        f"placebo: real beats >= 80% of {pl_kind}":
            bool(pl is not None and pl.attrs["real_beats_share"] >= 0.8),
        ">= 60% of years positive": bool(len(yr) and yr.attrs["share_years_positive"] >= 0.6),
        oos_label: bool(len(sp) and "out_of_sample" in sp.index and sp.loc["out_of_sample", "excess_ticks"] > 0
                        and sp.loc["out_of_sample", "t_stat"] > 1.5),
        "trades positive after costs": bool(ts.get("ev_ticks", -1) > 0),
    }
    passed = sum(checks.values())
    verdict = "KEEP" if passed == len(checks) else "INVESTIGATE" if passed >= 4 else "KILL"
    stage = "final" if final else "dev"
    note = (f"<p><b>Stage: {stage}.</b> " + (f"Events before {holdout} only; the holdout is untouched." if not final and holdout
            else f"One look at the holdout (>= {holdout})." if final else "No holdout set.") + "</p>")
    if final and holdout_looks:
        note += (f"<p style='color:#c44'><b>Warning:</b> the holdout for {name} on {sym} was already viewed "
                 f"{holdout_looks} time(s). This is no longer a clean out-of-sample test.</p>")

    sections = [("Verdict", f"<h3>{verdict} ({passed}/{len(checks)} checks)</h3>" + note + "<ul>"
                 + "".join(f"<li>{'PASS' if v else 'FAIL'} - {k}</li>" for k, v in checks.items()) + "</ul>"),
                ("Parameters", f"<pre>{json.dumps(params, indent=1)}</pre>"),
                ("Event outcome vs time-of-day baseline (ticks, direction-adjusted)", _tbl(summ)),
                ("Excursions (where stops/targets belong)", _tbl(exc, 1))]
    if len(dose):
        sections.append((f"Dose-response: {dose_col}", _tbl(dose)))
    gk = list(space)
    if len(gk) == 2 and len(gs):
        pv = gs.pivot(index=gk[0], columns=gk[1], values="t_stat")
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(pv.values, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
        ax.set_xticks(range(len(pv.columns)), pv.columns); ax.set_yticks(range(len(pv.index)), pv.index)
        ax.set_xlabel(gk[1]); ax.set_ylabel(gk[0]); fig.colorbar(im, label="t-stat")
        for (a, b), v in np.ndenumerate(pv.values):
            ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=8)
        ax.set_title("Parameter surface (want a smooth block, not one hot cell)")
        sections.append(("Grid search", _png(fig) + f"<p>plateau score {plat:.2f}</p>"))
    else:
        sections.append(("Grid search", _tbl(gs)))
    if pl is not None:
        share = pl.attrs["real_beats_share"]
        sections.append((f"Placebo ({pl_kind})", _tbl(pl) + (f"<p>real beats {share:.0%} of fakes</p>" if pd.notna(share) else "")))
    if len(yr):
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.bar(yr.index.astype(str), yr["excess_ticks"], color=np.where(yr["excess_ticks"] > 0, "#2a7", "#c44"))
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("excess ticks"); ax.set_title("By year")
        plt.setp(ax.get_xticklabels(), rotation=45)
        sections.append(("By year", _png(fig) + _tbl(yr)))
    sections.append(("In-sample vs out-of-sample" if final else "Validation split (pre-holdout only)", _tbl(sp)))
    for k, v in reg.items():
        sections.append((f"By {k}", _tbl(v)))
    if cross:
        sections.append(("Cross-market (same params)", _tbl(cross)))
    sections.append((f"Trades: stop {stop_ticks} / target {target_ticks} ticks, {h}m time stop, 1 tick costs",
                     f"<pre>{json.dumps(ts, indent=1, default=float)}</pre>"))
    if props:
        sections.append(("Prop accounts fed by this trade stream (1 contract)", _tbl(pd.DataFrame(props).set_index("firm"), 2)))

    html = (f"<html><head><meta charset='utf-8'><title>{name} {sym}</title><style>"
            "body{font-family:system-ui;margin:16px;max-width:1000px}table{border-collapse:collapse;font-size:12px}"
            "td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}img{max-width:100%}</style></head><body>"
            f"<h1>{name} on {sym}</h1><p>{REGISTRY[name].__doc__}</p>"
            + "".join(f"<h2>{a}</h2>{b}" for a, b in sections) + "</body></html>")
    (out_dir / "report.html").write_text(html)
    return {"verdict": verdict, "checks": checks, "summary": summ, "trades": ts,
            "report": str(out_dir / "report.html"), "prop": props, "stage": stage,
            "n_tests": n_tests, "required_t": req_t, "holdout": holdout}


def _span(lab: pd.DataFrame) -> str:
    return f"{lab['year'].min()}-{lab['year'].max()}" if len(lab) else ""
