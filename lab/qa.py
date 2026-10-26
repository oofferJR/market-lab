"""Data-quality checks over the lake. Every check is a DuckDB query, so it scales to all the
1-minute bars without loading them into pandas.

    python -m lab.qa                 # run everything, write output/qa/latest/*.md, exit 1 on critical
    python -m lab.qa --only dupes rowcounts

Checks (severity in brackets):
  dupes       duplicate 1-min bars (same symbol and minute)                  [critical]
  sessions    NYSE trading days with no regular-session bars, per future     [warn; critical if > 1% missing]
  rolls       roll days per year; big gaps on days NOT flagged as roll        [warn; critical for unflagged gaps]
  timezone    the cash-open volume spike must sit near 09:30 ET every month   [critical if it moved ~1 hour]
  spikes      1-min moves beyond 10 sigma                                      [warn]; >= 20 sigma and >= 80%
              reversed within 3 bars (a bad print)                             [critical]
  stale       tables and FRED series not updated within their cadence        [warn]
  rowcounts   a table shrank since the previous run (history wiped)          [critical]

journal.build() calls gate(): if the latest QA run has a critical failure (or the lake changed
since and a fresh run fails), day cards are not rebuilt.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday)

from lab import config, lake

QA_DIR = config.LAKE / "qa"
REPORT_DIR = config.OUT / "qa" / "latest"
COUNTS = QA_DIR / "rowcounts.parquet"
STATUS = QA_DIR / "latest.json"

SPIKE_SIGMA = 10.0
BAD_PRINT_SIGMA = 20.0
MISSING_CRITICAL_SHARE = 0.01
UNFLAGGED_GAP_ATR = 8.0
ROWCOUNT_DROP = 0.005
# max age in days before a table counts as stale (default 7)
CADENCE = {"positioning": 10, "treasury_auctions": 14, "f13_totals": 140, "f13_positions": 140,
           "fundamentals": 120, "facts": 120, "sectors": 30, "papers_dated": 30, "research": 14,
           "fda_approvals": 30, "clinical_trials": 30, "congress_trades": 30, "experiments": 10_000,
           "periods": 10, "paths": 7, "regimes": 7, "cards": 7}


class QAError(RuntimeError):
    pass


# ---------------------------------------------------------------- NYSE calendar
class NYSECalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SPECIAL_CLOSURES = ["2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]


def trading_days(start, end) -> pd.DatetimeIndex:
    hol = NYSECalendar().holidays(start, end)
    days = pd.bdate_range(start, end)
    # New Year's Day on a Saturday is not observed on the prior Friday by NYSE
    hol = hol[~((hol.month == 12) & (hol.day == 31))]
    return days.difference(hol).difference(pd.DatetimeIndex(SPECIAL_CLOSURES))


# ---------------------------------------------------------------- checks
def _r(check, source, severity, message, n=None):
    return {"check": check, "source": source, "severity": severity, "message": message, "n": n}


def _futures(con) -> list[str]:
    if "bars_1m" not in lake.available_views(con):
        return []
    return [r[0] for r in con.execute(
        "select distinct symbol from bars_1m where asset_class = 'futures' order by 1").fetchall()]


def check_dupes(con):
    if "bars_1m" not in lake.available_views(con):
        return []
    df = con.execute("""select asset_class, symbol, count(*) as n, min(ts) as first_ts from
                          (select asset_class, symbol, ts from bars_1m group by all having count(*) > 1)
                        group by all""").df()
    out = [_r("dupes", f"{r.asset_class}/{r.symbol}", "critical",
              f"{r.n} duplicated minutes (first {str(r.first_ts)[:16]})", int(r.n)) for r in df.itertuples()]
    return out or [_r("dupes", "bars_1m", "ok", "no duplicated minutes")]


def check_sessions(con):
    out = []
    for sym in _futures(con):
        s, e = config.session(sym) if sym in config.INSTRUMENTS else ("09:30", "16:00")
        have = con.execute(f"""select distinct cast(ts as date) d from bars_1m
                               where asset_class='futures' and symbol='{sym}'
                                 and strftime(ts, '%H:%M') >= '{s}' and strftime(ts, '%H:%M') < '{e}'""").df()
        if have.empty:
            continue
        d = pd.to_datetime(have["d"])
        exp = trading_days(d.min(), d.max())
        miss = exp.difference(pd.DatetimeIndex(d))
        share = len(miss) / max(len(exp), 1)
        sev = "critical" if share > MISSING_CRITICAL_SHARE else "warn" if len(miss) else "ok"
        msg = (f"{len(miss)} of {len(exp)} NYSE days missing ({share:.2%})"
               + (": " + ", ".join(x.strftime("%Y-%m-%d") for x in miss[-8:]) + (" ..." if len(miss) > 8 else "")
                  if len(miss) else ""))
        out.append(_r("sessions", f"futures/{sym}", sev, msg, len(miss)))
    return out


def check_rolls(con):
    if "daily" not in lake.available_views(con):
        return []
    cols = [r[0] for r in con.execute("describe daily").fetchall()]
    if "roll" not in cols:
        return []
    df = con.execute("""select symbol, date, open, high, low, close, roll from daily
                        where asset_class = 'futures' order by symbol, date""").df()
    out = []
    for sym, d in df.groupby("symbol"):
        d = d.set_index("date")
        prev = d["close"].shift()
        tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
        atr = tr.rolling(20).mean().shift()
        gap = ((d["open"] - prev).abs() / atr)
        bad = gap[(gap > UNFLAGGED_GAP_ATR) & ~d["roll"].fillna(False).astype(bool)]
        per_year = d["roll"].fillna(False).astype(bool).groupby(d.index.year).sum()
        churn = per_year[per_year > 12]
        if len(bad):
            out.append(_r("rolls", f"futures/{sym}", "critical",
                          f"{len(bad)} gaps > {UNFLAGGED_GAP_ATR:g} ATR on days not flagged as roll: "
                          + ", ".join(f"{i:%Y-%m-%d} ({v:.1f} ATR)" for i, v in bad.tail(5).items()), len(bad)))
        if len(churn):
            out.append(_r("rolls", f"futures/{sym}", "warn",
                          "front contract flips too often (by-volume roll churning): "
                          + ", ".join(f"{y}: {n}" for y, n in churn.items()), int(churn.sum())))
        if not len(bad) and not len(churn):
            out.append(_r("rolls", f"futures/{sym}", "ok",
                          f"median {per_year.median():.0f} roll days/year, no unflagged gaps"))
    return out


def check_timezone(con):
    out = []
    for sym in [s for s in _futures(con) if s in config.EQUITY_INDEX]:
        df = con.execute(f"""
            with d as (
              select cast(ts as date) as day, arg_max(strftime(ts, '%H:%M'), volume) as peak
              from bars_1m where asset_class='futures' and symbol='{sym}'
                and strftime(ts, '%H:%M') between '08:00' and '10:59'
              group by 1)
            select strftime(day, '%Y-%m') as month, mode(peak) as peak, count(*) as days from d group by 1 order by 1""").df()
        # a DST/timezone bug moves the spike by an hour; a few minutes of noise is not a shift
        bad = df[(df["peak"] < "09:25") | (df["peak"] > "09:45")]
        if len(bad):
            out.append(_r("timezone", f"futures/{sym}", "critical",
                          "cash-open volume spike not at 09:30 ET in " + ", ".join(
                              f"{m} (at {p})" for m, p in zip(bad["month"].tail(6), bad["peak"].tail(6))), len(bad)))
        else:
            out.append(_r("timezone", f"futures/{sym}", "ok", f"open spike at 09:30 in all {len(df)} months"))
    return out


def check_spikes(con):
    if "bars_1m" not in lake.available_views(con):
        return []
    df = con.execute(f"""
        with r as (
          select asset_class, symbol, ts,
                 ln(close / lag(close) over w) as lr,
                 ts - lag(ts) over w as dt
          from bars_1m where close > 0
          window w as (partition by asset_class, symbol order by ts)),
        s as (
          select *, stddev_samp(lr) over (partition by asset_class, symbol order by ts
                                          rows between 500 preceding and 1 preceding) as sd,
                 sum(lr) over (partition by asset_class, symbol order by ts
                               rows between 1 following and 3 following) as next3
          from r where dt = interval 1 minute)
        select asset_class, symbol, ts, lr, sd, next3 from s
        where sd > 0 and abs(lr) > {SPIKE_SIGMA} * sd""").df()
    out = []
    if df.empty:
        return [_r("spikes", "bars_1m", "ok", f"no 1-min moves beyond {SPIKE_SIGMA:g} sigma")]
    df["bad_print"] = ((df["lr"].abs() >= BAD_PRINT_SIGMA * df["sd"])
                       & ((df["lr"] + df["next3"]).abs() <= 0.2 * df["lr"].abs()))
    for (ac, sym), g in df.groupby(["asset_class", "symbol"]):
        bad, big = g[g["bad_print"]], g[~g["bad_print"]]
        if len(bad):
            out.append(_r("spikes", f"{ac}/{sym}", "critical",
                          f"{len(bad)} bad prints (>= {BAD_PRINT_SIGMA:g} sigma, >= 80% reversed within 3 min): "
                          + ", ".join(str(t)[:16] for t in bad["ts"].tail(5)), len(bad)))
        if len(big):
            out.append(_r("spikes", f"{ac}/{sym}", "warn",
                          f"{len(big)} moves > {SPIKE_SIGMA:g} sigma (check they're real): "
                          + ", ".join(str(t)[:16] for t in big["ts"].tail(5)), len(big)))
    return out


def check_stale(con, today=None):
    today = pd.Timestamp(today or date.today())
    out = []
    cat = lake.catalog(con)
    for r in cat.itertuples():
        if not r.to:
            continue
        age = (today - pd.Timestamp(r.to)).days
        lim = CADENCE.get(r.table, 7)
        if age > lim:
            out.append(_r("stale", r.table, "warn", f"last row {r.to}, {age} days old (limit {lim})", age))
    if "fred" in lake.available_views(con):
        fcols = {r[0] for r in con.execute("describe fred").fetchall()}
        # judge freshness by when values were PUBLISHED (weekly H.10 FX etc.), not the period they cover
        last = "max(coalesce(available, date))" if "available" in fcols else "max(date)"
        f = con.execute(f"""select series, {last} as last, median(gap) as cadence from (
                             select series, date, {'available' if 'available' in fcols else 'date'} as available,
                                    date_diff('day', lag(date) over (partition by series order by date), date) as gap
                             from fred) group by 1""").df()
        for r in f.itertuples():
            if pd.isna(r.last) or pd.isna(r.cadence):
                continue
            age = (today - pd.Timestamp(r.last)).days
            lim = 3 * float(r.cadence) + 5
            if age > lim:
                out.append(_r("stale", f"fred/{r.series}", "warn",
                              f"last published {pd.Timestamp(r.last):%Y-%m-%d}, {age} days ago (cadence ~{r.cadence:.0f}d)", age))
    return out or [_r("stale", "lake", "ok", "every table within its cadence")]


def check_rowcounts(con, save=True):
    cat = lake.catalog(con)[["table", "rows"]]
    now = cat.assign(run=pd.Timestamp.now())
    out = []
    if COUNTS.exists():
        hist = pd.read_parquet(COUNTS)
        last = hist[hist["run"] == hist["run"].max()].set_index("table")["rows"]
        for r in cat.itertuples():
            if r.table in last.index and last[r.table] > 0:
                drop = 1 - r.rows / last[r.table]
                if drop > ROWCOUNT_DROP:
                    out.append(_r("rowcounts", r.table, "critical",
                                  f"rows fell {last[r.table]:,} -> {r.rows:,} ({drop:.1%}) since the last run", int(last[r.table] - r.rows)))
        gone = set(last.index) - set(cat["table"])
        for t in sorted(gone):
            out.append(_r("rowcounts", t, "critical", f"table disappeared (had {last[t]:,} rows)", int(last[t])))
        now = pd.concat([hist, now], ignore_index=True)
    if save:
        QA_DIR.mkdir(parents=True, exist_ok=True)
        now.to_parquet(COUNTS, index=False)
    return out or [_r("rowcounts", "lake", "ok", f"{len(cat)} tables, none shrank")]


CHECKS = {"dupes": check_dupes, "sessions": check_sessions, "rolls": check_rolls, "timezone": check_timezone,
          "spikes": check_spikes, "stale": check_stale, "rowcounts": check_rowcounts}


# ---------------------------------------------------------------- run / report / gate
def run(only=None, con=None, write=True) -> pd.DataFrame:
    con = con or lake.connect()
    rows = []
    for name in (only or CHECKS):
        try:
            rows += CHECKS[name](con)
        except Exception as e:                       # a broken check is itself a critical finding
            rows.append(_r(name, "qa", "critical", f"check crashed: {type(e).__name__}: {e}"))
    res = pd.DataFrame(rows, columns=["check", "source", "severity", "message", "n"])
    if write:
        _write(res, full=only is None)
    return res


def _write(res: pd.DataFrame, full: bool):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for f in REPORT_DIR.glob("*.md"):
        f.unlink()
    stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    for src, g in res.groupby(res["source"].str.split("/").str[0]):
        lines = [f"# QA: {src}  ({stamp})", ""] + [
            f"- **{r.severity.upper()}** `{r.check}` {r.source}: {r.message}" for r in g.itertuples()]
        (REPORT_DIR / f"{src}.md").write_text("\n".join(lines) + "\n")
    crit = res[res["severity"] == "critical"]
    summary = [f"# QA summary ({stamp})", "",
               f"{len(crit)} critical, {(res['severity'] == 'warn').sum()} warnings, {(res['severity'] == 'ok').sum()} ok", ""]
    summary += [f"- **CRITICAL** `{r.check}` {r.source}: {r.message}" for r in crit.itertuples()]
    (REPORT_DIR / "summary.md").write_text("\n".join(summary) + "\n")
    if full:
        QA_DIR.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps({"ts": pd.Timestamp.now().isoformat(), "critical": int(len(crit)),
                                      "failures": crit[["check", "source", "message"]].to_dict("records")}, indent=1))


def _lake_mtime() -> float:
    newest = 0.0
    for p in config.LAKE.rglob("*.parquet"):
        if QA_DIR in p.parents or config.JOURNAL in p.parents or (config.LAKE / "experiments") in p.parents:
            continue
        newest = max(newest, p.stat().st_mtime)
    return newest


def gate():
    """Raise QAError if the data is not fit to build cards from. Re-runs QA when the lake
    changed after the last run (or QA never ran)."""
    fresh = STATUS.exists() and STATUS.stat().st_mtime >= _lake_mtime()
    if not fresh:
        run()
    st = json.loads(STATUS.read_text())
    if st["critical"]:
        lines = "\n".join(f"  {f['check']} {f['source']}: {f['message']}" for f in st["failures"][:10])
        raise QAError(f"{st['critical']} critical data-quality failure(s); fix them or rebuild with force=True:\n{lines}"
                      f"\nfull report: {REPORT_DIR / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(CHECKS))
    a = ap.parse_args()
    res = run(a.only)
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(res[res["severity"] != "ok"].to_string(index=False) if (res["severity"] != "ok").any() else "all checks ok")
    print(f"\nreports: {REPORT_DIR}")
    sys.exit(1 if (res["severity"] == "critical").any() else 0)


if __name__ == "__main__":
    main()
