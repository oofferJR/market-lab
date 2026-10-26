"""Earnings dates + earnings press releases + point-in-time fundamentals from SEC EDGAR.
Free, no key. The SEC requires a real contact in the User-Agent:
    export MARKET_LAB_UA="Your Name your@email.com"

    python -m lab.data.edgar_dl                 # config.STOCKS
    python -m lab.data.edgar_dl --tickers NVDA AMD --text   # also save press-release text

Earnings: an 8-K with item 2.02 ("Results of Operations") is the earnings release.
Its acceptance time tells you before-open vs after-close, so the reaction day is exact.
8-K/A amendments are dropped when the original exists for the same period.
Fundamentals: XBRL company facts. Each fact carries `available`, the first NYSE session
on which it could be known before the 09:30 open: from the filing's acceptance
datetime (submissions API, Eastern time) when known, else filed date + 1 session.
10-Q cash-flow items are reported year-to-date only; `quarterly()` de-cumulates them
(Q2 = 6M - Q1, Q3 = 9M - 6M, Q4 = FY - 9M) before building TTM.

Writes merge per symbol: a run with --tickers only replaces those tickers' rows.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, DateOffset, GoodFriday, Holiday, MO,
                                    USLaborDay, USMemorialDay, USPresidentsDay, USThanksgivingDay,
                                    nearest_workday, sunday_to_monday)

from lab import config
from lab.data import http

SEC_RATE = 0.12          # SEC allows ~10 requests/second
FLOW = {  # concept -> short name (duration items: summed to TTM)
    "Revenues": "revenue", "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "SalesRevenueNet": "revenue", "GrossProfit": "gross_profit", "OperatingIncomeLoss": "operating_income",
    "NetIncomeLoss": "net_income", "EarningsPerShareDiluted": "eps_diluted",
    "NetCashProvidedByUsedInOperatingActivities": "cfo",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex", "PaymentsToAcquireProductiveAssets": "capex",
    "ResearchAndDevelopmentExpense": "rnd",
}
NON_ADDITIVE = {"eps_diluted"}   # per-share: never de-cumulated or summed from YTD
STOCK = {  # point-in-time balances
    "Assets": "assets", "Liabilities": "liabilities", "StockholdersEquity": "equity",
    "CashAndCashEquivalentsAtCarryingValue": "cash", "LongTermDebt": "long_term_debt",
    "LongTermDebtNoncurrent": "long_term_debt",
}


# ---------------------------------------------------------------- NYSE session calendar
class _NYSEHolidays(AbstractHolidayCalendar):
    """NYSE full-day closures (dependency-free). Not the federal calendar: Columbus and
    Veterans Day trade; Good Friday doesn't; a Saturday New Year is not observed."""
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),
        Holiday("MLK", month=1, day=1, start_date="1998-01-01", offset=DateOffset(weekday=MO(3))),
        USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_SPECIAL_CLOSURES = ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02",
                     "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]
NYSE_HOLIDAYS = _NYSEHolidays().holidays("1995-01-01", "2040-12-31").union(pd.DatetimeIndex(_SPECIAL_CLOSURES))
_HOL = NYSE_HOLIDAYS.values.astype("datetime64[D]")


def _days(x) -> tuple[np.ndarray, np.ndarray, pd.Index | None]:
    idx = x.index if isinstance(x, pd.Series) else None
    d = pd.to_datetime(pd.Series(x).reset_index(drop=True))
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    ok = d.notna().to_numpy()
    return d.dt.normalize().to_numpy().astype("datetime64[D]"), ok, idx


def _wrap(out, ok, idx):
    res = pd.Series(pd.NaT, index=range(len(ok)), dtype="datetime64[ns]")
    if ok.any():
        res[ok] = pd.to_datetime(out[ok]).astype("datetime64[ns]")
    if idx is not None:
        res.index = idx
    return res


def next_session(x) -> pd.Series:
    """First NYSE session strictly AFTER each date (Fri -> Mon, Wed before July 4 Thu -> Fri)."""
    d, ok, idx = _days(x)
    out = np.full(len(d), np.datetime64("NaT", "D"), dtype="datetime64[D]")
    if ok.any():
        prev = np.busday_offset(d[ok], 0, roll="backward", holidays=_HOL)
        out[ok] = np.busday_offset(prev, 1, roll="forward", holidays=_HOL)
    return _wrap(out, ok, idx)


def session_on_or_after(x) -> pd.Series:
    d, ok, idx = _days(x)
    out = np.full(len(d), np.datetime64("NaT", "D"), dtype="datetime64[D]")
    if ok.any():
        out[ok] = np.busday_offset(d[ok], 0, roll="forward", holidays=_HOL)
    return _wrap(out, ok, idx)


def available_from_ts(ts) -> pd.Series:
    """Eastern-time timestamp -> first session whose 09:30 open comes after it."""
    t = pd.to_datetime(pd.Series(ts))
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(config.TZ).dt.tz_localize(None)
    day = t.dt.normalize()
    before_open = (t.dt.hour * 60 + t.dt.minute) < 9 * 60 + 30
    is_sess = session_on_or_after(day) == day
    return day.where(before_open & is_sess, next_session(day)).astype("datetime64[ns]")


def available_from_date(d) -> pd.Series:
    """Date-only publication stamp (time unknown): conservatively the next session."""
    return next_session(d)


# ---------------------------------------------------------------- SEC access
def require_ua():
    ua = os.environ.get("MARKET_LAB_UA", "")
    if "@" not in ua:
        raise SystemExit("set MARKET_LAB_UA='Name email' (SEC requires a contact)")
    http.UA = ua      # http.UA is read at import; make sure the live value is used


def _json(url):
    require_ua()
    return json.loads(http.get(url, min_interval=SEC_RATE, headers={"Accept-Encoding": "gzip"}))


def cik_map() -> dict[str, int]:
    require_ua()
    data = json.loads(http.get("https://www.sec.gov/files/company_tickers.json",
                               cache=config.RAW / "sec" / "company_tickers.json", max_age_days=7))
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


def filings(cik: int) -> pd.DataFrame:
    sub = _json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):
        frames.append(pd.DataFrame(_json(f"https://data.sec.gov/submissions/{f['name']}")))
    return pd.concat(frames, ignore_index=True)


def _acceptance(f: pd.DataFrame) -> pd.Series:
    """EDGAR acceptanceDateTime is Eastern wall-clock time despite the trailing Z."""
    return pd.to_datetime(f["acceptanceDateTime"].astype(str).str.slice(0, 19), errors="coerce")


def acceptance_map(f: pd.DataFrame) -> dict[str, pd.Timestamp]:
    acc = _acceptance(f)
    return dict(zip(f["accessionNumber"], acc))


def earnings(ticker: str, cik: int, with_text=False, f: pd.DataFrame | None = None,
             have_text: dict | None = None) -> pd.DataFrame:
    f = filings(cik) if f is None else f
    items = f["items"].fillna("").astype(str).str.split(",").map(lambda xs: {x.strip() for x in xs})
    e = f[f["form"].isin(["8-K", "8-K/A"]) & items.map(lambda s: "2.02" in s)].copy()
    if e.empty:
        return pd.DataFrame()
    acc = _acceptance(e)
    e["period"] = pd.to_datetime(e["reportDate"], errors="coerce").fillna(
        pd.to_datetime(e["filingDate"], errors="coerce"))
    # 8-K/A restates an earlier release: drop it if an original exists for (about) the same period
    orig = e.loc[e["form"] == "8-K", "period"].dropna().to_numpy()
    if len(orig):
        near = e["period"].map(lambda p: pd.notna(p) and (np.abs(orig - np.datetime64(p)) <= np.timedelta64(3, "D")).any())
        e = e[(e["form"] == "8-K") | ~near]
    acc = acc.loc[e.index]
    e = e.assign(_acc=acc).sort_values("_acc").drop_duplicates("period", keep="first")
    acc = e["_acc"]
    mins = acc.dt.hour * 60 + acc.dt.minute
    e["session"] = pd.cut(mins, [-1, 9 * 60 + 29, 15 * 60 + 59, 24 * 60],
                          labels=["before_open", "intraday", "after_close"]).astype(str)
    e["ts"] = acc.dt.tz_localize(config.TZ, ambiguous="NaT", nonexistent="shift_forward")
    e["date"] = acc.dt.normalize()
    is_sess = session_on_or_after(e["date"]) == e["date"]
    # reaction day: same session if released before the close on a trading day, else next session
    e["reaction_date"] = session_on_or_after(e["date"]).where(
        (e["session"] != "after_close") & is_sess, next_session(e["date"]))
    e["available"] = available_from_ts(acc)       # known before the open of this session
    e["symbol"], e["cik"] = ticker, cik
    keep = ["symbol", "cik", "date", "ts", "session", "reaction_date", "available", "accessionNumber", "form"]
    if with_text:
        have_text = have_text or {}
        e["text"] = [have_text.get(a) or press_release(cik, a) for a in e["accessionNumber"]]
        keep.append("text")
    return e[keep].reset_index(drop=True)


def press_release(cik: int, accession: str, max_chars=30000) -> str | None:
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
    try:
        idx = _json(f"{base}/index.json")["directory"]["item"]
        names = [i["name"] for i in idx]
        ex = [n for n in names if re.search(r"ex-?99", n, re.I) and n.lower().endswith((".htm", ".html", ".txt"))]
        if not ex:
            return None
        raw = http.get(f"{base}/{ex[0]}", min_interval=SEC_RATE).decode("utf-8", "ignore")
    except Exception:
        return None
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", txt))
    return re.sub(r"\s+", " ", txt).strip()[:max_chars]


def facts(ticker: str, cik: int, accept: dict | None = None, cf: dict | None = None) -> pd.DataFrame:
    if cf is None:
        try:
            cf = _json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        except SystemExit:
            raise
        except Exception as e:
            print(f"  {ticker} facts: {e}")
            return pd.DataFrame()
    rows = []
    g = cf.get("facts", {})
    for concept, name in {**FLOW, **STOCK}.items():
        node = g.get("us-gaap", {}).get(concept)
        if not node:
            continue
        for unit, obs in node["units"].items():
            for o in obs:
                if o.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                    continue
                rows.append({"symbol": ticker, "metric": name, "concept": concept, "unit": unit,
                             "start": o.get("start"), "end": o["end"], "value": o["val"], "accn": o.get("accn"),
                             "filed": o["filed"], "form": o["form"], "fy": o.get("fy"), "fp": o.get("fp")})
    sh = g.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
    for o in sh:
        rows.append({"symbol": ticker, "metric": "shares_out", "concept": "dei:Shares", "unit": "shares",
                     "start": None, "end": o["end"], "value": o["val"], "accn": o.get("accn"), "filed": o["filed"],
                     "form": o.get("form"), "fy": o.get("fy"), "fp": o.get("fp")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ["start", "end", "filed"]:
        df[c] = pd.to_datetime(df[c])
    df["value"] = df["value"].astype(float)
    df["fy"] = pd.to_numeric(df["fy"], errors="coerce").astype("Int64")
    df["available"] = available_from_date(df["filed"])
    if accept:
        ts = df["accn"].map(accept)
        known = ts.notna()
        if known.any():
            df.loc[known, "available"] = available_from_ts(ts[known]).to_numpy()
    df["cik"] = cik
    return df


# ---------------------------------------------------------------- quarterly de-cumulation
_SPAN = {1: (80, 100), 2: (170, 200), 3: (260, 290), 4: (350, 380)}   # quarters covered by a YTD fact


def _n_quarters(days: int) -> int | None:
    for k, (lo, hi) in _SPAN.items():
        if lo <= days <= hi:
            return k
    return None


def _quarters_one(g: pd.DataFrame, additive: bool) -> pd.DataFrame:
    """g: one symbol+metric, duration facts. Returns discrete fiscal quarters."""
    g = g.sort_values(["filed", "available"]).copy()
    g["days"] = (g["end"] - g["start"]).dt.days
    g["nq"] = g["days"].map(_n_quarters)
    g = g[g["nq"].notna()]
    # fiscal-year label per fact from the XBRL frames: fy of a filing whose own fp matches the
    # fact's position (a 6M YTD fact filed in its Q2 10-Q); comparatives in later filings carry a later fy
    fpmap = {1: "Q1", 2: "Q2", 3: "Q3", 4: "FY"}
    own = g[g["fp"] == g["nq"].map(fpmap)]
    fy_of = own.groupby(["start", "end"])["fy"].first()
    first = g.drop_duplicates(["start", "end"], keep="first")      # first filing = what was known
    cand = []
    # (a) direct 3-month facts
    for r in first[first["nq"] == 1].itertuples():
        cand.append({"start": r.start, "end": r.end, "value": r.value, "filed": r.filed,
                     "available": r.available, "accn": r.accn, "source": "3m"})
    # (b) YTD chains share the fiscal-year start: Qk = YTD(k) - YTD(k-1)
    if additive:
        for _, ch in first.groupby("start"):
            ch = ch.sort_values("end")
            byq = {int(r.nq): r for r in ch.itertuples()}
            for k in (2, 3, 4):
                cur, prev = byq.get(k), byq.get(k - 1)
                if cur is None or prev is None or not (80 <= (cur.end - prev.end).days <= 100):
                    continue
                cand.append({"start": prev.end + pd.Timedelta(days=1), "end": cur.end, "value": cur.value - prev.value,
                             "filed": max(cur.filed, prev.filed), "available": max(cur.available, prev.available),
                             "accn": cur.accn, "source": "ytd_diff"})
    if not cand:
        return pd.DataFrame()
    c = pd.DataFrame(cand)
    c["_pri"] = (c["source"] != "3m").astype(int)
    q = c.sort_values(["end", "available", "_pri"]).drop_duplicates("end", keep="first")   # earliest-known wins
    # (c) fallback Q4 = FY - (Q1+Q2+Q3) when the 9M YTD fact is missing
    if additive:
        for r in first[first["nq"] == 4].itertuples():
            if (q["end"] == r.end).any():
                continue
            inside = q[(q["end"] > r.start) & (q["end"] < r.end)]
            if len(inside) == 3:
                q = pd.concat([q, pd.DataFrame([{"start": inside["end"].max() + pd.Timedelta(days=1), "end": r.end,
                                                 "value": r.value - inside["value"].sum(), "filed": max(r.filed, inside["filed"].max()),
                                                 "available": max(r.available, inside["available"].max()),
                                                 "accn": r.accn, "source": "fy_minus_3q"}])], ignore_index=True)
    q = q.sort_values("end").reset_index(drop=True).drop(columns="_pri", errors="ignore")
    # fiscal year / period: anchor = latest YTD-chain start on or before the quarter's start
    starts = np.sort(g.loc[g["nq"] > 1, "start"].unique()) if (g["nq"] > 1).any() else np.array([], dtype="datetime64[ns]")
    fys, fps = [], []
    for r in q.itertuples():
        anchor = starts[starts <= np.datetime64(r.start + pd.Timedelta(days=5))]
        if len(anchor):
            a = pd.Timestamp(anchor[-1])
            k = int(round((r.end - a).days / 91.3))
            k = min(max(k, 1), 4)
            fy = next((fy_of[(a, e)] for (s, e) in fy_of.index if s == a and pd.notna(fy_of[(s, e)])), None)
            fys.append(fy if fy is not None else (a + pd.Timedelta(days=364)).year)
            fps.append(f"Q{k}")
        else:
            fys.append(pd.NA); fps.append(None)
    q["fy"], q["fp"] = pd.array(fys, dtype="Int64"), fps
    # TTM only across 4 contiguous quarters
    if additive:
        span = (q["end"] - q["end"].shift(3)).dt.days
        q["ttm"] = q["value"].rolling(4).sum().where(span.between(250, 300))
    else:
        q["ttm"] = np.nan
    # one conservative `available` covering both value and ttm
    av = q["available"].astype("int64")
    q["available"] = pd.to_datetime(av.rolling(4, min_periods=1).max().astype("int64")) if additive else q["available"]
    return q


def quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Flow items -> one value per fiscal quarter, first filing only (restatements later
    don't rewrite what was known at the time). YTD-only items (cash flow) are de-cumulated."""
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    if "available" not in df:
        df["available"] = available_from_date(df["filed"])
    if "accn" not in df:
        df["accn"] = None
    flows = df[df["metric"].isin(set(FLOW.values())) & df["start"].notna()]
    out = []
    for (sym, m), g in flows.groupby(["symbol", "metric"]):
        q = _quarters_one(g, m not in NON_ADDITIVE)
        if q.empty:
            continue
        q["symbol"], q["metric"] = sym, m
        out.append(q)
    if not out:
        return pd.DataFrame()
    cols = ["symbol", "metric", "fy", "fp", "start", "end", "value", "ttm", "filed", "available", "accn", "source"]
    return pd.concat(out, ignore_index=True)[cols]


# ---------------------------------------------------------------- writers
def _replace_symbols(path, new: pd.DataFrame, symbols, keys, sort=None) -> pd.DataFrame:
    """Merge: rows of re-fetched `symbols` are replaced by `new` (EDGAR returns each
    company's full history), every other symbol's rows are kept. Re-runs are idempotent."""
    old = pd.read_parquet(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()
    if len(old):
        old = old[~old["symbol"].isin(set(symbols))]
        for c in new.columns.intersection(old.columns):
            if pd.api.types.is_datetime64_any_dtype(new[c]) and pd.api.types.is_datetime64_any_dtype(old[c]):
                tz_new, tz_old = getattr(new[c].dt, "tz", None), getattr(old[c].dt, "tz", None)
                if tz_new is not None and tz_old is None:
                    old[c] = old[c].dt.tz_localize(tz_new, ambiguous="NaT", nonexistent="shift_forward")
                elif tz_new is None and tz_old is not None:
                    old[c] = old[c].dt.tz_convert(config.TZ).dt.tz_localize(None)
    frames = [x for x in (old, new) if len(x)]
    out = pd.concat(frames, ignore_index=True) if frames else new
    out = out.drop_duplicates(subset=[k for k in keys if k in out.columns], keep="last")
    if sort:
        out = out.sort_values([s for s in sort if s in out.columns])
    out = out.reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def calendar_rows(E: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"date": E["reaction_date"], "time": E["session"], "type": "earnings",
                         "name": E["symbol"] + " earnings (" + E["session"] + ")",
                         "symbol": E["symbol"], "source": "EDGAR"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=config.STOCKS)
    ap.add_argument("--text", action="store_true", help="also download earnings press-release text")
    a = ap.parse_args()
    require_ua()
    cmap = cik_map()
    ep, fp_, qp = (config.FUNDAMENTALS / n for n in ("earnings.parquet", "facts.parquet", "quarterly.parquet"))
    have_text = {}
    if a.text and ep.exists():
        old = pd.read_parquet(ep)
        if "text" in old:
            have_text = dict(old.dropna(subset=["text"])[["accessionNumber", "text"]].itertuples(index=False))
    ern, fac, ok = [], [], []
    for t in a.tickers:
        cik = cmap.get(t.upper().replace(".", "-"))
        if cik is None:
            print(f"{t}: no CIK (ETF or foreign filer?)")
            continue
        try:
            fl = filings(cik)
            e = earnings(t, cik, a.text, f=fl, have_text=have_text)
            f = facts(t, cik, accept=acceptance_map(fl))
        except SystemExit:
            raise
        except Exception as ex:
            print(f"{t}: {ex}")
            continue
        ok.append(t)
        ern.append(e); fac.append(f)
        print(f"{t}: {len(e)} earnings releases, {len(f):,} facts")
    if not ok:
        return
    E = pd.concat([x for x in ern if len(x)], ignore_index=True) if any(len(x) for x in ern) else pd.DataFrame()
    F = pd.concat([x for x in fac if len(x)], ignore_index=True) if any(len(x) for x in fac) else pd.DataFrame()
    if len(E):
        E_all = _replace_symbols(ep, E, E["symbol"].unique(), ["symbol", "accessionNumber"], ["symbol", "date"])
        from lab.data import fred_dl       # calendar/events.parquet is shared with fred_dl
        fred_dl.upsert_calendar(calendar_rows(E_all), replace_sources=["EDGAR"])
    if len(F):
        syms = F["symbol"].unique()
        _replace_symbols(fp_, F, syms, ["symbol", "metric", "concept", "unit", "start", "end", "accn"], ["symbol", "metric", "end"])
        _replace_symbols(qp, quarterly(F), syms, ["symbol", "metric", "end"], ["symbol", "metric", "end"])


if __name__ == "__main__":
    main()
