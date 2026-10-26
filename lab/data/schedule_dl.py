"""Official forward release schedules with exact ET times, written into the shared calendar
(calendar/events.parquet via lab.data.fred_dl.upsert_calendar). Free, no keys.

    python -m lab.data.schedule_dl                 # all sources
    python -m lab.data.schedule_dl --sources bea census cftc

Sources (source tag -> page; verified live 2026-10-25 unless noted):
  BLS      bls.gov/schedule/news_release/bls.ics (iCalendar). bls.gov answers 403 to generic
           user agents: set MARKET_LAB_UA="Your Name you@example.com" (BLS asks for a contact).
           NOT verified live (403 from this machine); the parser follows RFC 5545 as BLS publishes it.
  BEA      bea.gov/news/schedule (HTML table: date, "8:30 AM", release title)
  Census   census.gov/economic-indicators/calendar-listview.html (next year in the autumn) plus
           calendar-listview-<current year>.html (sort keys YYYYMMDDHHMM)
  Treasury treasurydirect.gov/TA_WS/securities/upcoming?format=json (announced auctions; the
           competitive close time, else bills 11:30 / coupons 13:00 ET)
  CFTC     cftc.gov COT release schedule page (Fridays 15:30 ET, holiday shifts marked *)
  Fed      federalreserve.gov/monetarypolicy/fomccalendars.htm: FOMC decision days (14:00 ET,
           sep=True marked *) and minutes release dates (14:00 ET; future minutes are projected
           at decision + 21 days and named "(projected)")

Rows: date, time ("08:30"), type, name, symbol (Treasury CUSIP), source. Types reuse the
calendar's names where they exist (jobs, cpi, ppi, gdp, pce, retail_sales, fomc) plus jolts, eci,
trade, housing_starts, new_home_sales, durable_goods, treasury_auction, cot_release,
fomc_minutes...; anything unmapped is type 'release' with the official title in `name`.
NOTE: FRED's calendar (fred_dl, needs a key) lists some of the same releases under source FRED;
dedupe on (date, type) when counting events.
Each run keeps this source's past rows and replaces its future rows (so rescheduled dates move).
"""
from __future__ import annotations

import argparse
import html as htmlmod
import json
import re

import pandas as pd

from lab import config
from lab.data import fred_dl, http

SOURCES = ["bls", "bea", "census", "treasury", "cftc", "fed"]
URLS = {
    "bls": "https://www.bls.gov/schedule/news_release/bls.ics",
    "bea": "https://www.bea.gov/news/schedule",
    "census": "https://www.census.gov/economic-indicators/calendar-listview.html",
    "treasury": "https://www.treasurydirect.gov/TA_WS/securities/upcoming",
    "cftc": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm",
    "fed": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
}
TAG = {"bls": "BLS", "bea": "BEA", "census": "Census", "treasury": "Treasury", "cftc": "CFTC", "fed": "Fed"}
COLS = ["date", "time", "type", "name", "symbol", "source"]
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
TYPE_RULES = [  # (regex on the official title, type); first match wins
    (r"employment situation", "jobs"), (r"^consumer price index|^cpi\b", "cpi"), (r"producer price index", "ppi"),
    (r"job openings and labor turnover", "jolts"), (r"employment cost index", "eci"),
    (r"real earnings", "real_earnings"), (r"productivity and costs", "productivity"),
    (r"import and export price", "import_prices"), (r"^gdp|gross domestic product", "gdp"),
    (r"personal income and outlays", "pce"), (r"international trade in goods and services", "trade"),
    (r"advance monthly sales for retail", "retail_sales"), (r"new residential construction", "housing_starts"),
    (r"new residential sales", "new_home_sales"), (r"durable goods", "durable_goods"),
    (r"construction spending", "construction"), (r"advance economic indicators", "advance_indicators"),
    (r"manufacturers' shipments|manufacturers’ shipments", "factory_orders"),
    (r"wholesale trade", "wholesale"), (r"business formation", "business_formation"),
]


def classify(name: str) -> str:
    n = name.lower().strip()
    for pat, t in TYPE_RULES:
        if re.search(pat, n):
            return t
    return "release"


def hhmm(s: str) -> str | None:
    m = re.search(r"(\d{1,2}):(\d{2})\s*([AaPp])\.?\s*[Mm]", s or "")
    if not m:
        return None
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    return f"{h:02d}:{m.group(2)}"


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _frame(rows: list[dict], source: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "time", "type", "name", "symbol"])
    df["source"] = TAG[source]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.drop_duplicates(["date", "time", "type", "name", "symbol"])[COLS]


# ---------------------------------------------------------------- parsers
def parse_bls_ics(raw: bytes) -> pd.DataFrame:
    txt = raw.decode("utf-8", "replace").replace("\r\n ", "").replace("\n ", "")   # unfold lines
    rows = []
    for ev in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", txt, re.S):
        m = re.search(r"^DTSTART[^:\n]*:(\d{8})(?:T(\d{2})(\d{2}))?", ev, re.M)
        s = re.search(r"^SUMMARY[^:\n]*:(.*)$", ev, re.M)
        if not (m and s):
            continue
        name = s.group(1).strip().replace("\\,", ",").replace("\\;", ";")
        t = f"{m.group(2)}:{m.group(3)}" if m.group(2) else "08:30"
        if re.search(r"DTSTART[^:\n]*:\d{8}T\d{6}Z", ev):          # UTC -> ET
            ts = pd.Timestamp(m.group(1) + m.group(2) + m.group(3), tz="UTC").tz_convert(config.TZ)
            d, t = ts.tz_localize(None).normalize(), ts.strftime("%H:%M")
        else:
            d = pd.Timestamp(m.group(1))
        rows.append({"date": d, "time": t, "type": classify(name), "name": name, "symbol": None})
    return _frame(rows, "bls")


def parse_bea(raw: bytes) -> pd.DataFrame:
    h = raw.decode("utf-8", "replace")
    rows = []
    for tbl in re.findall(r"<table.*?</table>", h, re.S):
        y = re.search(r"Year\s+(\d{4})", tbl)
        if not y:
            continue
        year = int(y.group(1))
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, re.S):
            d = re.search(r'class="release-date">\s*([A-Za-z]+)\s+(\d{1,2})', tr)
            t = re.search(r"<small[^>]*>(.*?)</small>", tr, re.S)
            n = re.search(r'class="release-title[^"]*"[^>]*>(.*?)</td>', tr, re.S)
            if not (d and n) or d.group(1).lower() not in MONTHS:
                continue
            name = _clean(n.group(1))
            rows.append({"date": pd.Timestamp(year, MONTHS[d.group(1).lower()], int(d.group(2))),
                         "time": hhmm(t.group(1)) if t else None, "type": classify(name), "name": name, "symbol": None})
    df = _frame(rows, "bea")
    df["time"] = df["time"].fillna("08:30")
    return df


def parse_census(raw: bytes) -> pd.DataFrame:
    h = raw.decode("utf-8", "replace")
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", h, re.S):
        k = re.search(r'sorttable_customkey="(\d{12})"', tr)
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if not k or not tds:
            continue
        name = _clean(tds[0])
        key = k.group(1)
        rows.append({"date": pd.Timestamp(key[:8]), "time": f"{key[8:10]}:{key[10:12]}", "type": classify(name),
                     "name": name, "symbol": None})
    return _frame(rows, "census")


def parse_treasury(raw: bytes) -> pd.DataFrame:
    rows = []
    for r in json.loads(raw):
        d = r.get("competitiveAuctionCloseDate") or r.get("auctionDate")
        if not d:
            continue
        stype, term = r.get("securityType", ""), r.get("securityTerm", "")
        t = hhmm(r.get("competitiveAuctionCloseTime") or "")
        if t is None:
            t = "11:30" if stype in ("Bill", "CMB") or "FRN" in (r.get("type") or "") else "13:00"
        tips = " TIPS" if (r.get("inflationIndexSecurity") == "Yes" or r.get("type") == "TIPS") else ""
        rows.append({"date": pd.Timestamp(d[:10]), "time": t, "type": "treasury_auction",
                     "name": f"{term} {stype}{tips} auction".strip(), "symbol": r.get("cusip")})
    return _frame(rows, "treasury")


def parse_cftc(raw: bytes) -> pd.DataFrame:
    txt = _clean(raw.decode("utf-8", "replace"))
    rows = []
    for m in re.finditer(r"(\d{4}) Release Schedule Month Dates(.*?)(?:\*Delayed|\d{4} Release Schedule|$)", txt):
        year, body = int(m.group(1)), m.group(2)
        for mm in re.finditer(r"(January|February|March|April|May|June|July|August|September|October|November|December)"
                              r"((?:\s+\d{1,2}\*?)+)", body):
            for dd in re.findall(r"\d{1,2}\*?", mm.group(2)):
                day = int(dd.rstrip("*"))
                name = "Commitments of Traders release" + (" (holiday-delayed)" if dd.endswith("*") else "")
                rows.append({"date": pd.Timestamp(year, MONTHS[mm.group(1).lower()], day), "time": "15:30",
                             "type": "cot_release", "name": name, "symbol": None})
    return _frame(rows, "cftc")


def parse_fomc(raw: bytes) -> pd.DataFrame:
    h = raw.decode("utf-8", "replace")
    rows = []
    for part in re.split(r"(?=<h4[^>]*>\s*<a[^>]*>\s*\d{4} FOMC Meetings)", h)[1:]:
        year = int(re.search(r"(\d{4}) FOMC Meetings", part).group(1))
        for blk in re.split(r'(?=<div class="[^"]*fomc-meeting(?:--shaded)? row)|(?=<div class="row fomc-meeting)', part)[1:]:
            mon = re.search(r"fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>", blk)
            day = re.search(r"fomc-meeting__date[^>]*>([^<]+)<", blk)
            if not (mon and day):
                continue
            mtxt, dtxt = mon.group(1).strip(), day.group(1).strip()
            if "notation" in dtxt.lower() or "unscheduled" in dtxt.lower():
                continue                               # notation votes / unscheduled calls: in fed_text
            sep = "*" in dtxt
            last_mon = mtxt.split("/")[-1].strip().lower()
            days = re.findall(r"\d{1,2}", dtxt)
            if not days or last_mon not in MONTHS:
                continue
            dec = pd.Timestamp(year, MONTHS[last_mon], int(days[-1]))
            rows.append({"date": dec, "time": "14:00", "type": "fomc",
                         "name": "FOMC statement" + (" + SEP" if sep else ""), "symbol": None})
            rel = re.search(r"Released\s+([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", blk)
            if rel and rel.group(1).lower() in MONTHS:
                md = pd.Timestamp(int(rel.group(3)), MONTHS[rel.group(1).lower()], int(rel.group(2)))
                rows.append({"date": md, "time": "14:00", "type": "fomc_minutes",
                             "name": f"FOMC minutes ({dec:%Y-%m-%d} meeting)", "symbol": None})
            elif dec >= pd.Timestamp.today().normalize() - pd.Timedelta(days=21):
                rows.append({"date": dec + pd.Timedelta(days=21), "time": "14:00", "type": "fomc_minutes",
                             "name": f"FOMC minutes ({dec:%Y-%m-%d} meeting) (projected)", "symbol": None})
    return _frame(rows, "fed")


PARSERS = {"bls": parse_bls_ics, "bea": parse_bea, "census": parse_census, "treasury": parse_treasury,
           "cftc": parse_cftc, "fed": parse_fomc}


def fetch(source: str) -> pd.DataFrame:
    params = {"format": "json"} if source == "treasury" else None
    raw = http.get(URLS[source], params=params, min_interval=1.0, retries=2,
                   cache=config.RAW / "schedules" / f"{source}.raw", max_age_days=0.5)
    df = PARSERS[source](raw)
    if source == "census":
        # the main list view switches to NEXT year's calendar in the autumn; the current year
        # lives on calendar-listview-<YYYY>.html
        y = pd.Timestamp.today().year
        try:
            cur = http.get(URLS[source].replace(".html", f"-{y}.html"), min_interval=1.0, retries=2, ok404=True,
                           cache=config.RAW / "schedules" / f"census_{y}.raw", max_age_days=0.5)
        except Exception as e:
            print(f"  census {y} page: {e}")
            cur = None
        if cur:
            df = pd.concat([parse_census(cur), df], ignore_index=True).drop_duplicates(
                ["date", "time", "type", "name", "symbol"])
    return df


def write(df: pd.DataFrame, source: str, today=None) -> pd.DataFrame:
    """Keep this source's stored past rows, replace its rows from today on, write via fred_dl."""
    tag = TAG[source]
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    p = config.CALENDAR / "events.parquet"
    keep = pd.DataFrame(columns=COLS)
    if p.exists():
        old = pd.read_parquet(p)
        keep = old[(old["source"] == tag) & (pd.to_datetime(old["date"]) < today)][COLS]
        keep = keep[~keep.set_index(["date", "time", "type", "name"]).index.isin(
            df.set_index(["date", "time", "type", "name"]).index)]
    merged = pd.concat([keep, df], ignore_index=True)
    fred_dl.upsert_calendar(merged, replace_sources=[tag])
    return merged


def update(sources=None, today=None) -> dict:
    out, errors = {}, {}
    for s in sources or SOURCES:
        try:
            df = fetch(s)
        except Exception as e:
            msg = str(e)
            if "403" in msg and s == "bls":
                msg += " (bls.gov blocks generic user agents: set MARKET_LAB_UA='Name email')"
            print(f"  schedule {s}: {msg}")
            errors[s] = msg
            continue
        if df.empty:
            print(f"  schedule {s}: page parsed to 0 rows (layout changed?)")
            errors[s] = "0 rows"
            continue
        write(df, s, today)
        out[s] = len(df)
        print(f"  schedule {s}: {len(df)} rows {df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d}")
    if not out:
        raise RuntimeError(f"schedules: every source failed {errors}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", choices=SOURCES, default=None)
    a = ap.parse_args()
    update(a.sources)


if __name__ == "__main__":
    main()
