"""Research and central-bank publications: arXiv quant finance (full history) plus Fed,
NY Fed, ECB, NBER and BIS feeds (recent items only; run this weekly as a scheduled job
and the archive builds up). Free, no keys.

    python -m lab.data.research_dl                 # arXiv q-fin + all feeds
    python -m lab.data.research_dl --arxiv-max 500 # quicker

Every row carries `available` (first NY session date the item could be known before the
09:30 ET open) and `date_source`, which says where the date came from:
  published  RSS pubDate / Atom published (true publication time)
  dc:date    RSS 1.0 dc:date (BIS; date-only, so available = next business day)
  updated    Atom `updated` only (no published date) -> `date_flag` True: the item may
             have been public earlier, the date is a conservative upper bound
  fetched    the feed gives no date at all (NBER): first time we saw it -> `date_flag` True
  arxiv      arXiv v1 submission time; available after the next 20:00 ET announcement
Rows are merged on url; a re-run never moves an item's date later than first seen.

Sell-side bank research (Goldman, JPM, Morgan Stanley desks) is licensed to clients
and isn't legally scrapeable; their public "insights" pages can be added to FEEDS.
"""
from __future__ import annotations

import argparse
import re
import warnings
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from lab import config
from lab.data import http, store

ARXIV_CATS = ["q-fin.TR", "q-fin.ST", "q-fin.PM", "q-fin.MF", "q-fin.CP", "q-fin.RM", "q-fin.GN", "q-fin.PR"]
FEEDS = {
    "Fed press releases": "https://www.federalreserve.gov/feeds/press_all.xml",
    "Fed speeches": "https://www.federalreserve.gov/feeds/speeches.xml",
    "Fed FEDS working papers": "https://www.federalreserve.gov/feeds/feds.xml",
    "Fed IFDP papers": "https://www.federalreserve.gov/feeds/ifdp.xml",
    "NY Fed Liberty Street": "https://libertystreeteconomics.newyorkfed.org/feed/",
    "ECB press": "https://www.ecb.europa.eu/rss/press.html",
    # www.nber.org/rss/new.xml 301-redirects here (checked 2026-10); items carry no date
    "NBER new papers": "https://back.nber.org/rss/new.xml",
    # BIS retired doclist/all_pubs.rss (404 since 2026); current feeds listed on bis.org/rss
    "BIS working papers": "https://www.bis.org/doclist/wppubls.rss",
    "BIS bulletins": "https://www.bis.org/doclist/bisbulletins.rss",
    "BIS press releases": "https://www.bis.org/doclist/all_pressrels.rss",
    "BIS management speeches": "https://www.bis.org/doclist/mgmtspeeches.rss",
}
ATOM = "{http://www.w3.org/2005/Atom}"
RSS1 = "{http://purl.org/rss/1.0/}"
DC = "{http://purl.org/dc/elements/1.1/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"

BDAY = pd.offsets.BDay()
OPEN = pd.Timedelta(hours=9, minutes=30)


# ---------------------------------------------------------------- availability helpers
# (shared by attention_dl / openalex_dl / biotech_dl)

def available_from_ts(ts) -> pd.Series:
    """Timestamp known at `ts` -> first NY session date usable before the 09:30 open:
    the NY date itself if it is a weekday and ts < 09:30 ET, else the next business day."""
    ts = pd.Series(ts)
    ny = pd.to_datetime(ts, utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None)
    d = ny.dt.normalize()
    same = ((ny - d) < OPEN) & (d.dt.day_of_week < 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nxt = d + BDAY
    return d.where(same, nxt).astype("datetime64[ns]")


def available_from_date(d, lag_bdays: int = 1) -> pd.Series:
    """Date-only values (time of day unknown): assume published during the session, so the
    first usable open is `lag_bdays` business days later."""
    d = pd.to_datetime(pd.Series(d)).dt.normalize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (d + pd.offsets.BDay(lag_bdays)).astype("datetime64[ns]")


def keep_first_seen(path, df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Drop rows of `df` whose `key` is already stored with an equal or earlier `available`,
    so re-runs never push an item's date later than when it was first seen (matters for
    undated feeds where the date is the fetch time)."""
    path = Path(path)
    if df.empty or not path.exists() or path.stat().st_size == 0:
        return df
    old = pd.read_parquet(path)
    if key not in old or "available" not in old:
        return df
    old = old.dropna(subset=["available"]).sort_values("available").drop_duplicates(key)
    prev = df[key].map(old.set_index(key)["available"])
    newer = prev.notna() & (pd.to_datetime(prev) <= df["available"])
    return df[~newer.fillna(False).astype(bool)]


def _clean(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


def _parse_when(s: str):
    """-> (utc Timestamp | None, date_only bool)."""
    s = (s or "").strip()
    if not s:
        return None, False
    try:
        t = pd.Timestamp(parsedate_to_datetime(s))               # RFC 822 (RSS pubDate)
    except Exception:
        try:
            t = pd.Timestamp(s)
        except Exception:
            return None, False
    date_only = len(s) <= 10 or bool(re.search(r"T00:00:00(\.0+)?(Z|\+00:00)?$", s))
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC"), date_only


def _items(root):
    return root.findall(".//item") or root.findall(f".//{RSS1}item") or root.findall(f".//{ATOM}entry")


def _text(it, *tags):
    for t in tags:
        v = it.findtext(t)
        if v and v.strip():
            return v.strip()
    return ""


def parse_feed(name: str, raw: bytes, fetched_at: pd.Timestamp) -> list[dict]:
    root = ET.fromstring(raw)
    rows = []
    for it in _items(root):
        when, src = _text(it, "pubDate", f"{ATOM}published"), "published"
        if not when:
            when, src = _text(it, f"{DC}date"), "dc:date"
        if not when:
            when, src = _text(it, f"{ATOM}updated"), "updated"
        ts, date_only = _parse_when(when)
        if ts is None:
            ts, date_only, src = fetched_at, False, "fetched"
        link = _text(it, "link", f"{RSS1}link")
        if not link and it.find(f"{ATOM}link") is not None:
            link = it.find(f"{ATOM}link").get("href", "")
        link = link or it.get(f"{RDF}about", "")
        authors = ", ".join(a.text.strip() for a in it.findall(f"{DC}creator") if a.text and a.text.strip())
        title = _clean(_text(it, "title", f"{RSS1}title", f"{ATOM}title"))
        if not authors and " -- by " in title:                  # NBER: "Title -- by A, B"
            title, authors = title.rsplit(" -- by ", 1)
        rows.append({"source": name, "ts_utc": ts, "date_only": date_only, "date_source": src,
                     "title": title,
                     "summary": _clean(_text(it, "description", f"{RSS1}description", f"{ATOM}summary"))[:4000],
                     "authors": authors, "url": link.strip()})
    return rows


def feeds(fetched_at: pd.Timestamp | None = None) -> list[dict]:
    fetched_at = fetched_at or pd.Timestamp.now(tz="UTC")
    rows = []
    for name, url in FEEDS.items():
        try:
            r = parse_feed(name, http.get(url, timeout=60), fetched_at)
        except Exception as e:
            print(f"  {name}: {str(e)[:120]}")
            continue
        rows += r
        print(f"  {name}: {len(r)} items")
    return rows


def arxiv(max_per_cat=2000, page=200) -> list[dict]:
    rows = []
    for cat in ARXIV_CATS:
        for start in range(0, max_per_cat, page):
            raw = http.get("https://export.arxiv.org/api/query", min_interval=3.1, timeout=90, params={
                "search_query": f"cat:{cat}", "start": start, "max_results": page,
                "sortBy": "submittedDate", "sortOrder": "descending"})
            rows_cat = parse_arxiv(raw, cat)
            if not rows_cat:
                break
            rows += rows_cat
        print(f"  {cat}: {sum(r['source'].endswith(cat) for r in rows)} papers")
    return rows


def parse_arxiv(raw: bytes, cat: str) -> list[dict]:
    out = []
    for e in ET.fromstring(raw).findall(f"{ATOM}entry"):
        ts, _ = _parse_when(e.findtext(f"{ATOM}published", ""))
        out.append({"source": f"arXiv {cat}", "ts_utc": ts, "date_only": False, "date_source": "arxiv",
                    "title": _clean(e.findtext(f"{ATOM}title")),
                    "summary": _clean(e.findtext(f"{ATOM}summary"))[:4000],
                    "authors": ", ".join(a.findtext(f"{ATOM}name", "") for a in e.findall(f"{ATOM}author")),
                    "url": re.sub(r"v\d+$", "", (e.findtext(f"{ATOM}id") or "").strip())})   # one row per paper, not per version
    return out


def frame(rows: list[dict], fetched_at: pd.Timestamp | None = None) -> pd.DataFrame:
    """Raw parsed rows -> table with ts (NY), date, available, date_flag."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["url"].fillna("").str.len() > 0].copy()
    ts = pd.to_datetime(df.pop("ts_utc"), utc=True)
    date_only = df.pop("date_only").astype(bool)
    df["ts"] = ts.dt.tz_convert(config.TZ).where(~date_only)
    # date-only values: keep the stated calendar date (00:00Z is not 20:00 ET the day before)
    df["date"] = ts.dt.tz_localize(None).dt.normalize().where(date_only,
                                                              ts.dt.tz_convert(config.TZ).dt.tz_localize(None).dt.normalize())
    avail = available_from_ts(ts).where(~date_only, available_from_date(df["date"]))
    arx = df["date_source"].eq("arxiv")
    if arx.any():                    # submitted before 14:00 ET on a weekday -> announced 20:00 that day
        ny = ts[arx].dt.tz_convert(config.TZ).dt.tz_localize(None)
        d = ny.dt.normalize()
        cutoff = ((ny - d) < pd.Timedelta(hours=14)) & (d.dt.day_of_week < 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            announced = d.where(cutoff, d + BDAY)
            avail[arx] = announced + BDAY
    df["available"] = avail.astype("datetime64[ns]")
    df["date_flag"] = df["date_source"].isin(["updated", "fetched"])
    df["fetched_at"] = (fetched_at or pd.Timestamp.now(tz="UTC")).tz_convert(config.TZ)
    return df.drop_duplicates("url", keep="first")


def save(df: pd.DataFrame, path=None) -> pd.DataFrame:
    path = path or config.RESEARCH / "papers.parquet"
    df = keep_first_seen(path, df, "url")
    return store.upsert(path, df, keys=["url"], sort=["date"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arxiv-max", type=int, default=2000)
    ap.add_argument("--no-arxiv", action="store_true")
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(tz="UTC")
    rows = feeds(now) + ([] if a.no_arxiv else arxiv(a.arxiv_max))
    df = frame(rows, now)
    if df.empty:
        return
    out = save(df)
    print(f"research: {len(out):,} items")


if __name__ == "__main__":
    main()
