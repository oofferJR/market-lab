"""Dated quant/finance research from OpenAlex (250M+ works).

Every paper gets a point-in-time date, venue and abstract, so you can:
  * see what the field was saying at any point in time (search by date range)
  * run the post-publication decay test: once an anomaly is published, does it keep
    working? (`lab.robustness.pre_post` + the `run_study` tool's pub_date argument)

API key: since 2026-02-13 OpenAlex meters usage. Without a key all callers on your IP
share $0.10/day (a search call costs $0.001, so ~100 calls; `mailto` no longer matters)
and cursor paging past page 1 returns 401. Set OPENALEX_API_KEY (free, openalex.org ->
Settings -> API key; sent as the `api_key` query parameter, $1/day). Without it this
runs capped at KEYLESS_CALLS calls with page-based paging and prints a warning.

Dates: `publication_date` is often the journal date, years after the working paper.
`first_seen_date` = earliest of publication_date, OpenAlex created_date and the arXiv
month (end of month, conservative) of any arXiv location; `date` = first_seen_date and
`available` = date + 1 business day. Selection is by publication date (newest first by
default), never by citations: `x_cited_by_at_fetch` is the citation count on `fetched_at`
(future information relative to `date`, label only, never a signal input).

    python -m lab.data.openalex_dl                              # default topic queries
    python -m lab.data.openalex_dl --query "momentum crash" "dealer gamma" --since 1990
"""
from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd
import requests

from lab import config
from lab.data import http, store
from lab.data.research_dl import available_from_date, keep_first_seen

API = "https://api.openalex.org/works"
KEYLESS_CALLS = 80                  # of ~100 free keyless calls/day per IP
PER_PAGE = 100                      # documented max (200 is deprecated)
SELECT = ("id,doi,title,publication_date,created_date,primary_location,locations,cited_by_count,"
          "authorships,abstract_inverted_index,ids,type")
QUERIES = [
    "stock return anomaly", "momentum strategy returns", "intraday momentum", "overnight returns",
    "opening range", "gap fill", "stop loss clustering", "order flow imbalance", "market microstructure liquidity",
    "volatility risk premium", "variance risk premium", "option dealer gamma hedging", "0DTE options",
    "leveraged ETF rebalancing", "index rebalancing price pressure", "options expiration stock returns",
    "FOMC announcement returns", "macroeconomic announcement premium", "earnings announcement drift",
    "short interest returns", "insider trading returns", "13F hedge fund holdings", "congressional stock trading",
    "retail investor attention", "Google search volume stock returns", "Wikipedia page views stock",
    "Robinhood retail trading", "prediction market accuracy", "cryptocurrency returns factors",
    "bitcoin funding rate", "stablecoin flows", "memecoin", "time series momentum futures", "carry trade currency",
    "commodity futures risk premium", "trend following CTA", "volatility targeting", "machine learning asset pricing",
    "publication anomaly decay", "backtest overfitting", "deflated Sharpe ratio", "factor zoo",
]
ARXIV_NEW = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{2})(\d{2})\.\d{4,5}|10\.48550/arxiv\.(\d{2})(\d{2})\.\d{4,5}", re.I)
ARXIV_OLD = re.compile(r"arxiv\.org/(?:abs|pdf)/[a-z\-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}", re.I)


class Budget:
    def __init__(self, limit: int | None):
        self.limit, self.used = limit, 0

    def take(self) -> bool:
        if self.limit is not None and self.used >= self.limit:
            return False
        self.used += 1
        return True


def _abstract(inv) -> str:
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)[:4000]


def _arxiv_month_end(urls) -> pd.Timestamp | None:
    best = None
    for u in urls:
        if not u:
            continue
        m = ARXIV_NEW.search(u)
        yy, mm = (m.group(1) or m.group(3), m.group(2) or m.group(4)) if m else (None, None)
        if not m:
            m = ARXIV_OLD.search(u)
            yy, mm = (m.group(1), m.group(2)) if m else (None, None)
        if not yy or not (1 <= int(mm) <= 12):
            continue
        year = 2000 + int(yy) if int(yy) < 90 else 1900 + int(yy)
        d = pd.Timestamp(year=year, month=int(mm), day=1) + pd.offsets.MonthEnd(0)
        best = d if best is None or d < best else best
    return best


def first_seen(w: dict) -> tuple[pd.Timestamp | None, str]:
    """Earliest date the work is known to have been public, and where it came from."""
    cands = []
    for name, v in (("publication_date", w.get("publication_date")), ("created_date", (w.get("created_date") or "")[:10])):
        t = pd.to_datetime(v, errors="coerce")
        if pd.notna(t):
            cands.append((t, name))
    urls = [x for loc in (w.get("locations") or []) for x in (loc.get("landing_page_url"), loc.get("pdf_url"))]
    urls += [(w.get("ids") or {}).get("doi"), w.get("doi")]
    ax = _arxiv_month_end(urls)
    if ax is not None:
        cands.append((ax, "arxiv_month_end"))
    if not cands:
        return None, ""
    return min(cands, key=lambda c: c[0])


def parse(res: dict, query: str, fetched_at: pd.Timestamp) -> list[dict]:
    rows = []
    for w in res.get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {})
        fs, fs_src = first_seen(w)
        rows.append({"source": "OpenAlex", "openalex_id": w["id"], "publication_date": w.get("publication_date"),
                     "created_date": (w.get("created_date") or "")[:10] or None,
                     "first_seen_date": fs, "date_source": fs_src,
                     "title": w.get("title") or "", "venue": src.get("display_name"), "type": w.get("type"),
                     "x_cited_by_at_fetch": w.get("cited_by_count"), "doi": w.get("doi"),
                     "authors": ", ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:6]),
                     "summary": _abstract(w.get("abstract_inverted_index")), "query": query,
                     "url": w.get("doi") or w["id"], "fetched_at": fetched_at})
    return rows


def fetch(query: str, since: int, max_results=600, *, key: str | None = None, budget: Budget | None = None,
          oldest_first=False, fetched_at: pd.Timestamp | None = None) -> list[dict]:
    fetched_at = fetched_at or pd.Timestamp.now(tz=config.TZ)
    budget = budget or Budget(None if key else KEYLESS_CALLS)
    rows, page, cursor = [], 1, "*"
    while len(rows) < max_results and (page - 1) * PER_PAGE < 10_000:
        if not budget.take():
            print(f"  {query}: keyless call budget used up ({budget.limit})")
            break
        params = {"search": query, "filter": f"from_publication_date:{since}-01-01,type:article|preprint",
                  "per_page": PER_PAGE, "select": SELECT,
                  "sort": "publication_date:asc" if oldest_first else "publication_date:desc"}
        if key:
            params["api_key"], params["cursor"] = key, cursor      # cursor paging needs a key
        else:
            params["page"] = page                                  # keyless: page-based paging
        try:
            res = json.loads(http.get(API, params=params, min_interval=0.12, timeout=90, retries=2))
        except requests.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code in (401, 403, 429):
                print(f"  {query}: OpenAlex HTTP {code} (budget or key problem); stopping this query")
                break
            raise
        rows += parse(res, query, fetched_at)
        cursor = (res.get("meta") or {}).get("next_cursor")
        page += 1
        if not res.get("results") or (key and not cursor) or len(res["results"]) < PER_PAGE:
            break
    return rows[:max_results]


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("publication_date", "created_date", "first_seen_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["date"] = df["first_seen_date"]
    df["available"] = available_from_date(df["date"]).values
    return df.drop_duplicates("openalex_id", keep="first")


def _migrate(path):
    """old files stored `cited_by` (future info) without a label"""
    if path.exists():
        old = pd.read_parquet(path)
        if "cited_by" in old.columns:
            old.rename(columns={"cited_by": "x_cited_by_at_fetch"}).to_parquet(path, index=False)


def save(df: pd.DataFrame) -> pd.DataFrame:
    path = config.RESEARCH / "openalex.parquet"
    _migrate(path)
    if path.exists():                       # never move a work's first-seen date later
        old = pd.read_parquet(path, columns=["openalex_id", "date"]).dropna().drop_duplicates("openalex_id")
        prev = pd.to_datetime(df["openalex_id"].map(old.set_index("openalex_id")["date"]))
        earlier = prev.notna() & (prev < df["date"])
        df.loc[earlier, "date"] = prev[earlier]
        df.loc[earlier, "date_source"] = "earlier_fetch"
        df["available"] = available_from_date(df["date"]).values
    out = store.upsert(path, df, keys=["openalex_id"], sort=["date"])
    # also merge into the shared research table so search + cards see it
    papers = config.RESEARCH / "papers.parquet"
    add = df.assign(source="OpenAlex: " + df["venue"].fillna(""), date_source="openalex:" + df["date_source"],
                    date_flag=False)[["source", "date", "available", "date_source", "date_flag", "title", "summary",
                                      "authors", "url", "fetched_at"]]
    add = keep_first_seen(papers, add.drop_duplicates("url"), "url")
    store.upsert(papers, add, keys=["url"], sort=["date"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", nargs="*", default=QUERIES)
    ap.add_argument("--since", type=int, default=1980)
    ap.add_argument("--max", type=int, default=400, help="per query (newest publication date first)")
    ap.add_argument("--oldest-first", action="store_true", help="page from --since forward instead")
    a = ap.parse_args(argv)
    key = os.environ.get("OPENALEX_API_KEY")
    budget = Budget(None if key else KEYLESS_CALLS)
    if not key:
        print(f"WARNING openalex: no OPENALEX_API_KEY; keyless budget is shared per IP (~100 calls/day). "
              f"Capping at {KEYLESS_CALLS} calls, first pages only per query. Get a free key at openalex.org/settings/api")
    per_query = a.max if key else min(a.max, max(1, KEYLESS_CALLS // max(1, len(a.query))) * PER_PAGE)
    now = pd.Timestamp.now(tz=config.TZ)
    rows = []
    for q in a.query:
        try:
            r = fetch(q, a.since, per_query, key=key, budget=budget, oldest_first=a.oldest_first, fetched_at=now)
        except Exception as e:
            msg = str(e).replace(key, "***") if key else str(e)
            print(f"  {q}: {msg[:120]}")
            continue
        rows += r
        print(f"  {q}: {len(r)}")
        if budget.limit is not None and budget.used >= budget.limit:
            break
    df = frame(rows)
    if df.empty:
        return
    out = save(df)
    print(f"openalex: {len(out):,} papers ({budget.used} API calls)")


if __name__ == "__main__":
    main()
