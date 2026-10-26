"""Full-text search across everything written in words: day cards, research, central-bank
releases, earnings press releases, headlines, world events. SQLite FTS5 (built into
Python), ranked by BM25.

    python -m lab.ai.search build
    python -m lab.ai.search query "regional bank failure deposits"
"""
from __future__ import annotations

import sqlite3
import sys

import pandas as pd

from lab import config, lake

DB = config.JOURNAL / "search.db"


def build():
    con = lake.connect()
    views = set(lake.available_views(con))
    docs = []

    def add(q, kind):
        try:
            df = con.execute(q).df()
        except Exception as e:
            print(f"  skip {kind}: {e}")
            return
        df["kind"] = kind
        docs.append(df)
        print(f"  {kind}: {len(df):,}")

    if "cards" in views:
        add("select cast(date as date) as date, 'Day card ' || cast(cast(date as date) as varchar) as title, text as body, '' as url from cards", "day_card")
    if "research" in views:
        add("select cast(date as date) as date, source || ': ' || title as title, summary as body, url from research", "research")
    if "earnings" in views and "text" in [r[0] for r in con.execute("describe earnings").fetchall()]:
        add("select cast(reaction_date as date) as date, symbol || ' earnings release' as title, text as body, '' as url "
            "from earnings where text is not null", "earnings")
    if "ticker_news" in views:
        add("select cast(date as date) as date, ticker || ': ' || title as title, coalesce(description, '') as body, url from ticker_news", "headline")
    if "world_top_events" in views:
        add("select cast(date as date) as date, root || ' ' || coalesce(actor1, '') || ' -> ' || coalesce(actor2, '') || ' in ' || coalesce(\"where\", '') as title, "
            "'' as body, url from world_top_events", "world_event")
    if "periods" in views:
        add("select cast(start as date) as date, kind || ': ' || title as title, text as body, '' as url from periods", "period")
    if "fda_approvals" in views:
        add("select cast(date as date) as date, 'FDA approval ' || coalesce(brands, '') as title, "
            "coalesce(sponsor, '') || ' ' || coalesce(submission_type, '') || ' ' || coalesce(priority, '') as body, '' as url from fda_approvals", "fda")
    if "clinical_trials" in views:
        add("select cast(coalesce(results_posted, primary_completion, start) as date) as date, lead_sponsor || ' ' || phase || ' trial' as title, "
            "title || ' | ' || coalesce(conditions, '') || ' | ' || status as body, 'https://clinicaltrials.gov/study/' || nct_id as url from clinical_trials", "trial")
    if "predmkt_markets" in views:
        pcols = {r[0] for r in con.execute("describe predmkt_markets").fetchall()}
        res = "final_result" if "final_result" in pcols else "result"
        add(f"select cast(close_time as date) as date, venue || ': ' || coalesce(title, '') as title, coalesce(subtitle, '') || ' result ' || coalesce(cast({res} as varchar), '') as body, '' as url from predmkt_markets", "prediction_market")
    if "reddit_posts" in views:
        add("select cast(date as date) as date, 'r/' || subreddit || ': ' || title as title, coalesce(tickers, '') as body, url from reddit_posts", "reddit")
    if "youtube_videos" in views:
        add("select cast(date as date) as date, 'YouTube: ' || title as title, channel || ' | ' || term as body, 'https://youtube.com/watch?v=' || video_id as url from youtube_videos", "youtube")
    if not docs:
        raise SystemExit("nothing to index yet")
    df = pd.concat(docs, ignore_index=True)
    df["date"] = df["date"].astype(str)
    DB.unlink(missing_ok=True)
    s = sqlite3.connect(DB)
    s.execute("create virtual table docs using fts5(kind unindexed, date unindexed, title, body, url unindexed, tokenize='porter')")
    s.executemany("insert into docs values (?,?,?,?,?)", df[["kind", "date", "title", "body", "url"]].fillna("").values.tolist())
    s.commit()
    print(f"search index: {len(df):,} documents -> {DB.name}")


def query(text: str, kinds: list[str] | None = None, start=None, end=None, limit=15) -> pd.DataFrame:
    if not DB.exists():
        raise SystemExit("search index missing: python -m lab.ai.search build")
    s = sqlite3.connect(DB)
    terms = " OR ".join(f'"{w}"' for w in text.replace('"', " ").split() if len(w) > 1) or '""'
    sql = ("select kind, date, title, snippet(docs, 3, '[', ']', ' … ', 24) as snippet, url, bm25(docs) as score "
           "from docs where docs match ?")
    args: list = [terms]
    if kinds:
        sql += f" and kind in ({','.join('?' * len(kinds))})"; args += kinds
    if start:
        sql += " and date >= ?"; args.append(str(start))
    if end:
        sql += " and date <= ?"; args.append(str(end))
    sql += " order by score limit ?"; args.append(limit)
    return pd.read_sql_query(sql, s, params=args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
    else:
        print(query(" ".join(sys.argv[2:])).to_string())
