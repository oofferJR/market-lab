"""Retail attention and crowd chatter: what people are searching, watching and posting.

  wikipedia  daily page views since July 2015 for any article (GameStop, Bitcoin,
             Recession, Nvidia...). Free, no key, full history: the best free historical
             attention proxy there is. Merged on (topic, date); re-runs fetch the last
             few weeks per article. Views for day D (UTC) are published after D ends, so
             available = D + 2 calendar days rolled to a business day (>= D + 1 bday).
             Caveat: agent=user. In 2020 Wikimedia started tagging automated (bot-like,
             not self-identified) traffic as agent=automated; before that it was
             counted as user, so pre-2020 "user" levels are inflated by some bot traffic
             and the series has a level break around the change. Compare within era or
             use ratios/z-scores.
  trends     Google Trends interest (unofficial, archived `pytrends`; rate-limited).
             Trends rescales every request 0-100 to the max of the requested window, so
             a long window leaks the future into past values (and comes back monthly).
             Here each term is fetched in overlapping rolling windows (default 90 days
             -> daily values) stored with `window_start`/`window_end`; a value is only
             usable from a window that ended before the as-of date:
             available = window_end + 1 business day. Use `trends_asof()` to read.
             pip install pytrends
  youtube    YouTube Data API (free key YOUTUBE_API_KEY, 10k units/day): videos per
             search term ("stock market crash", "buy bitcoin", a ticker) and recent
             uploads from channels you list. Searches use order=date (order=viewCount
             would select by future views). Stats are point-in-time snapshots in
             youtube_stats (video_id, fetched_date, fetched_at, counts). Quota
             exhaustion returns a message instead of aborting. Metadata only.
  reddit     Reddit API (free app credentials REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET):
             recent posts from r/wallstreetbets, r/stocks, r/CryptoCurrency... and ticker
             mentions. Scores are snapshots in reddit_snapshots (id, fetched_date).
             Reddit only serves recent posts, so schedule it daily. pip install praw
  gnews      Google News RSS headlines for queries (recent only; schedule it). No key.
             Rows go into the shared news/ticker_news.parquet (ticker "NEWS:<query>").

    python -m lab.data.attention_dl wikipedia
    python -m lab.data.attention_dl youtube --terms "stock market crash" "recession"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd
import requests

from lab import config
from lab.data import http, store
from lab.data.research_dl import _parse_when, available_from_ts

OUT = config.LAKE / "attention"
OUT.mkdir(parents=True, exist_ok=True)

WIKI = ["Stock_market_crash", "Recession", "Inflation", "Federal_Reserve", "Interest_rate", "Bear_market",
        "Short_squeeze", "GameStop", "AMC_Theatres", "Nvidia", "Tesla,_Inc.", "Bitcoin", "Ethereum", "Dogecoin",
        "Solana_(blockchain_platform)", "Cryptocurrency", "Memecoin", "Non-fungible_token", "Artificial_intelligence",
        "ChatGPT", "DeepSeek", "Silicon_Valley_Bank", "Tariff", "Gold_as_an_investment", "Price_of_oil",
        "World_War_III", "Iran", "Taiwan", "Pandemic", "Government_shutdown_in_the_United_States",
        "Options_(finance)", "Robinhood_Markets", "Polymarket", "Kalshi"]
TRENDS_TERMS = ("stock market crash", "recession", "buy bitcoin", "inflation", "short squeeze")
YT_TERMS = ["stock market crash", "buy the dip", "recession coming", "buy bitcoin", "memecoin", "options trading",
            "0dte", "short squeeze"]
SUBREDDITS = ["wallstreetbets", "stocks", "investing", "options", "CryptoCurrency", "SatoshiStreetBets", "pennystocks"]
GNEWS = ["stock market", "federal reserve", "oil prices", "bitcoin", "tariffs", "recession", "earnings"]


def _ny_date(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(config.TZ).dt.tz_localize(None).dt.normalize()


# ------------------------------------------------------------------------- wikipedia

def wiki_available(d) -> pd.Series:
    """day D's views are complete after D ends (UTC) and land some hours later:
    D + 2 calendar days, rolled forward to a business day (Mon->Wed, Thu/Fri->Mon)."""
    d = pd.to_datetime(pd.Series(d)).dt.normalize() + pd.Timedelta(days=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (d + pd.offsets.BDay(0)).astype("datetime64[ns]")


def parse_wiki(raw: bytes, topic: str) -> pd.DataFrame:
    items = json.loads(raw).get("items", [])
    return pd.DataFrame({"date": pd.to_datetime([i["timestamp"][:8] for i in items], format="%Y%m%d"),
                         "topic": topic, "views": [int(i["views"]) for i in items]})


def wikipedia(articles=WIKI, start: str | None = None, overlap_days=14):
    """start=None: full history for new articles, last `overlap_days` for known ones."""
    path = OUT / "wikipedia_views.parquet"
    last = {}
    if start is None and path.exists():
        last = pd.read_parquet(path, columns=["topic", "date"]).groupby("topic")["date"].max().to_dict()
    end = date.today().strftime("%Y%m%d")
    frames = []
    for a in articles:
        s = start or (f"{pd.Timestamp(last[a]) - pd.Timedelta(days=overlap_days):%Y%m%d}" if a in last else "20150701")
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
               f"{urllib.parse.quote(a, safe='')}/daily/{s}/{end}")
        try:
            raw = http.get(url, min_interval=0.1, ok404=True)
        except Exception as e:
            print(f"  {a}: {str(e)[:120]}")
            continue
        if raw is None:
            print(f"  {a}: no data")
            continue
        d = parse_wiki(raw, a)
        frames.append(d)
        print(f"  {a}: {len(d)} days")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["available"] = wiki_available(df["date"]).values
    return store.upsert(path, df, keys=["topic", "date"], sort=["topic", "date"])


# --------------------------------------------------------------------- google trends

def trend_windows(start, end, window_days=90, step_days=30) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Fixed grid of window ends every `step_days` from start+window, plus one ending at `end`.
    The grid is anchored on `start`, so re-runs produce the same windows (idempotent)."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    first_end = start + pd.Timedelta(days=window_days - 1)
    ends = list(pd.date_range(first_end, end, freq=f"{step_days}D"))
    if not ends or ends[-1] < end:
        ends.append(end)
    return [(e - pd.Timedelta(days=window_days - 1), e) for e in ends]


def trends_asof(df: pd.DataFrame, asof, term: str | None = None) -> pd.DataFrame:
    """Point-in-time view: for each term, the values of the latest window usable on `asof`."""
    asof = pd.Timestamp(asof)
    d = df[df["available"] <= asof]
    if term is not None:
        d = d[d["term"] == term]
    if d.empty:
        return d
    latest = d.groupby("term")["window_end"].transform("max")
    return d[d["window_end"] == latest].sort_values(["term", "date"])


def _is_rate_limit(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}"
    return "429" in s or "toomanyrequests" in s.lower() or "rate limit" in s.lower()


def trends(terms=TRENDS_TERMS, start="2019-01-01", window_days=90, step_days=30, geo="US", pause=4.0,
           client=None, end=None):
    if client is None:
        try:
            from pytrends.request import TrendReq
        except ImportError:
            raise SystemExit("google trends skipped: pytrends not installed (pip install pytrends; archived project)")
        try:
            client = TrendReq(hl="en-US", tz=300)
        except Exception as e:
            raise SystemExit(f"google trends skipped: pytrends init failed ({str(e)[:80]})")
    path = OUT / "google_trends.parquet"
    if path.exists() and "window_end" not in pd.read_parquet(path).columns:
        # old single-window file: values rescaled to the max of 2010..today (lookahead)
        path.rename(OUT / "google_trends_legacy_lookahead.parquet")
    done = set()
    if path.exists():
        old = pd.read_parquet(path, columns=["term", "window_end", "is_partial"])
        full = old.groupby(["term", "window_end"])["is_partial"].any()
        done = {k for k, partial in full.items() if not partial}
    end = pd.Timestamp(end) if end is not None else pd.Timestamp.now(tz=config.TZ).tz_localize(None).normalize() - pd.Timedelta(days=1)
    windows = trend_windows(start, end, window_days, step_days)
    frames, stop, errors = [], None, 0
    fetched_at = pd.Timestamp.now(tz=config.TZ)
    for t in terms:
        n = 0
        for ws, we in windows:
            if (t, we) in done:
                continue
            try:
                client.build_payload([t], timeframe=f"{ws:%Y-%m-%d} {we:%Y-%m-%d}", geo=geo)
                d = client.interest_over_time()
            except Exception as e:
                if _is_rate_limit(e):
                    stop = f"google trends: rate-limited (429) at '{t}' {we:%Y-%m-%d}; saved progress, re-run later"
                    break
                errors += 1
                print(f"  {t} {we:%Y-%m-%d}: {str(e)[:100]}")
                continue
            if d is not None and len(d) and t in d:
                frames.append(pd.DataFrame({
                    "term": t, "window_start": ws, "window_end": we, "date": pd.to_datetime(d.index).normalize(),
                    "interest": d[t].astype(float).values,
                    "is_partial": d["isPartial"].astype(bool).values if "isPartial" in d else False}))
                n += 1
            time.sleep(pause)
        print(f"  {t}: {n} windows")
        if stop:
            break
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df["fetched_at"] = fetched_at
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df["available"] = (df["window_end"] + pd.offsets.BDay(1)).astype("datetime64[ns]")
        store.upsert(path, df, keys=["term", "window_end", "date"], sort=["term", "window_end", "date"])
    if stop:
        raise SystemExit(stop)
    if errors and not frames:
        raise SystemExit(f"google trends: all {errors} requests failed (pytrends may be broken)")


# --------------------------------------------------------------------------- youtube

class QuotaExceeded(Exception):
    pass


def _yt(endpoint: str, params: dict, key: str) -> dict:
    try:
        return json.loads(http.get(f"https://www.googleapis.com/youtube/v3/{endpoint}",
                                   params={**params, "key": key}, retries=2))
    except requests.HTTPError as e:
        r = getattr(e, "response", None)
        if r is not None and r.status_code == 403 and "quota" in (r.text or "").lower():
            raise QuotaExceeded("YouTube quota exceeded") from None
        code = r.status_code if r is not None else "?"
        raise RuntimeError(f"YouTube API HTTP {code} on {endpoint}") from None     # message without the key


def _yt_migrate():
    """old youtube_videos rows carried the latest stats; their `snapshot` time makes them
    valid point-in-time snapshots, so move them into youtube_stats."""
    p = OUT / "youtube_videos.parquet"
    if not p.exists():
        return
    old = pd.read_parquet(p)
    stat_cols = [c for c in ("viewCount", "likeCount", "favoriteCount", "commentCount") if c in old.columns]
    if not stat_cols and "snapshot" not in old.columns:
        return
    if "snapshot" in old.columns and stat_cols:
        s = old[["video_id", "snapshot"] + stat_cols].dropna(subset=["snapshot"]).rename(columns={"snapshot": "fetched_at"})
        s["fetched_at"] = pd.to_datetime(s["fetched_at"], utc=True).dt.tz_convert(config.TZ)
        s["fetched_date"] = s["fetched_at"].dt.tz_localize(None).dt.normalize()
        s["available"] = available_from_ts(s["fetched_at"]).values
        store.upsert(OUT / "youtube_stats.parquet", s.drop_duplicates(["video_id", "fetched_date"], keep="last"),
                     keys=["video_id", "fetched_date"], sort=["fetched_date", "video_id"])
    old.drop(columns=stat_cols + [c for c in ("snapshot",) if c in old.columns]).to_parquet(p, index=False)


def youtube(terms=YT_TERMS, days_back=30, channels: list[str] | None = None):
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("Set YOUTUBE_API_KEY (free, Google Cloud console)")
    after = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched_at = pd.Timestamp.now(tz=config.TZ)
    vids, msg = [], None
    try:
        for t in terms:                                 # 100 quota units per search page
            res = _yt("search", {"part": "snippet", "q": t, "type": "video", "publishedAfter": after,
                                 "maxResults": 50, "order": "date"}, key)
            vids += [{"term": t, "video_id": i["id"]["videoId"], "published": i["snippet"]["publishedAt"],
                      "channel": i["snippet"]["channelTitle"], "title": i["snippet"]["title"]}
                     for i in res.get("items", []) if i.get("id", {}).get("videoId")]
        for ch in channels or []:                       # 1 unit per page: cheap
            c = _yt("channels", {"part": "contentDetails", "forHandle": ch}, key)
            if not c.get("items"):
                continue
            up = c["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
            res = _yt("playlistItems", {"part": "snippet", "playlistId": up, "maxResults": 50}, key)
            vids += [{"term": f"channel:{ch}", "video_id": i["snippet"]["resourceId"]["videoId"],
                      "published": i["snippet"]["publishedAt"], "channel": i["snippet"]["channelTitle"],
                      "title": i["snippet"]["title"]} for i in res.get("items", [])]
    except QuotaExceeded:
        msg = f"youtube: quota exceeded after {len(vids)} videos; saved what was fetched"
    if not vids:
        return msg
    stats = []
    if msg is None:
        ids = list(dict.fromkeys(v["video_id"] for v in vids))
        try:
            for i in range(0, len(ids), 50):
                res = _yt("videos", {"part": "statistics", "id": ",".join(ids[i:i + 50])}, key)
                stats += [{"video_id": v["id"], **{k: int(x) for k, x in v.get("statistics", {}).items() if str(x).isdigit()}}
                          for v in res.get("items", [])]
        except QuotaExceeded:
            msg = f"youtube: quota exceeded during stats; saved {len(stats)} snapshots"
    save_youtube(vids, stats, fetched_at)
    print(msg or f"youtube: {len(vids)} videos, {len(stats)} stat snapshots")
    return msg


def save_youtube(vids: list[dict], stats: list[dict], fetched_at: pd.Timestamp):
    _yt_migrate()
    df = pd.DataFrame(vids).drop_duplicates(["term", "video_id"])
    df["published"] = pd.to_datetime(df["published"], utc=True).dt.tz_convert(config.TZ)
    df["date"] = _ny_date(df["published"])
    df["available"] = available_from_ts(df["published"]).values
    store.upsert(OUT / "youtube_videos.parquet", df, keys=["term", "video_id"], sort=["date"])
    if stats:
        s = pd.DataFrame(stats).drop_duplicates("video_id")
        s["fetched_at"] = fetched_at
        s["fetched_date"] = fetched_at.tz_localize(None).normalize()
        s["available"] = available_from_ts(s["fetched_at"]).values
        store.upsert(OUT / "youtube_stats.parquet", s, keys=["video_id", "fetched_date"], sort=["fetched_date", "video_id"])


# ---------------------------------------------------------------------------- reddit

TICKER = re.compile(r"(?<![A-Za-z])\$?([A-Z]{2,5})(?![A-Za-z])")
STOP = {"THE", "AND", "FOR", "YOU", "ARE", "BUT", "NOT", "ALL", "ANY", "CEO", "IPO", "ETF", "USA", "WSB", "YOLO",
        "DD", "IMO", "EPS", "GDP", "CPI", "FED", "SEC", "ATH", "LOL", "OTM", "ITM", "IV", "EOD", "FOMO", "HODL", "AI"}


def reddit(limit=500, client=None):
    if client is None:
        cid, sec = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
        if not (cid and sec):
            raise SystemExit("Set REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET (reddit.com/prefs/apps, 'script' app)")
        try:
            import praw
        except ImportError:
            raise SystemExit("reddit skipped: pip install praw")
        client = praw.Reddit(client_id=cid, client_secret=sec, user_agent="market-lab research")
    fetched_at = pd.Timestamp.now(tz=config.TZ)
    return save_reddit(reddit_rows(client, limit), fetched_at)


def reddit_rows(client, limit=500) -> list[dict]:
    rows = []
    for sub in SUBREDDITS:
        try:
            for p in client.subreddit(sub).new(limit=limit):
                text = f"{p.title} {(p.selftext or '')[:2000]}"
                tick = sorted({t for t in TICKER.findall(text) if t not in STOP})
                rows.append({"subreddit": sub, "id": p.id, "ts": pd.to_datetime(p.created_utc, unit="s", utc=True),
                             "title": p.title, "score": p.score, "comments": p.num_comments, "flair": p.link_flair_text,
                             "tickers": ",".join(tick), "url": f"https://reddit.com{p.permalink}"})
        except Exception as e:
            print(f"  r/{sub}: {str(e)[:100]}")
            continue
        print(f"  r/{sub}: {sum(x['subreddit'] == sub for x in rows)} posts")
    return rows


def save_reddit(rows: list[dict], fetched_at: pd.Timestamp):
    df = pd.DataFrame(rows)
    if df.empty:
        print("reddit: no posts")
        return None
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.TZ)
    df["date"] = _ny_date(df["ts"])
    df["available"] = available_from_ts(df["ts"]).values
    p = OUT / "reddit_posts.parquet"
    if p.exists():                      # old rows: score/comments from an unknown later fetch
        old = pd.read_parquet(p)
        if "score" in old.columns:
            old.rename(columns={"score": "x_score_legacy", "comments": "x_comments_legacy"}).to_parquet(p, index=False)
    posts = df.drop(columns=["score", "comments"])
    store.upsert(p, posts, keys=["subreddit", "id"], sort=["ts"])
    snap = df[["id", "subreddit", "score", "comments"]].copy()
    snap["fetched_at"] = fetched_at
    snap["fetched_date"] = fetched_at.tz_localize(None).normalize()
    snap["available"] = available_from_ts(snap["fetched_at"]).values
    store.upsert(OUT / "reddit_snapshots.parquet", snap.drop_duplicates("id"), keys=["id", "fetched_date"],
                 sort=["fetched_date", "id"])
    print(f"reddit: {len(df)} posts snapshotted")
    return df


# ----------------------------------------------------------------------------- gnews

def parse_gnews(raw: bytes, query: str) -> list[dict]:
    rows = []
    for it in ET.fromstring(raw).findall(".//item"):
        pub = it.findtext("source") or ""
        title = it.findtext("title") or ""
        if pub and title.endswith(f" - {pub}"):
            title = title[: -len(pub) - 3]
        ts, _ = _parse_when(it.findtext("pubDate") or "")
        rows.append({"query": query, "title": title, "url": it.findtext("link"), "publisher": pub, "ts": ts})
    return rows


def gnews(queries=GNEWS):
    rows = []
    for q in queries:
        try:
            raw = http.get("https://news.google.com/rss/search",
                           params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}, min_interval=1.0)
            rows += parse_gnews(raw, q)
        except Exception as e:
            print(f"  {q}: {str(e)[:100]}")
    return save_gnews(rows)


def save_gnews(rows: list[dict]):
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df = df.dropna(subset=["url", "ts"]).drop_duplicates("url", keep="first")
    ts = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.TZ)
    # same columns/types as massive_dl.news (ts tz-aware America/New_York, date naive NY date)
    add = pd.DataFrame({"ts": ts, "ticker": "NEWS:" + df["query"], "title": df["title"], "description": "",
                        "publisher": df["publisher"], "url": df["url"], "tickers": "", "date": _ny_date(ts),
                        "available": available_from_ts(ts).values})
    news = config.NEWS / "ticker_news.parquet"
    if news.exists():                                   # an article keeps its first query/row
        old = pd.read_parquet(news, columns=["url", "ticker"])
        seen = set(old.loc[old["ticker"].fillna("").str.startswith("NEWS:"), "url"])
        add = add[~add["url"].isin(seen)]
    if add.empty:
        print("gnews: no new headlines")
        return None
    store.upsert(news, add, keys=["url", "ticker"], sort=["ts"])
    print(f"gnews: {len(add)} new headlines")
    return add


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["wikipedia", "trends", "youtube", "reddit", "gnews"])
    ap.add_argument("--terms", nargs="*")
    ap.add_argument("--channels", nargs="*")
    ap.add_argument("--start", help="wikipedia/trends start date")
    a = ap.parse_args()
    if a.what == "wikipedia":
        wikipedia(a.terms or WIKI, start=a.start.replace("-", "") if a.start else None)
    elif a.what == "trends":
        trends(a.terms or TRENDS_TERMS, start=a.start or "2019-01-01")
    elif a.what == "youtube":
        youtube(a.terms or YT_TERMS, channels=a.channels)
    elif a.what == "reddit":
        reddit()
    else:
        gnews(a.terms or GNEWS)


if __name__ == "__main__":
    main()
