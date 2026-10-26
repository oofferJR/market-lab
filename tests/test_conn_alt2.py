"""Offline checks for attention_dl, research_dl, openalex_dl, biotech_dl.

Real payloads captured 2026-10-25 live in tests/fixtures/alt2/ (Wikipedia pageviews,
Google News RSS, BIS / NBER / Fed feeds, arXiv API, OpenAlex keyless, openFDA,
ClinicalTrials.gov v2). YouTube, Reddit and pytrends need keys or are uninstalled, so
their responses are built in the documented shape.
Run:  python tests/test_conn_alt2.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ.pop("OPENALEX_API_KEY", None)
os.environ.pop("YOUTUBE_API_KEY", None)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
import requests

from lab import config
from lab.data import attention_dl, biotech_dl, http, openalex_dl, research_dl

FX = pathlib.Path(__file__).resolve().parent / "fixtures" / "alt2"
T = pd.Timestamp


def fx(name) -> bytes:
    return (FX / name).read_bytes()


class Router:
    """stand-in for lab.data.http.get: (substring, payload|callable|Exception) routes"""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, params=None, **kw):
        self.calls.append((url, dict(params or {})))
        for key, val in self.routes:
            if key in url or key in json.dumps(params or {}):
                if isinstance(val, Exception):
                    raise val
                return val(url, params) if callable(val) else val
        raise requests.ConnectionError(f"no fixture for {url}")


def patch(router):
    http.get = router                      # modules call http.get at runtime
    return router


def http_error(code, text=""):
    r = requests.Response()
    r.status_code, r._content = code, text.encode()
    return requests.HTTPError(f"{code} Client Error", response=r)


# ------------------------------------------------------------------ helpers

def check_available_helpers():
    ts = pd.Series(pd.to_datetime(["2026-10-14 13:25:00", "2026-10-14 13:29:59", "2026-10-14 13:30:00",
                                   "2026-10-16 21:00:00", "2026-10-17 12:00:00"], utc=True))  # EDT = UTC-4
    got = list(research_dl.available_from_ts(ts))
    assert got == [T("2026-10-14"), T("2026-10-14"), T("2026-10-15"), T("2026-10-19"), T("2026-10-19")], got
    assert list(research_dl.available_from_date(["2026-10-16", "2026-10-14"])) == [T("2026-10-19"), T("2026-10-15")]


# ------------------------------------------------------------------ research

ATOM_UPDATED = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>x</title>
<entry><title>Only updated</title><link href="https://example.org/a1"/><updated>2026-10-20T15:00:00Z</updated>
<summary>s</summary></entry></feed>"""


def check_research():
    research_dl.FEEDS = {"BIS working papers": "https://www.bis.org/doclist/wppubls.rss",
                         "NBER new papers": "https://back.nber.org/rss/new.xml",
                         "Fed FEDS working papers": "https://www.federalreserve.gov/feeds/feds.xml",
                         "Atom test": "https://example.org/atom", "Broken": "https://broken.example/rss"}
    patch(Router([("wppubls", fx("bis_wppubls.rss")), ("nber", fx("nber_new.xml")), ("feds.xml", fx("fed_feds.xml")),
                  ("example.org/atom", ATOM_UPDATED), ("broken", requests.ConnectionError("404")),
                  ("export.arxiv.org", lambda u, p: fx("arxiv_qfin_tr.xml") if p["start"] == 0 else b"<feed xmlns='http://www.w3.org/2005/Atom'/>")]))
    research_dl.ARXIV_CATS = ["q-fin.TR"]
    now1 = T("2026-10-25 14:00", tz="UTC")
    rows = research_dl.feeds(now1) + research_dl.arxiv(max_per_cat=400)
    df = research_dl.frame(rows, now1).set_index("url")
    bis = df[df["source"] == "BIS working papers"]
    assert len(bis) == 2 and (bis["date_source"] == "dc:date").all() and bis["authors"].str.len().gt(0).all()
    b0 = bis.loc["https://www.bis.org/publications/working-paper-1389-news-shocks-and-inflation-theory-and-evidence-from-large-oil-discoveries"]
    assert b0["date"] == T("2026-10-23") and b0["available"] == T("2026-10-26")       # date-only Fri -> Mon
    fed = df[df["source"] == "Fed FEDS working papers"].sort_values("ts")
    assert list(fed["available"]) == [T("2026-10-13"), T("2026-10-15")]               # 08:30 ET same day; 11:25 ET next
    assert str(fed["ts"].dt.tz) == config.TZ
    nber = df[df["source"] == "NBER new papers"]
    assert len(nber) == 2 and (nber["date_source"] == "fetched").all() and nber["date_flag"].all()
    assert not nber["title"].str.contains(" -- by ").any() and nber["authors"].str.len().gt(0).all()
    atom = df.loc["https://example.org/a1"]
    assert atom["date_source"] == "updated" and atom["date_flag"]
    ax = df[df["date_source"] == "arxiv"]
    assert len(ax) == 2 and not ax.index.str.contains(r"v\d+$").any()
    assert (ax["available"] == T("2026-10-23")).all(), ax["available"]                # Thu am submit -> Fri open
    research_dl.save(df.reset_index())
    # second run a week later: same items + NBER items now look "fetched" a week later
    now2 = T("2026-11-01 14:00", tz="UTC")
    df2 = research_dl.frame(research_dl.feeds(now2) + research_dl.arxiv(max_per_cat=400), now2)
    out = research_dl.save(df2)
    assert len(out) == len(df) and out["url"].is_unique
    n = out[out["source"] == "NBER new papers"]
    assert (n["date"] == T("2026-10-25")).all(), "first-seen date must not move later"
    # an item that disappears from the feed stays in the archive
    research_dl.FEEDS = {"Fed FEDS working papers": "https://www.federalreserve.gov/feeds/feds.xml"}
    out3 = research_dl.save(research_dl.frame(research_dl.feeds(now2), now2))
    assert len(out3) == len(df)


# ------------------------------------------------------------------ openalex

def check_openalex():
    w = json.loads(fx("openalex_arxiv.json"))["results"]
    d, src = openalex_dl.first_seen(next(x for x in w if x["id"].endswith("W2412782625")))
    assert d == T("2016-06-30") and src == "arxiv_month_end", (d, src)     # journal 2017-04-27, arXiv 1606.*
    d, src = openalex_dl.first_seen(next(x for x in w if x["id"].endswith("W4292875581")))
    assert d == T("2015-02-28") and src == "arxiv_month_end"
    pages = {1: fx("openalex_page.json"), 2: fx("openalex_arxiv.json")}
    r = patch(Router([("api.openalex.org", lambda u, p: pages.get(p.get("page"), b'{"results": []}'))]))
    openalex_dl.PER_PAGE = 3                        # fixtures hold 3-4 works; force a second page
    rows = openalex_dl.fetch("intraday momentum", 2015, max_results=50, budget=openalex_dl.Budget(2))
    assert len(r.calls) == 2, "keyless budget must cap calls"
    p = r.calls[0][1]
    assert "api_key" not in p and "mailto" not in p and p["page"] == 1 and p["sort"] == "publication_date:desc"
    df = openalex_dl.frame(rows)
    assert {"x_cited_by_at_fetch", "fetched_at", "first_seen_date", "available"} <= set(df.columns)
    assert "cited_by" not in df.columns
    row = df.set_index("openalex_id").loc["https://openalex.org/W2412782625"]
    assert row["date"] == T("2016-06-30") and row["publication_date"] == T("2017-04-27") and row["available"] == T("2016-07-01")
    out1 = openalex_dl.save(df)
    out2 = openalex_dl.save(openalex_dl.frame(openalex_dl.fetch("intraday momentum", 2015, 50, budget=openalex_dl.Budget(2))))
    assert len(out1) == len(out2) == df["openalex_id"].nunique()
    papers = pd.read_parquet(config.RESEARCH / "papers.parquet")
    assert papers["url"].is_unique and papers["source"].str.startswith("OpenAlex").sum() == len(out2)
    # with a key: api_key + cursor paging; 401 stops the query instead of raising
    r = patch(Router([("api.openalex.org", http_error(401))]))
    assert openalex_dl.fetch("x", 2015, 10, key="K") == [] and r.calls[0][1]["api_key"] == "K"
    assert r.calls[0][1]["cursor"] == "*"
    openalex_dl.PER_PAGE = 100


# ------------------------------------------------------------------ biotech

def check_biotech():
    res = json.loads(fx("openfda_202609.json"))
    rows = biotech_dl.parse_fda(res, 2026)
    assert {r["app_type"] for r in rows} == {"ANDA", "NDA", "BLA"}
    # calendar with other sources + an older openFDA year that must survive a --since run
    cal = pd.DataFrame({"date": pd.to_datetime(["2015-05-01", "2026-03-18", "2026-09-10"]), "time": ["", "14:00", ""],
                        "type": ["fda_approval", "fomc", "fda_approval"], "name": ["old approval", "FOMC", "stale"],
                        "symbol": [None, None, None], "source": ["openFDA", "computed", "openFDA"]})
    cal.to_parquet(config.CALENDAR / "events.parquet", index=False)
    old = pd.DataFrame({"date": [T("2015-05-01")], "application": ["NDA000001"], "app_type": ["NDA"], "sponsor": ["X"],
                        "brands": ["B"], "submission_type": ["ORIG"], "submission_number": ["1"], "class": [""],
                        "priority": [""], "original_approval": [True], "symbol": [None], "available": [T("2015-05-04")]})
    old.to_parquet(biotech_dl.OUT / "fda_approvals.parquet", index=False)
    patch(Router([("api.fda.gov", fx("openfda_202609.json"))]))
    out = biotech_dl.fda(2026, until=2026)
    assert (out["app_type"].isin(["NDA", "BLA"])).all(), "ANDA generics excluded by default"
    assert (out["application"] == "NDA000001").any(), "--since run must not wipe older years"
    new = out[out["date"].dt.year == 2026]
    exp = research_dl.available_from_date(new["date"]).values
    assert (new["available"].values == exp).all()
    out2 = biotech_dl.fda(2026, until=2026)
    assert len(out2) == len(out)
    ev = pd.read_parquet(config.CALENDAR / "events.parquet")
    assert "old approval" in set(ev["name"]) and "FOMC" in set(ev["name"]) and "stale" not in set(ev["name"])
    n_fda = (ev["source"].eq("openFDA") & ev["date"].dt.year.eq(2026)).sum()
    assert n_fda == new[new["original_approval"]].shape[0] and n_fda >= 1
    out3 = biotech_dl.fda(2026, until=2026, include_anda=True)
    assert (out3["app_type"] == "ANDA").any()

    # trials: Viking lead-sponsor payload; everyone else returns nothing
    viking = lambda u, p: fx("ctgov_viking.json") if "pageToken" not in p else b'{"studies": []}'
    r = patch(Router([("Viking", viking), ("clinicaltrials.gov", b'{"studies": []}')]))
    s1 = biotech_dl.trials(fetched_at=T("2026-10-25 10:00", tz=config.TZ))
    assert all("query.lead" in p for _, p in r.calls) and any(p.get("query.lead") == "ModernaTX" for _, p in r.calls)
    assert len(s1) >= 1 and (s1["symbol"] == "VKTX").all()
    for c in ("primary_completion_type", "last_update_posted", "fetched_at", "available"):
        assert c in s1.columns, c
    assert set(s1["primary_completion_type"].dropna()) <= {"ACTUAL", "ESTIMATED"}
    s2 = biotech_dl.trials(fetched_at=T("2026-10-26 10:00", tz=config.TZ))
    snaps = pd.read_parquet(biotech_dl.OUT / "clinical_trials_snapshots.parquet")
    assert len(snaps) == 2 * len(s1) and len(s2) == len(s1)
    biotech_dl.trials(fetched_at=T("2026-10-26 11:00", tz=config.TZ))            # same day: replaced, not added
    assert len(pd.read_parquet(biotech_dl.OUT / "clinical_trials_snapshots.parquet")) == 2 * len(s1)
    row = snaps.iloc[0]
    assert row["available"] <= row["fetched_date"]          # posted-state is known from lastUpdatePostDate + 1bd
    patch(Router([("clinicaltrials.gov", b'{"studies": []}')]))
    assert biotech_dl.trials() is None                                           # no crash on empty


# ------------------------------------------------------------------ attention

class FakeTrends:
    def __init__(self, fail_after=None):
        self.n, self.fail_after = 0, fail_after

    def build_payload(self, kw, timeframe, geo):
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise Exception("The request failed: Google returned a response with code 429")
        self.kw, self.tf = kw[0], timeframe

    def interest_over_time(self):
        a, b = self.tf.split()
        idx = pd.date_range(a, b, freq="D", name="date")
        v = (pd.Series(range(len(idx)), index=idx) % 50).astype(float)
        v = (100 * v / v.max()).round()
        return pd.DataFrame({self.kw: v.astype(int), "isPartial": False}, index=idx)


class Post:
    def __init__(self, i, score):
        self.id, self.title, self.selftext = f"p{i}", f"$GME to the moon {i}", "NVDA too"
        self.created_utc, self.score, self.num_comments = 1761400000 + i * 3600, score, 3
        self.link_flair_text, self.permalink = "DD", f"/r/x/{i}"


class FakeReddit:
    def __init__(self, score):
        self.score = score

    def subreddit(self, sub):
        s = self

        class Sub:
            def new(self, limit):
                return [Post(i, s.score) for i in range(3)] if sub == "wallstreetbets" else []
        return Sub()


def check_attention():
    # wikipedia
    wiki = fx("wiki.json")
    r = patch(Router([("GameStop", wiki), ("Bitcoin", wiki.replace(b'"GameStop"', b'"Bitcoin"'))]))
    out = attention_dl.wikipedia(["GameStop", "Bitcoin"])
    assert len(out) == 2 * len(json.loads(wiki)["items"])
    g = out[out["topic"] == "GameStop"].set_index("date")["available"]
    assert g[T("2026-10-15")] == T("2026-10-19") and g[T("2026-10-19")] == T("2026-10-21")   # Thu->Mon, Mon->Wed
    patch(Router([("GameStop", requests.ConnectionError("timeout")), ("Bitcoin", wiki)]))
    out2 = attention_dl.wikipedia(["GameStop", "Bitcoin"])
    assert len(out2) == len(out), "a failing article must not be dropped from history"
    r = patch(Router([("GameStop", wiki)]))
    attention_dl.wikipedia(["GameStop"])
    restart = f"/daily/{g.index.max() - pd.Timedelta(days=14):%Y%m%d}/"
    assert restart in r.calls[0][0], r.calls[0][0]                          # incremental restart, 14d overlap

    # google trends
    try:                                             # pytrends is not installed in the test venv
        import pytrends  # noqa: F401
    except ImportError:
        try:
            attention_dl.trends(["x"])
            raise AssertionError("missing pytrends must SystemExit")
        except SystemExit as e:
            assert "pytrends" in str(e)
    c = FakeTrends()
    attention_dl.trends(["recession"], start="2026-01-01", end="2026-06-30", pause=0, client=c)
    tr = pd.read_parquet(attention_dl.OUT / "google_trends.parquet")
    wins = attention_dl.trend_windows("2026-01-01", "2026-06-30")
    assert c.n == len(wins) and tr["window_end"].nunique() == len(wins)
    assert (tr.groupby("window_end")["date"].count() == 90).all()
    assert (tr["date"] <= tr["window_end"]).all() and (tr["available"] > tr["window_end"]).all()
    asof = attention_dl.trends_asof(tr, "2026-04-15")
    assert asof["window_end"].nunique() == 1 and asof["available"].max() <= T("2026-04-15")
    assert asof["date"].max() < T("2026-04-15")
    c2 = FakeTrends()
    attention_dl.trends(["recession"], start="2026-01-01", end="2026-06-30", pause=0, client=c2)
    assert c2.n == 0 and len(pd.read_parquet(attention_dl.OUT / "google_trends.parquet")) == len(tr)
    try:
        attention_dl.trends(["inflation"], start="2026-01-01", end="2026-06-30", pause=0, client=FakeTrends(fail_after=2))
        raise AssertionError("429 must SystemExit")
    except SystemExit as e:
        assert "429" in str(e)
    tr2 = pd.read_parquet(attention_dl.OUT / "google_trends.parquet")
    assert tr2[tr2["term"] == "inflation"]["window_end"].nunique() == 2, "progress before the 429 is kept"

    # youtube
    try:
        attention_dl.youtube()
        raise AssertionError
    except SystemExit:
        pass
    os.environ["YOUTUBE_API_KEY"] = "dummy"
    search = json.dumps({"items": [{"id": {"videoId": "v1"}, "snippet": {"publishedAt": "2026-10-23T12:00:00Z",
                                                                         "channelTitle": "C", "title": "crash?"}},
                                   {"id": {"videoId": "v2"}, "snippet": {"publishedAt": "2026-10-23T16:00:00Z",
                                                                         "channelTitle": "C", "title": "dip"}}]}).encode()
    videos = json.dumps({"items": [{"id": "v1", "statistics": {"viewCount": "10", "likeCount": "1"}},
                                   {"id": "v2", "statistics": {"viewCount": "5"}}]}).encode()
    r = patch(Router([("/search", search), ("/videos", videos)]))
    assert attention_dl.youtube(["stock market crash"]) is None
    assert r.calls[0][1]["order"] == "date"
    vids = pd.read_parquet(attention_dl.OUT / "youtube_videos.parquet").set_index("video_id")
    assert "viewCount" not in vids.columns and vids.loc["v1", "available"] == T("2026-10-23")
    assert vids.loc["v2", "available"] == T("2026-10-26")
    attention_dl.save_youtube([{"term": "stock market crash", "video_id": "v1", "published": "2026-10-23T12:00:00Z",
                                "channel": "C", "title": "crash?"}], [{"video_id": "v1", "viewCount": 99}],
                              T("2030-01-02 10:00", tz=config.TZ))
    st = pd.read_parquet(attention_dl.OUT / "youtube_stats.parquet")
    assert len(st[st["video_id"] == "v1"]) == 2 and st["fetched_at"].notna().all()
    assert len(pd.read_parquet(attention_dl.OUT / "youtube_videos.parquet")) == 2
    patch(Router([("/search", http_error(403, '{"error":{"errors":[{"reason":"quotaExceeded"}]}}'))]))
    msg = attention_dl.youtube(["a"])
    assert msg and "quota" in msg
    os.environ.pop("YOUTUBE_API_KEY")

    # reddit
    os.environ.pop("REDDIT_CLIENT_ID", None)
    try:
        attention_dl.reddit()
        raise AssertionError
    except SystemExit:
        pass
    attention_dl.save_reddit(attention_dl.reddit_rows(FakeReddit(1)), T("2020-01-02 08:00", tz=config.TZ))
    attention_dl.reddit(client=FakeReddit(5))
    attention_dl.reddit(client=FakeReddit(50))       # same day: snapshot replaced
    posts = pd.read_parquet(attention_dl.OUT / "reddit_posts.parquet")
    snaps = pd.read_parquet(attention_dl.OUT / "reddit_snapshots.parquet")
    assert len(posts) == 3 and "score" not in posts.columns
    assert len(snaps[snaps["id"] == "p0"]) == 2 and snaps["score"].max() == 50

    # google news into the shared ticker_news table
    news = config.NEWS / "ticker_news.parquet"
    massive = pd.DataFrame({"ts": pd.to_datetime(["2026-10-20 14:00"], utc=True).tz_convert(config.TZ),
                            "ticker": ["NVDA"], "title": ["t"], "description": ["d"], "publisher": ["p"],
                            "url": ["https://m/1"], "tickers": ["NVDA"], "date": [T("2026-10-20")]})
    massive.to_parquet(news, index=False)
    patch(Router([("news.google.com", fx("gnews.xml"))]))
    attention_dl.gnews(["bitcoin", "stock market"])                 # same feed twice: url dedup across queries
    n1 = pd.read_parquet(news)
    g = n1[n1["ticker"].str.startswith("NEWS:")]
    assert len(g) == 3 and g["url"].is_unique and (n1["ticker"] == "NVDA").sum() == 1
    assert str(n1["ts"].dt.tz) == config.TZ
    assert (g["available"].values == research_dl.available_from_ts(g["ts"]).values).all()
    assert not g["title"].str.endswith(" - Bloomberg.com").any()
    attention_dl.gnews(["bitcoin"])
    assert len(pd.read_parquet(news)) == len(n1)


def main():
    real_get = http.get
    try:
        check_available_helpers()
        check_research()
        check_openalex()
        check_biotech()
        check_attention()
    finally:
        http.get = real_get
    print("ok")


if __name__ == "__main__":
    main()
