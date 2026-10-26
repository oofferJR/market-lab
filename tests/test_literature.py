"""Research-paper engine, offline on saved real payloads (tests/fixtures/lit/):
arXiv API search, arXiv PDF + LaTeX e-print of 1702.07374, Crossref SSRN search + work,
NBER search API + paper page, NY Fed staff report page, Fed FEDS and BIS RSS, the real
Semantic Scholar 429 body (plus a documented-shape S2 response, see its _note).

Covers parsing, first_seen/available dates, PDF and LaTeX text extraction, cross-source
dedupe, idempotent re-runs (no duplicates, text never wiped, dates only move earlier), BM25
search, claim extraction with source sentences, prior-work markdown, replication checklist,
saved-query refresh and the agent tools.
Run:  python tests/test_literature.py
"""
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_lit_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
os.environ.pop("SEMANTIC_SCHOLAR_API_KEY", None)
os.environ.pop("OPENALEX_API_KEY", None)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
import requests

from lab import config
from lab.data import http, papers_dl as P, pdftext
from lab.alpha import literature as L
from lab.ai import lit_tools as T

FIX = pathlib.Path(__file__).parent / "fixtures" / "lit"
CALLS = []


def fx(name) -> bytes:
    return (FIX / name).read_bytes()


def fake_get(url, *, params=None, headers=None, min_interval=0.0, retries=4, timeout=60, cache=None, ok404=False,
             max_age_days=None):
    CALLS.append(url)
    if "export.arxiv.org" in url:
        body = fx("arxiv_search.xml")
    elif "arxiv.org/e-print/1702.07374" in url:
        body = fx("arxiv_eprint_1702.07374v1.tar.gz")
    elif "arxiv.org/e-print/" in url:
        raise requests.HTTPError("404")
    elif url.endswith(".pdf") or "/pdf/" in url:
        body = fx("arxiv_1702.07374v1.pdf")
    elif "semanticscholar" in url:
        raise requests.HTTPError("429 " + fx("s2_429.json").decode()[:60])
    elif "api.crossref.org/works/" in url:
        body = fx("crossref_ssrn_2089463.json")
    elif "api.crossref.org" in url:
        body = fx("crossref_ssrn_search.json")
    elif "nber.org/api" in url:
        body = fx("nber_search.json")
    elif "nber.org/papers/" in url:
        body = fx("nber_w18062.html")
    elif "newyorkfed.org" in url:
        body = fx("nyfed_sr1100.html")
    elif "papers.ssrn.com" in url:
        raise requests.HTTPError("403 Cloudflare challenge")
    elif "openalex" in url:
        body = b'{"meta": {"next_cursor": null}, "results": []}'
    elif "federalreserve.gov" in url:
        body = fx("fed_feds.xml")
    elif "bis.org" in url:
        body = fx("bis_wp.rss")
    else:
        raise requests.HTTPError(f"unexpected url {url}")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(body)
    return body


http.get = fake_get

# ---------------------------------------------------------------- ids
assert P.resolve_id("1702.07374v2") == "arxiv:1702.07374"
assert P.resolve_id("https://arxiv.org/abs/1702.07374v1") == "arxiv:1702.07374"
assert P.resolve_id("https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2089463") == "ssrn:2089463"
assert P.resolve_id("10.2139/ssrn.2089463") == "ssrn:2089463"
assert P.resolve_id("https://doi.org/10.3386/w25551") == "nber:w25551"
assert P.resolve_id("w25551") == "nber:w25551"
assert P.resolve_id("10.59576/sr.1100") == "nyfed:sr1100"
assert P.resolve_id("doi:10.1016/J.JFINECO.2011.11.003") == "doi:10.1016/j.jfineco.2011.11.003"

# ---------------------------------------------------------------- source parsers (real payloads)
ax = P.parse_arxiv(fx("arxiv_search.xml"), "time series momentum")
assert [r["paper_id"] for r in ax] == ["arxiv:1702.07374", "arxiv:1904.04912", "arxiv:2406.08742"]
a0 = ax[0]
assert a0["first_seen_date"] == pd.Timestamp("2017-02-07") and a0["date_source"] == "arxiv_v1"
assert a0["available"] == pd.Timestamp("2017-02-08")          # 03:01 ET Tue -> announced 20:00 -> Wed open
assert ax[1]["available"] == pd.Timestamp("2019-04-11")       # 17:06 ET Tue: after 14:00 cutoff -> Thu
assert a0["aliases"] == "doi:10.1016/j.physa.2017.04.139" and "Physica A" in a0["venue"]
assert a0["journal_date"] == pd.Timestamp("2017-12-31")
assert P.arxiv_available(pd.Timestamp("2026-10-23 19:30", tz="UTC")) == pd.Timestamp("2026-10-27")  # Fri 15:30 ET -> Mon ann. -> Tue

cr = [P.parse_crossref(i) for i in json.loads(fx("crossref_ssrn_search.json"))["message"]["items"]]
assert all(r["paper_id"].startswith("ssrn:") for r in cr) and cr[0]["paper_id"] == "ssrn:7010198"
assert cr[0]["first_seen_date"] == pd.Timestamp("2026-07-18") and "overnight" in cr[0]["abstract"].lower()
assert cr[0]["url"].endswith("abstract_id=7010198")
tsmom = P.parse_crossref(json.loads(fx("crossref_ssrn_2089463.json"))["message"])
assert tsmom["paper_id"] == "ssrn:2089463" and tsmom["title"] == "Time Series Momentum"
assert tsmom["first_seen_date"] == pd.Timestamp("2011-12-31") and tsmom["date_source"] == "crossref_published_year"
assert "Pedersen" in tsmom["authors"]

nb = P.parse_nber_search(json.loads(fx("nber_search.json")), "momentum")
assert nb[0]["paper_id"] == "nber:w25551" and nb[0]["first_seen_date"] == pd.Timestamp("2019-02-28")
assert nb[0]["authors"] == "Sina Ehsani, Juhani T. Linnainmaa" and nb[0]["pdf_url"].endswith("w25551.pdf")
pg = P.parse_landing(fx("nber_w18062.html"), "https://www.nber.org/papers/w18062")
assert pg["date"] == pd.Timestamp("2012-05-10") and pg["doi"] == "10.3386/w18062"
assert pg["pdf_url"].endswith("w18062.pdf") and pg["abstract"].startswith("Conventional wisdom")
ny = P.parse_landing(fx("nyfed_sr1100.html"), "https://www.newyorkfed.org/research/staff_reports/sr1100.html")
assert ny["title"] == "The Nonlinear Case Against Leaning Against the Wind"
assert ny["date"] == pd.Timestamp("2024-05-31") and ny["authors"].count(",") == 4
assert ny["pdf_url"] == "https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr1100.pdf"
assert ny["abstract"].startswith("We re-examine")

feds = P.parse_listing("Fed FEDS", fx("fed_feds.xml"))
bis = P.parse_listing("BIS working papers", fx("bis_wp.rss"))
assert len(feds) == 3 and all(r["paper_id"].startswith("fed:") for r in feds)
assert not feds[0]["title"].startswith("FEDS Paper")
assert len(bis) == 3 and bis[0]["paper_id"].startswith("bis:working-paper-1389") and bis[0]["pdf_url"].endswith(".pdf")
assert bis[0]["first_seen_date"] == pd.Timestamp("2026-10-23")

s2 = P.parse_s2(json.loads(fx("s2_search_documented_shape.json")), "tsmom")
assert s2[0]["paper_id"] == "doi:10.1016/j.jfineco.2011.11.003" and s2[0]["journal_date"] == pd.Timestamp("2012-05-01")
assert s2[1]["paper_id"] == "arxiv:1904.04912" and s2[1]["pdf_url"] == "https://arxiv.org/pdf/1904.04912"

# ---------------------------------------------------------------- full text: PDF fallback + LaTeX
txt, npg, method = pdftext.pdf_text(FIX / "arxiv_1702.07374v1.pdf")
assert npg == 11 and method in ("python", "pdftotext"), (npg, method)
for phrase in ("Time series momentum and contrarian effects in the Chinese stock market",
               "covering the period from 1991 to 2015", "Efficient Markets Hypothesis",
               "time series momentum strategy applied to major stock indices"):
    assert phrase in txt.replace("\n", " "), phrase
assert "s tock" not in txt[:2000]                               # no spurious mid-word spaces
tex, m = pdftext.latex_text(fx("arxiv_eprint_1702.07374v1.tar.gz"))
assert m == "latex" and "covering the period from 1991 to 2015" in tex and "S&P 500" in tex
assert "\\begin" not in tex and "\\section" not in tex

# ---------------------------------------------------------------- store: merge, dedupe, idempotence
out = P.save(ax + cr + [tsmom] + nb + feds + bis)
n0 = len(out)
assert out["paper_id"].is_unique and n0 == 3 + 3 + 1 + 3 + 3 + 3, n0
out = P.save(ax + cr + [tsmom] + nb + feds + bis)                # same batch again: no duplicates
assert len(out) == n0
out = P.save(s2)                                                  # S2 copies of known papers merge
assert len(out) == n0, (len(out), n0)
row = out.set_index("paper_id").loc["ssrn:2089463"]
assert "doi:10.1016/j.jfineco.2011.11.003" in row["aliases"]       # journal version merged into SSRN row
assert row["first_seen_date"] == pd.Timestamp("2011-12-31")        # SSRN date (earlier) kept
assert row["journal_date"] == pd.Timestamp("2012-05-01")
r19 = out.set_index("paper_id").loc["arxiv:1904.04912"]
assert r19["first_seen_date"] == pd.Timestamp("2019-04-09") and r19["available"] == pd.Timestamp("2019-04-11")
assert (out["available"] >= out["first_seen_date"] + pd.offsets.BDay(1)).all()

rec = P.fulltext(dict(P.get("arxiv:1702.07374")))                 # e-print LaTeX
assert rec["text_source"] == "latex" and "1991 to 2015" in rec["text"]
P.save([rec])
nbr = P.fulltext(dict(P.get("nber:w25551")))                      # PDF path (served the arXiv PDF bytes)
assert nbr["text_source"] in ("python", "pdftotext") and nbr["n_pages"] == 11
assert (config.RAW / "papers" / "nber" / "w25551.pdf").exists()
assert (config.RAW / "papers" / "arxiv" / "1702.07374.eprint").exists()

later = dict(ax[0], first_seen_date=pd.Timestamp("2018-01-01"), available=pd.Timestamp("2018-01-02"),
             text="", abstract="new abstract wording")
out = P.save([later])                                             # metadata-only refresh, later date
r = out.set_index("paper_id").loc["arxiv:1702.07374"]
assert r["first_seen_date"] == pd.Timestamp("2017-02-07") and r["available"] == pd.Timestamp("2017-02-08")
assert r["text_source"] == "latex" and len(r["text"]) > 20000 and r["abstract"] == "new abstract wording"
earlier = dict(nb[1], first_seen_date=pd.Timestamp("2015-03-02"), available=None, date_source="nber_issue_date")
r = P.save([earlier]).set_index("paper_id").loc["nber:w20984"]
assert r["first_seen_date"] == pd.Timestamp("2015-03-02") and r["available"] == pd.Timestamp("2015-03-03")
assert len(P.load()) == n0

# import of existing lake research rows: press releases skipped, arXiv row merges by id
pd.DataFrame([
    {"source": "arXiv q-fin.ST", "date": pd.Timestamp("2017-02-07"), "available": pd.Timestamp("2017-02-08"),
     "date_source": "arxiv", "title": "Time series momentum and contrarian effects in the Chinese stock market",
     "summary": "x", "authors": "Huai-Long Shi, Wei-Xing Zhou", "url": "http://arxiv.org/abs/1702.07374"},
    {"source": "Fed press releases", "date": pd.Timestamp("2026-10-01"), "available": pd.Timestamp("2026-10-02"),
     "date_source": "published", "title": "Federal Reserve Board announces something", "summary": "",
     "authors": "", "url": "https://www.federalreserve.gov/newsevents/pressreleases/x.htm"},
    {"source": "arXiv q-fin.TR", "date": pd.Timestamp("2025-01-10"), "available": pd.Timestamp("2025-01-14"),
     "date_source": "arxiv", "title": "Overnight drift in equity index futures and dealer hedging",
     "summary": "We study overnight returns of index futures.", "authors": "A. Author", "url": "http://arxiv.org/abs/2501.01234"},
]).to_parquet(config.RESEARCH / "papers.parquet", index=False)
out = P.import_lake()
assert len(out) == n0 + 1 and "arxiv:2501.01234" in set(out["paper_id"])
assert not out["title"].str.contains("announces something").any()
assert out.set_index("paper_id").loc["arxiv:2501.01234", "available"] == pd.Timestamp("2025-01-14")

# ---------------------------------------------------------------- local BM25 search
hits = P.search_local("time series momentum", 5)
assert len(hits) and hits.iloc[0]["paper_id"] in ("ssrn:2089463", "arxiv:1702.07374", "arxiv:1904.04912"), hits
assert hits.iloc[0]["matched"] == 1.0
h2 = P.search_local("overnight anomaly", 5)
assert h2.iloc[0]["paper_id"] in ("ssrn:7010198", "arxiv:2501.01234"), h2

# ---------------------------------------------------------------- find(): local first, remote fill, dedupe
CALLS.clear()
f = L.find("time series momentum", k=2, remote=True)
assert len(f) == 2 and not CALLS, CALLS                            # enough strong local hits: no network
f = L.find("time series momentum", k=10, remote=True)
assert any("export.arxiv.org" in c for c in CALLS) and any("semanticscholar" in c for c in CALLS)
assert f["paper_id"].is_unique and len(P.load()) == n0 + 1          # remote copies merged, nothing duplicated
f_off = L.find("leaning against the wind", k=3, remote=False)
assert f_off.empty or "nyfed" not in " ".join(f_off["paper_id"])

# ---------------------------------------------------------------- claims
c = L.claims("arxiv:1702.07374")
assert c["text_basis"].startswith("full text (latex")
assert c["sample_periods"][0]["start"] == 1991 and c["sample_periods"][0]["end"] == 2015
assert "1991 to 2015" in c["sample_periods"][0]["sentence"]
assert c["markets"][0]["venue"] == "stk:" and any(m["name"] == "non-US markets" for m in c["markets"])
sig = [s["signal"] for s in c["signals"]]
assert "time series momentum" in sig and "contrarian" in sig and "value" not in sig   # 'market value' is not a value signal
assert c["horizons"][0]["horizon"] == "monthly" and c["first_seen_date"] == "2017-02-07"
assert not any(p["start"] == 1964 for p in c["sample_periods"])     # reference list excluded

sents = L._sentences("The strategy earns a Sharpe ratio of 1.23 and an annualized return of 12.5% (t = 3.41). "
                     "The four-factor alpha of 45 basis points per month remains after costs. "
                     "Sharpe ratios fell sharply in 2008. Returns are 0.8% per month net of transaction costs.")
nums = L.extract_numbers(sents)
got = {(n["metric"], n["value"], n["unit"]) for n in nums}
assert ("sharpe", 1.23, "") in got and ("t_stat", 3.41, "") in got and ("annualized_return", 12.5, "%") in got, got
assert ("alpha", 45.0, "bps") in got and ("monthly_return", 0.8, "%") in got, got
assert not any(n["value"] == 2008 for n in nums)
assert all(n["sentence"] and n["confidence"] in ("high", "medium") for n in nums)
ab = L.claims("ssrn:7010198")
assert ab["text_basis"] == "abstract only" and ab["confidence"] != "high"
assert ab["costs"]["mentioned"] and any(m["venue"] and m["venue"].startswith("fut") for m in ab["markets"])
assert L.pub_date_for("ssrn:2089463") == "2011-12-31" and L.pub_date_for("arxiv:1702.07374") == "2017-02-07"

# ---------------------------------------------------------------- prior work, replication, refresh
md = L.prior_work_md("time series momentum", k=3, remote=False)
assert "**Decay test:**" in md and "pub_date=" in md and "first seen **" in md and "](http" in md, md
rt = L.replication_targets("arxiv:1702.07374")
assert "1991-2015" in rt and "overlap" in rt and "## Data coverage" in rt and "- [ ]" in rt

from lab.alpha import dossier as D
D.DIR = pathlib.Path(tempfile.mkdtemp()) / "ideas"
D.INDEX = D.DIR / "INDEX.md"
D.new("Time series momentum in index futures")
rep = L.refresh_saved_queries(k=5, fulltext=1, remote=False)
assert "time-series-momentum-in-index-futures" in rep and "papers" in rep, rep

# ---------------------------------------------------------------- agent tools (markdown)
t1 = T.papers_find("time series momentum", k=5, remote=False)
assert "arxiv:1702.07374" in t1 and "first_seen" in t1
t2 = T.paper_read("arxiv:1702.07374", query="sample period data monthly", max_chars=3000, fetch=False)
assert len(t2) <= 3600 and "**Abstract.**" in t2 and "1991" in t2, len(t2)
t3 = T.paper_claims("arxiv:1702.07374", fetch=False)
assert "sample 1991-2015" in t3 and "Reported numbers" in t3
t4 = T.prior_work("time series momentum", k=2, remote=False)
assert "Decay test" in t4
t5 = T.paper_read("nyfed:sr9999", fetch=False)
assert t5.startswith("unknown paper")
assert "Replication targets" in T.paper_replication("arxiv:1702.07374")

# metadata lookup through the SSRN path: page blocked (403) -> Crossref fallback
CALLS.clear()
rec = P.lookup("ssrn:2089463")
assert rec["paper_id"] == "ssrn:2089463" and any("papers.ssrn.com" in u for u in CALLS) and any("crossref" in u for u in CALLS)
assert P.lookup("nyfed:sr1100")["first_seen_date"] == pd.Timestamp("2024-05-31")

print("ok")
