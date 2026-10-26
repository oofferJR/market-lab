"""Research papers with full text: search several sources, download PDFs / arXiv LaTeX,
extract text, store one row per paper with a point-in-time first-seen date, and keep a
local BM25 full-text index so `lab.alpha.literature` can find and read papers offline.

Sources (all keyless; keys only raise rate limits):
  arxiv      export.arxiv.org API (q-fin, stat, econ categories), 1 call / 3 s
  s2         Semantic Scholar Graph API paper search. SEMANTIC_SCHOLAR_API_KEY optional
             (free, semanticscholar.org/product/api). Keyless calls share one global pool
             and often get HTTP 429; we try once with backoff and move on.
  openalex   via lab.data.openalex_dl (OPENALEX_API_KEY optional; keyless ~100 calls/day/IP)
  ssrn       abstract pages papers.ssrn.com/sol3/papers.cfm?abstract_id=N (1 req / 3 s, cached).
             As of 2026-10 SSRN serves a Cloudflare bot challenge (HTTP 403) to scripts; we
             never try to get around it and fall back to Crossref metadata for SSRN DOIs
             (10.2139/ssrn.N), which also gives SSRN keyword search (`crossref` source).
  nber       nber.org search API + paper pages (citation_* meta, exact issue date, PDF link)
  feeds      Fed FEDS papers and FEDS notes, BIS working papers, ECB working papers (RSS),
             NY Fed staff reports (pages sr<N>.html); listing only, filtered by keywords
Full text: arXiv e-print LaTeX source first (cleanest, keeps tables), else the PDF through
`pdftotext` when installed, else the pure-python reader in lab.data.pdftext (limits there).
PDFs/e-prints are cached under data/raw/papers/<source>/<id>.(pdf|eprint).

Table research/papers_full.parquet (one row per paper, upserted on paper_id):
  paper_id (arxiv:1702.07374, ssrn:2089463, nber:w25551, nyfed:sr1100, doi:..., s2:..., fed:<slug>),
  source, title, authors, first_seen_date (earliest public version: arXiv v1, SSRN posting,
  NBER issue date; the pub_date for decay tests), date_source, journal_date, venue, doi,
  url, pdf_url, abstract, text (full text), text_source (latex|pdftotext|python|''), n_pages,
  fetched_at, available (first_seen_date + 1 business day; arXiv: after the 20:00 ET
  announcement), aliases (other ids of the same paper), query.
Re-runs merge: non-empty new fields win, first_seen_date only ever moves earlier, text is
never wiped by a metadata-only refresh. Cross-source duplicates (same DOI, same id via
externalIds, or same title + overlapping authors) are merged into one row.
Index research/papers_index.parquet: (paper_id, field t|a|x, term, tf, dl); BM25 in DuckDB
(the DuckDB `fts` extension needs a download, so this works offline instead).

    python -m lab.data.papers_dl search "time series momentum" --k 20 --fulltext 3
    python -m lab.data.papers_dl get arxiv:1702.07374 ssrn:2089463 nber:w25551
    python -m lab.data.papers_dl local "overnight returns"     # offline index only
    python -m lab.data.papers_dl import                        # index research/papers + openalex rows
    python -m lab.data.papers_dl refresh                       # saved queries from notes/ideas/*.md
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import warnings
import xml.etree.ElementTree as ET
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from lab import config
from lab.data import http, pdftext, store
from lab.data.research_dl import ATOM, BDAY, _clean, available_from_date, parse_feed

PATH = config.RESEARCH / "papers_full.parquet"
INDEX = config.RESEARCH / "papers_index.parquet"
RAW = config.RAW / "papers"
COLS = ["paper_id", "source", "title", "authors", "first_seen_date", "date_source", "journal_date", "venue",
        "doi", "url", "pdf_url", "abstract", "text", "text_source", "n_pages", "fetched_at", "available",
        "aliases", "query"]
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_CATS = "(cat:q-fin.* OR cat:econ.* OR cat:stat.ME OR cat:stat.AP OR cat:stat.ML)"
S2_API = "https://api.semanticscholar.org/graph/v1/paper"
S2_FIELDS = "paperId,title,abstract,authors,year,publicationDate,venue,externalIds,url,openAccessPdf,journal"
CROSSREF = "https://api.crossref.org/works"
NBER_API = "https://www.nber.org/api/v1/working_page_listing/contentType/working_paper/_/_/search"
SSRN_PAGE = "https://papers.ssrn.com/sol3/papers.cfm"
LIST_FEEDS = {
    "Fed FEDS": "https://www.federalreserve.gov/feeds/feds.xml",
    "Fed FEDS notes": "https://www.federalreserve.gov/feeds/feds_notes.xml",
    "Fed IFDP": "https://www.federalreserve.gov/feeds/ifdp.xml",
    "BIS working papers": "https://www.bis.org/doclist/wppubls.rss",
    "ECB working papers": "https://www.ecb.europa.eu/rss/wppub.html",
}
HOSTS = {"federalreserve.gov": "fed", "newyorkfed.org": "nyfed", "bis.org": "bis", "ecb.europa.eu": "ecb",
         "nber.org": "nber", "ssrn.com": "ssrn", "arxiv.org": "arxiv"}
STOP = set("""a an and are as at be been but by can do does for from has have how if in into is it its of on or
our that the their there these this to was we were what when which while with within without than then so such
not no paper study show shows find finds using use used based new evidence results result approach also
via among between over under more most less after before during per each both other""".split())


# ------------------------------------------------------------------ ids and dates

def norm_doi(doi) -> str:
    d = str(doi or "").strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    return d if d.startswith("10.") else ""


def id_from_doi(doi) -> str:
    d = norm_doi(doi)
    if not d:
        return ""
    for pat, fmt in ((r"10\.2139/ssrn\.(\d+)", "ssrn:{}"), (r"10\.3386/(w\d+)", "nber:{}"),
                     (r"10\.48550/arxiv\.(.+)", "arxiv:{}"), (r"10\.59576/(sr)\.(\d+)", "nyfed:{}{}")):
        m = re.fullmatch(pat, d)
        if m:
            return fmt.format(*m.groups())
    return f"doi:{d}"


def arxiv_id(s: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", s or "")
    return m.group(1) if m else ""


def id_from_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    if "doi.org/" in u:
        return id_from_doi(u)
    if "arxiv.org" in u and arxiv_id(u):
        return "arxiv:" + arxiv_id(u)
    m = re.search(r"ssrn\.com/(?:abstract=|sol3/papers\.cfm\?abstract_id=)(\d+)", u)
    if m:
        return f"ssrn:{m.group(1)}"
    m = re.search(r"nber\.org/(?:papers|system/files/working_papers/w\d+)/(w\d+)", u)
    if m:
        return f"nber:{m.group(1)}"
    m = re.search(r"newyorkfed\.org/.*staff_reports/(sr\d+)", u)
    if m:
        return f"nyfed:{m.group(1)}"
    m = re.search(r"openalex\.org/(W\d+)", u)
    if m:
        return f"openalex:{m.group(1)}"
    host = re.sub(r"^www\.", "", u.split("/")[2]) if "//" in u else ""
    for h, p in HOSTS.items():
        if host.endswith(h):
            seg = re.sub(r"\.(htm|html|pdf|aspx?)$", "", u.rstrip("/").split("/")[-1].split("?")[0])
            return f"{p}:{seg[:90]}"
    return "url:" + hashlib.sha1(u.encode()).hexdigest()[:12]


def resolve_id(ref: str) -> str:
    """Accept anything a human pastes: 'arxiv:1702.07374', '1702.07374v2', a DOI, an SSRN/NBER/
    arXiv URL, 'ssrn 2089463', 'w25551' -> canonical paper_id."""
    r = (ref or "").strip()
    if re.match(r"^(arxiv|ssrn|nber|nyfed|doi|s2|openalex|fed|bis|ecb|url):", r, re.I):
        p, rest = r.split(":", 1)
        p = p.lower()
        if p == "arxiv":
            return "arxiv:" + (arxiv_id(rest) or rest)
        if p == "doi":
            return id_from_doi(rest) or r
        return f"{p}:{rest.strip()}"
    if r.startswith("http"):
        return id_from_url(r)
    if norm_doi(r):
        return id_from_doi(r)
    if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", r):
        return "arxiv:" + arxiv_id(r)
    m = re.fullmatch(r"(?:nber\s*)?(w\d{3,6})", r, re.I)
    if m:
        return "nber:" + m.group(1).lower()
    m = re.fullmatch(r"ssrn\s*[: ]?\s*(\d+)", r, re.I)
    if m:
        return "ssrn:" + m.group(1)
    return r


def _arxiv_month_end(aid: str):
    m = re.match(r"(\d{2})(\d{2})\.", aid or "") or re.search(r"/(\d{2})(\d{2})\d{3}$", aid or "")
    if not m or not 1 <= int(m.group(2)) <= 12:
        return None
    yy = int(m.group(1))
    return pd.Timestamp(year=2000 + yy if yy < 90 else 1900 + yy, month=int(m.group(2)), day=1) + pd.offsets.MonthEnd(0)


def _date(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return pd.NaT
    s = str(v).strip().replace("/", "-")
    if re.fullmatch(r"\d{4}", s):                        # year only -> last day (upper bound)
        return pd.Timestamp(f"{s}-12-31")
    if re.fullmatch(r"\d{4}-\d{1,2}", s):
        return pd.Timestamp(s + "-01") + pd.offsets.MonthEnd(0)
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{4})", s)            # "February 2019" -> month end
    if m:
        t = pd.to_datetime(f"1 {m.group(1)} {m.group(2)}", errors="coerce")
        return t + pd.offsets.MonthEnd(0) if pd.notna(t) else pd.NaT
    t = pd.to_datetime(s, errors="coerce", utc=True)
    return t.tz_convert(None).normalize() if pd.notna(t) else pd.NaT


def _crossref_date(parts) -> tuple:
    """Crossref {'date-parts': [[y, m, d]]} -> (Timestamp upper bound, precision)."""
    try:
        p = (parts or {}).get("date-parts", [[None]])[0]
    except Exception:
        return pd.NaT, ""
    if not p or p[0] is None:
        return pd.NaT, ""
    if len(p) >= 3:
        return pd.Timestamp(year=p[0], month=p[1], day=p[2]), "day"
    if len(p) == 2:
        return pd.Timestamp(year=p[0], month=p[1], day=1) + pd.offsets.MonthEnd(0), "month"
    return pd.Timestamp(year=p[0], month=12, day=31), "year"


def arxiv_available(ts_utc) -> pd.Timestamp:
    """arXiv: submitted before 14:00 ET on a weekday -> announced 20:00 ET that day -> usable
    at the next session's open; later submissions go out a business day later."""
    ny = pd.Timestamp(ts_utc).tz_convert(config.TZ).tz_localize(None)
    d = ny.normalize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        announced = d if (ny - d < pd.Timedelta(hours=14) and d.dayofweek < 5) else d + BDAY
        return announced + BDAY


def _rec(**kw) -> dict:
    r = {c: None for c in COLS}
    r.update(kw)
    return r


# ------------------------------------------------------------------ HTML landing pages

class _Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta, self.pdfs, self.title, self._in_title = {}, [], "", False
        self.blocks, self._cls, self._buf = {}, [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta":
            k = (a.get("name") or a.get("property") or "").lower()
            if k and a.get("content") is not None:
                self.meta.setdefault(k, []).append(unescape(a["content"]).strip())
        elif tag == "a" and (a.get("href") or "").lower().split("?")[0].endswith(".pdf"):
            self.pdfs.append(a["href"])
        elif tag == "title":
            self._in_title = True
        if tag in ("div", "section"):
            cls = a.get("class") or ""
            self._cls.append(cls)
            if any(c in cls for c in ("page-header__intro-inner", "ts-article-text", "ts-contact-info",
                                      "ts-article-title", "abstract-text")):
                self._buf.append([cls, []])

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in ("div", "section") and self._cls:
            cls = self._cls.pop()
            if self._buf and self._buf[-1][0] == cls:
                c, parts = self._buf.pop()
                self.blocks.setdefault(c, []).append(re.sub(r"\s+", " ", "".join(parts)).strip())

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        for b in self._buf:
            b[1].append(data)


def parse_landing(html: bytes | str, url: str = "") -> dict:
    """Generic paper landing page (Highwire citation_* meta used by SSRN, NBER, journals;
    plus NBER/NY Fed layout blocks) -> title, authors, date, pdf_url, abstract, doi."""
    p = _Meta()
    p.feed(html.decode("utf-8", "ignore") if isinstance(html, bytes) else html)
    m = lambda k: (p.meta.get(k) or [""])[0]
    title = m("citation_title") or m("og:title") or m("dc.title") or p.title.strip()
    authors = ", ".join(p.meta.get("citation_author", []) or p.meta.get("dc.creator", []))
    date, src = pd.NaT, ""
    for k in ("citation_online_date", "citation_publication_date", "citation_date", "dc.date",
              "article:published_time"):
        if m(k):
            date, src = _date(m(k)), k
            if pd.notna(date):
                break
    abstract = m("citation_abstract") or ""
    for cls, texts in p.blocks.items():
        if "page-header__intro-inner" in cls or "abstract-text" in cls:
            abstract = abstract or max(texts, key=len)
    ts_title = next((t[0] for c, t in p.blocks.items() if "ts-article-title" in c), "")
    if ts_title:                                                # NY Fed staff report layout
        title = ts_title
        info = next((t[0] for c, t in p.blocks.items() if "ts-contact-info" in c), "")
        mm = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})", info)
        if mm and pd.isna(date):
            date, src = _date(f"{mm.group(1)} {mm.group(2)}"), "month_end"
        arts = next((t for c, t in p.blocks.items() if "ts-article-text" in c), [])
        for t in arts:
            if t.startswith("Authors:") and not authors:
                authors = re.sub(r",?\s+and\s+", ", ", t.split(":", 1)[1]).strip(" ,")
            elif len(t) > len(abstract) and not t.startswith("Authors:"):
                abstract = t
    if not abstract:
        abstract = m("description") if len(m("description")) > 200 else ""
    pdf = m("citation_pdf_url") or (p.pdfs[0] if p.pdfs else "")
    if pdf and pdf.startswith("/") and url:
        pdf = "/".join(url.split("/")[:3]) + pdf
    return {"title": _clean(title), "authors": authors, "date": date, "date_source": src, "pdf_url": pdf,
            "abstract": _clean(abstract), "doi": norm_doi(m("citation_doi"))}


# ------------------------------------------------------------------ sources

def parse_arxiv(raw: bytes, query: str = "") -> list[dict]:
    out = []
    for e in ET.fromstring(raw).findall(f"{ATOM}entry"):
        aid = arxiv_id(e.findtext(f"{ATOM}id") or "")
        if not aid:
            continue
        ts = pd.Timestamp(e.findtext(f"{ATOM}published"))
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        jref = e.findtext("{http://arxiv.org/schemas/atom}journal_ref") or ""
        doi = e.findtext("{http://arxiv.org/schemas/atom}doi") or ""
        yr = re.search(r"\((\d{4})\)|\b(19|20)\d{2}\b", jref)
        out.append(_rec(paper_id=f"arxiv:{aid}", source="arxiv", title=_clean(e.findtext(f"{ATOM}title")),
                        authors=", ".join(a.findtext(f"{ATOM}name", "") for a in e.findall(f"{ATOM}author")),
                        first_seen_date=ts.tz_convert(config.TZ).tz_localize(None).normalize(),
                        date_source="arxiv_v1", journal_date=_date(yr.group(0).strip("()")) if yr else pd.NaT,
                        venue=jref or "arXiv", doi=norm_doi(doi), url=f"https://arxiv.org/abs/{aid}",
                        pdf_url=f"https://arxiv.org/pdf/{aid}", abstract=_clean(e.findtext(f"{ATOM}summary")),
                        available=arxiv_available(ts), aliases=(id_from_doi(doi) if doi else ""), query=query))
    return out


def keywords(text: str, n: int = 6) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", (text or "").lower()) if w not in STOP and len(w) > 2]
    return list(dict.fromkeys(words))[:n]


def search_arxiv(query: str, k: int = 20) -> list[dict]:
    terms = keywords(query, 4)
    if not terms:
        return []
    out = []
    for tset in (terms, terms[:2]):
        q = " AND ".join(f'all:"{t}"' for t in tset) + f" AND {ARXIV_CATS}"
        raw = http.get(ARXIV_API, params={"search_query": q, "start": 0, "max_results": k, "sortBy": "relevance"},
                       min_interval=3.1, timeout=90, retries=2)
        out = parse_arxiv(raw, query)
        if out or len(tset) <= 2:
            break
    return out


def arxiv_by_id(aids: list[str]) -> list[dict]:
    raw = http.get(ARXIV_API, params={"id_list": ",".join(aids), "max_results": len(aids)}, min_interval=3.1,
                   timeout=90, retries=2)
    return parse_arxiv(raw)


def parse_s2(res: dict, query: str = "") -> list[dict]:
    out = []
    for p in res.get("data", []) if "data" in res else [res]:
        if not p or not p.get("title"):
            continue
        ext = p.get("externalIds") or {}
        aid, doi = ext.get("ArXiv") or "", norm_doi(ext.get("DOI"))
        pid = f"arxiv:{aid}" if aid else (id_from_doi(doi) if doi else f"s2:{p.get('paperId')}")
        cands = []
        if p.get("publicationDate"):
            cands.append((_date(p["publicationDate"]), "s2_publication_date"))
        elif p.get("year"):
            cands.append((_date(str(p["year"])), "s2_year_end"))
        if aid and _arxiv_month_end(aid) is not None:
            cands.append((_arxiv_month_end(aid), "arxiv_month_end"))
        cands = [c for c in cands if pd.notna(c[0])]
        fs, src = min(cands, key=lambda c: c[0]) if cands else (pd.NaT, "")
        jr = p.get("journal") or {}
        out.append(_rec(paper_id=pid, source="s2", title=_clean(p.get("title")),
                        authors=", ".join(a.get("name", "") for a in (p.get("authors") or [])[:8]),
                        first_seen_date=fs, date_source=src,
                        journal_date=_date(p.get("publicationDate")) if jr.get("name") else pd.NaT,
                        venue=jr.get("name") or p.get("venue") or "", doi=doi,
                        url=p.get("url") or "", pdf_url=((p.get("openAccessPdf") or {}).get("url") or ""),
                        abstract=_clean(p.get("abstract")), query=query,
                        aliases=",".join(x for x in {f"s2:{p.get('paperId')}", id_from_doi(doi) if doi else ""} if x and x != pid)))
    return out


def _s2_headers():
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    return {"x-api-key": key} if key else {}


def search_s2(query: str, k: int = 20) -> list[dict]:
    key = bool(_s2_headers())
    raw = http.get(f"{S2_API}/search", params={"query": query, "limit": min(k, 100), "fields": S2_FIELDS},
                   headers=_s2_headers(), min_interval=1.05 if key else 3.0, timeout=60, retries=3 if key else 2)
    return parse_s2(json.loads(raw), query)


def search_openalex(query: str, k: int = 20) -> list[dict]:
    from lab.data import openalex_dl as OA
    key = os.environ.get("OPENALEX_API_KEY")
    rows = OA.fetch(query, 1950, max_results=k, key=key, budget=OA.Budget(None if key else 1))
    out = []
    for r in rows:
        doi = norm_doi(r.get("doi"))
        pid = id_from_doi(doi) if doi else f"openalex:{r['openalex_id'].rsplit('/', 1)[-1]}"
        out.append(_rec(paper_id=pid, source="openalex", title=r["title"], authors=r["authors"],
                        first_seen_date=_date(r["first_seen_date"]), date_source="openalex:" + (r["date_source"] or ""),
                        journal_date=_date(r["publication_date"]), venue=r.get("venue") or "", doi=doi,
                        url=r["url"], abstract=r["summary"], query=query,
                        aliases=f"openalex:{r['openalex_id'].rsplit('/', 1)[-1]}" if doi else ""))
    return out


def parse_crossref(item: dict, query: str = "") -> dict:
    doi = norm_doi(item.get("DOI"))
    cands = []
    for k in ("posted", "created", "published", "issued", "published-online"):
        d, prec = _crossref_date(item.get(k))
        if pd.notna(d):
            cands.append((d, f"crossref_{k}_{prec}"))
    fs, src = min(cands, key=lambda c: c[0]) if cands else (pd.NaT, "")
    pid = id_from_doi(doi)
    url = (item.get("resource") or {}).get("primary", {}).get("URL") or item.get("URL") or ""
    if pid.startswith("ssrn:"):
        url = f"https://papers.ssrn.com/sol3/papers.cfm?abstract_id={pid[5:]}"
    return _rec(paper_id=pid, source="crossref", title=_clean(" ".join(item.get("title") or [])),
                authors=", ".join(" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in (item.get("author") or [])[:8]),
                first_seen_date=fs, date_source=src, venue=" ".join(item.get("container-title") or []),
                doi=doi, url=url, abstract=_clean(item.get("abstract")), query=query)


def search_crossref_ssrn(query: str, k: int = 20) -> list[dict]:
    raw = http.get(CROSSREF, params={"query": query, "filter": "prefix:10.2139", "rows": min(k, 50),
                                     "select": "DOI,title,author,created,posted,published,issued,abstract,URL,container-title"},
                   min_interval=1.0, timeout=60, retries=2)
    return [parse_crossref(it, query) for it in json.loads(raw)["message"].get("items", [])]


def crossref_work(doi: str) -> dict | None:
    raw = http.get(f"{CROSSREF}/{norm_doi(doi)}", min_interval=1.0, timeout=60, retries=2, ok404=True)
    return parse_crossref(json.loads(raw)["message"]) if raw else None


def ssrn(abstract_id: str) -> dict | None:
    """SSRN abstract page (polite: 1 req / 3 s, cached 30 days); Crossref metadata when the
    page is blocked (Cloudflare challenge) or unparseable."""
    aid = re.sub(r"\D", "", str(abstract_id))
    url = f"{SSRN_PAGE}?abstract_id={aid}"
    rec = None
    try:
        html = http.get(SSRN_PAGE, params={"abstract_id": aid}, min_interval=3.0, retries=1, timeout=60,
                        cache=RAW / "ssrn" / f"{aid}.html", max_age_days=30)
        meta = parse_landing(html, url)
        if meta["title"] and "just a moment" not in meta["title"].lower():
            rec = _rec(paper_id=f"ssrn:{aid}", source="ssrn", title=meta["title"], authors=meta["authors"],
                       first_seen_date=meta["date"], date_source="ssrn:" + meta["date_source"], venue="SSRN",
                       doi=f"10.2139/ssrn.{aid}", url=url, pdf_url=meta["pdf_url"], abstract=meta["abstract"])
    except Exception as e:
        print(f"  ssrn {aid}: page unavailable ({str(e)[:60]}); using Crossref")
    if rec is None:
        rec = crossref_work(f"10.2139/ssrn.{aid}")
    return rec


def parse_nber_search(res: dict, query: str = "") -> list[dict]:
    out = []
    for r in res.get("results", []):
        m = re.search(r"/papers/(w\d+)", r.get("url") or "")
        if not m:
            continue
        w = m.group(1)
        out.append(_rec(paper_id=f"nber:{w}", source="nber", title=_clean(r.get("title")),
                        authors=", ".join(_clean(a) for a in r.get("authors") or []),
                        first_seen_date=_date(r.get("displaydate")), date_source="nber_month_end",
                        venue="NBER Working Paper", doi=f"10.3386/{w}", url=f"https://www.nber.org/papers/{w}",
                        pdf_url=f"https://www.nber.org/system/files/working_papers/{w}/{w}.pdf",
                        abstract=_clean(r.get("abstract")), query=query))
    return out


def search_nber(query: str, k: int = 20) -> list[dict]:
    raw = http.get(NBER_API, params={"q": query, "page": 1, "perPage": min(k, 50)}, min_interval=1.0, timeout=60, retries=2)
    return parse_nber_search(json.loads(raw), query)[:k]


def nber(w: str) -> dict | None:
    w = w.lower() if w.lower().startswith("w") else f"w{w}"
    url = f"https://www.nber.org/papers/{w}"
    meta = parse_landing(http.get(url, min_interval=1.0, timeout=60, retries=2, cache=RAW / "nber" / f"{w}.html",
                                  max_age_days=90), url)
    return _rec(paper_id=f"nber:{w}", source="nber", title=meta["title"], authors=meta["authors"],
                first_seen_date=meta["date"], date_source="nber_issue_date", venue="NBER Working Paper",
                doi=meta["doi"] or f"10.3386/{w}", url=url, pdf_url=meta["pdf_url"], abstract=meta["abstract"])


def nyfed(sr: str) -> dict | None:
    n = re.sub(r"\D", "", sr)
    url = f"https://www.newyorkfed.org/research/staff_reports/sr{n}.html"
    raw = http.get(url, min_interval=1.0, timeout=60, retries=2, ok404=True, cache=RAW / "nyfed" / f"sr{n}.html")
    if not raw:
        return None
    meta = parse_landing(raw, url)
    return _rec(paper_id=f"nyfed:sr{n}", source="nyfed", title=meta["title"], authors=meta["authors"],
                first_seen_date=meta["date"], date_source="nyfed_" + (meta["date_source"] or ""),
                venue="NY Fed Staff Reports", doi=f"10.59576/sr.{n}", url=url, pdf_url=meta["pdf_url"],
                abstract=meta["abstract"])


def parse_listing(name: str, raw: bytes, fetched_at=None) -> list[dict]:
    """Central-bank RSS (via research_dl.parse_feed) -> paper records; PDF link when the feed
    carries one (BIS cb:link) or the link itself is a PDF."""
    fetched_at = fetched_at or pd.Timestamp.now(tz="UTC")
    pdfs = {}
    try:
        root = ET.fromstring(raw)
        for it in root.iter():
            if it.tag.endswith("item"):
                link = (it.findtext("link") or it.findtext("{http://purl.org/rss/1.0/}link") or "").strip()
                pdf = next((e.text.strip() for e in it.iter() if e.text and e.text.strip().lower().endswith(".pdf")), "")
                if link and pdf:
                    pdfs[link] = pdf
    except ET.ParseError:
        pass
    out = []
    for r in parse_feed(name, raw, fetched_at):
        if not r["url"]:
            continue
        ts = pd.Timestamp(r["ts_utc"])
        d = ts.tz_localize(None).normalize() if r["date_only"] else ts.tz_convert(config.TZ).tz_localize(None).normalize()
        title = re.sub(r"^(FEDS Paper|FEDS Notes?|IFDP Paper):\s*", "", r["title"])
        out.append(_rec(paper_id=id_from_url(r["url"]), source=name, title=title, authors=r["authors"],
                        first_seen_date=d, date_source=f"feed_{r['date_source']}", venue=name, url=r["url"],
                        pdf_url=pdfs.get(r["url"]) or (r["url"] if r["url"].lower().endswith(".pdf") else ""),
                        abstract=r["summary"]))
    return out


def listings(query: str | None = None) -> list[dict]:
    out = []
    for name, url in LIST_FEEDS.items():
        try:
            out += parse_listing(name, http.get(url, timeout=60, retries=2))
        except Exception as e:
            print(f"  {name}: {str(e)[:100]}")
    if query:
        kw = keywords(query, 6)
        out = [r for r in out if sum(w in (r["title"] + " " + r["abstract"]).lower() for w in kw) >= max(1, len(kw) // 2)]
    return out


SEARCHERS = {"arxiv": search_arxiv, "s2": search_s2, "openalex": search_openalex,
             "crossref": search_crossref_ssrn, "nber": search_nber}


def search_remote(query: str, k: int = 20, sources=None) -> list[dict]:
    """Every source, failures reported and skipped (no key -> keyless limits apply)."""
    out = []
    for name in sources or SEARCHERS:
        try:
            r = SEARCHERS[name](query, k)
            print(f"  {name}: {len(r)}")
            out += r
        except Exception as e:
            print(f"  {name}: skipped ({str(e)[:100]})")
    return out


def lookup(paper_id: str) -> dict | None:
    """Metadata for one paper id from its home source."""
    pid = resolve_id(paper_id)
    p, rest = pid.split(":", 1) if ":" in pid else ("", pid)
    if p == "arxiv":
        r = arxiv_by_id([rest])
        return r[0] if r else None
    if p == "ssrn":
        return ssrn(rest)
    if p == "nber":
        return nber(rest)
    if p == "nyfed":
        return nyfed(rest)
    if p == "doi":
        return crossref_work(rest)
    if p == "s2":
        raw = http.get(f"{S2_API}/{rest}", params={"fields": S2_FIELDS}, headers=_s2_headers(), min_interval=3.0, retries=2)
        r = parse_s2(json.loads(raw))
        return r[0] if r else None
    return None


# ------------------------------------------------------------------ full text

def _cache_path(pid: str, ext: str) -> Path:
    p, rest = pid.split(":", 1) if ":" in pid else ("other", pid)
    return RAW / p / (re.sub(r"[^A-Za-z0-9._-]+", "_", rest)[:120] + ext)


def fulltext(rec: dict) -> dict:
    """Fill text/text_source/n_pages for a record (network; cached). Never raises."""
    pid = rec["paper_id"]
    text, method, n_pages = "", "", None
    try:
        if pid.startswith("arxiv:"):
            aid = pid[6:]
            raw = http.get(f"https://arxiv.org/e-print/{aid}", min_interval=3.1, timeout=120, retries=2,
                           cache=_cache_path(pid, ".eprint"))
            text, method = pdftext.latex_text(raw)
            if len(text) < 2000:
                text, method = "", ""
        pdf_url = rec.get("pdf_url") or ""
        if not text and not pdf_url and rec.get("url") and not pid.startswith("arxiv:"):
            meta = parse_landing(http.get(rec["url"], min_interval=3.0, timeout=60, retries=1), rec["url"])
            pdf_url = meta["pdf_url"]
            rec["pdf_url"] = pdf_url
        if not text and pdf_url:
            host_wait = 3.0 if ("ssrn" in pdf_url or "arxiv" in pdf_url) else 1.0
            path = _cache_path(pid, ".pdf")
            http.get(pdf_url, min_interval=host_wait, timeout=180, retries=2, cache=path)
            text, n_pages, method = pdftext.pdf_text(path)
    except Exception as e:
        print(f"  {pid}: full text unavailable ({str(e)[:80]})")
    if text:
        rec.update(text=text, text_source=method, n_pages=n_pages or rec.get("n_pages"))
    return rec


# ------------------------------------------------------------------ store

def _norm_title(t) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(t or "").lower()))


def _surnames(a) -> set:
    return {x.split()[-1].lower() for x in re.split(r",| and ", str(a or "")) if x.strip()}


def _empty(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or (v is pd.NaT) or (isinstance(v, str) and not v.strip()) \
        or (not isinstance(v, (str, list, dict)) and pd.isna(v))


def _merge(old: dict, new: dict) -> dict:
    out = dict(old)
    for c in COLS:
        if c in ("paper_id", "first_seen_date", "date_source", "available", "aliases", "source"):
            continue
        if c in ("url", "venue") and not _empty(old.get(c)):          # the row keeps its own home link
            continue
        if not _empty(new.get(c)) and not (c == "text" and len(str(new.get(c))) < len(str(old.get(c) or "")) * 0.5):
            out[c] = new[c]
    fo, fn = old.get("first_seen_date"), new.get("first_seen_date")
    if _empty(fo) or (not _empty(fn) and pd.Timestamp(fn) < pd.Timestamp(fo)):
        out["first_seen_date"], out["date_source"], out["available"] = fn, new.get("date_source"), new.get("available")
    elif not _empty(fn) and pd.Timestamp(fn) == pd.Timestamp(fo) and not _empty(new.get("available")):
        a = [x for x in (old.get("available"), new.get("available")) if not _empty(x)]
        out["available"] = max(pd.Timestamp(x) for x in a)
    al = set(filter(None, str(old.get("aliases") or "").split(","))) | set(filter(None, str(new.get("aliases") or "").split(",")))
    if new.get("paper_id") and new["paper_id"] != old["paper_id"]:
        al.add(new["paper_id"])
    al.discard(old["paper_id"])
    out["aliases"] = ",".join(sorted(al))
    if new.get("source") and new["source"] not in str(old.get("source")):
        out["source"] = f"{old.get('source')}+{new['source']}" if old.get("source") else new["source"]
    return out


class _Matcher:
    """Find the stored paper a new record duplicates: id, alias, DOI, then title+authors."""

    def __init__(self, rows: dict):
        self.rows = rows
        self.by_alias, self.by_doi, self.by_title, self.by_word = {}, {}, {}, {}
        for pid, r in rows.items():
            self.add(pid, r)

    def add(self, pid, r):
        for a in str(r.get("aliases") or "").split(","):
            if a:
                self.by_alias[a] = pid
        if r.get("doi"):
            self.by_doi[norm_doi(r["doi"])] = pid
        t = _norm_title(r.get("title"))
        if len(t) >= 12:
            self.by_title.setdefault(t, []).append(pid)
            self.by_word.setdefault(t.split()[0], []).append(pid)

    def find(self, r) -> str | None:
        pid = r["paper_id"]
        if pid in self.rows:
            return pid
        for a in [pid] + str(r.get("aliases") or "").split(","):
            if a and a in self.by_alias:
                return self.by_alias[a]
            if a in self.rows:
                return a
        d = norm_doi(r.get("doi"))
        if d and d in self.by_doi:
            return self.by_doi[d]
        t = _norm_title(r.get("title"))
        if len(t) < 12:
            return None
        sn = _surnames(r.get("authors"))
        fs = r.get("first_seen_date")
        for cand in self.by_title.get(t, []):
            o = self.rows[cand]
            so = _surnames(o.get("authors"))
            if sn and so and len(sn & so) >= min(2, len(sn), len(so)):
                return cand
            if (len(t) >= 25 and (not sn or not so) and not _empty(fs) and not _empty(o.get("first_seen_date"))
                    and abs(pd.Timestamp(fs).year - pd.Timestamp(o["first_seen_date"]).year) <= 1):
                return cand
        if sn and len(t) >= 25:
            for cand in self.by_word.get(t.split()[0], []):
                o = self.rows[cand]
                if sn & _surnames(o.get("authors")) and \
                        difflib.SequenceMatcher(None, t, _norm_title(o.get("title"))).ratio() >= 0.92:
                    return cand
        return None


def load() -> pd.DataFrame:
    if PATH.exists() and PATH.stat().st_size:
        return pd.read_parquet(PATH)
    return pd.DataFrame(columns=COLS)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLS:
        if c not in df:
            df[c] = None
    for c in ("first_seen_date", "journal_date", "available"):
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ns]")
    miss = df["available"].isna() & df["first_seen_date"].notna()
    if miss.any():
        df.loc[miss, "available"] = available_from_date(df.loc[miss, "first_seen_date"]).values
    with warnings.catch_warnings():                          # never usable before first_seen + 1 bday
        warnings.simplefilter("ignore")
        floor = df["first_seen_date"] + BDAY
    late = df["first_seen_date"].notna() & (df["available"] < floor)
    df.loc[late, "available"] = floor[late]
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], errors="coerce", utc=True).dt.tz_convert(config.TZ)
    df["n_pages"] = pd.to_numeric(df["n_pages"], errors="coerce").astype("Int64")
    for c in ("source", "title", "authors", "date_source", "venue", "doi", "url", "pdf_url", "abstract", "text",
              "text_source", "aliases", "query"):
        df[c] = df[c].where(df[c].notna(), "").astype(str)
    return df[COLS]


def save(records: list[dict]) -> pd.DataFrame:
    """Merge records into papers_full (dedupe across sources), reindex the touched papers."""
    if not records:
        return load()
    old = load()
    rows = {r["paper_id"]: r for r in old.to_dict("records")}
    match = _Matcher(rows)
    now = pd.Timestamp.now(tz=config.TZ)
    touched = set()
    for r in records:
        if not r.get("paper_id") or not (r.get("title") or r.get("text")):
            continue
        r = {**_rec(), **r}
        r["fetched_at"] = r.get("fetched_at") or now
        tgt = match.find(r)
        if tgt is None:
            rows[r["paper_id"]] = r
            match.rows = rows
            match.add(r["paper_id"], r)
            touched.add(r["paper_id"])
        else:
            rows[tgt] = _merge(rows[tgt], r)
            match.add(tgt, rows[tgt])
            touched.add(tgt)
    df = _finish(pd.DataFrame(list(rows.values())))
    out = store.upsert(PATH, df[df["paper_id"].isin(touched)], keys=["paper_id"], sort=["first_seen_date"])
    reindex(out[out["paper_id"].isin(touched)])
    return out


def import_lake() -> pd.DataFrame:
    """Bring the metadata already in the lake (research/papers: arXiv q-fin, NBER, FEDS, BIS...;
    research/openalex) into papers_full so the local index covers them. Press releases and
    speeches are skipped (not papers)."""
    recs = []
    oa = config.RESEARCH / "openalex.parquet"
    if oa.exists():
        for r in pd.read_parquet(oa).to_dict("records"):
            doi = norm_doi(r.get("doi"))
            oid = f"openalex:{str(r['openalex_id']).rsplit('/', 1)[-1]}"
            recs.append(_rec(paper_id=id_from_doi(doi) if doi else oid, source="openalex", title=r.get("title"),
                             authors=r.get("authors"), first_seen_date=_date(r.get("date")),
                             date_source="openalex:" + str(r.get("date_source") or ""),
                             journal_date=_date(r.get("publication_date")), venue=r.get("venue") or "", doi=doi,
                             url=r.get("url"), abstract=r.get("summary"), aliases=oid if doi else "",
                             available=r.get("available")))
    rp = config.RESEARCH / "papers.parquet"
    if rp.exists():
        df = pd.read_parquet(rp)
        df = df[df["source"].str.contains(r"arXiv|NBER|FEDS|IFDP|working paper|Liberty Street|bulletin", case=False, na=False)]
        for r in df.to_dict("records"):
            url = str(r.get("url") or "")
            recs.append(_rec(paper_id=id_from_url(url), source="lake:" + str(r.get("source")), title=r.get("title"),
                             authors=r.get("authors"), first_seen_date=_date(r.get("date")),
                             date_source="lake:" + str(r.get("date_source") or ""), venue=r.get("source"),
                             url=url, abstract=r.get("summary"), available=r.get("available"),
                             pdf_url=f"https://arxiv.org/pdf/{arxiv_id(url)}" if "arxiv.org" in url else ""))
    return save(recs)


# ------------------------------------------------------------------ index (BM25, offline)

def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if w in STOP or len(w) < 2 or len(w) > 30:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return out


def _field_terms(text: str, bigrams: bool) -> tuple[dict, int]:
    t = tokens(text)
    tf = {}
    for w in t:
        tf[w] = tf.get(w, 0) + 1
    if bigrams:
        for a, b in zip(t, t[1:]):
            k = f"{a}_{b}"
            tf[k] = tf.get(k, 0) + 1
    return tf, max(len(t), 1)


def reindex(df: pd.DataFrame | None = None):
    """(Re)build index rows for the papers in df (all papers when None)."""
    full = df is None
    df = load() if full else df
    rows = []
    for r in df.itertuples(index=False):
        for field, text, bi in (("t", r.title, True), ("a", r.abstract, True), ("x", r.text, False)):
            if not text:
                continue
            tf, dl = _field_terms(text, bi)
            rows += [(r.paper_id, field, w, n, dl) for w, n in tf.items()]
    new = pd.DataFrame(rows, columns=["paper_id", "field", "term", "tf", "dl"])
    if not full and INDEX.exists() and INDEX.stat().st_size:
        old = pd.read_parquet(INDEX)
        new = pd.concat([old[~old["paper_id"].isin(set(df["paper_id"]))], new], ignore_index=True)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(INDEX, index=False)


def search_local(query: str, k: int = 10) -> pd.DataFrame:
    """BM25 (k1 1.2, b 0.75) over title x3, abstract x2, text x1 (+ bigrams in title/abstract).
    `matched` = share of query words found in the paper's title or abstract."""
    q = tokens(query)
    terms = list(dict.fromkeys(q + [f"{a}_{b}" for a, b in zip(q, q[1:])]))
    if not terms or not INDEX.exists() or not PATH.exists():
        return pd.DataFrame(columns=["paper_id", "score", "matched", "title", "first_seen_date", "source", "url", "has_text"])
    import duckdb
    con = duckdb.connect()
    sql = f"""
    WITH idx AS (SELECT * FROM read_parquet('{INDEX.as_posix()}')),
    q AS (SELECT unnest(?::VARCHAR[]) AS term),
    n AS (SELECT field, count(*) AS N, avg(dl) AS avgdl FROM (SELECT DISTINCT paper_id, field, dl FROM idx) GROUP BY field),
    hits AS (SELECT i.* FROM idx i JOIN q USING (term)),
    df AS (SELECT field, term, count(*) AS df FROM hits GROUP BY ALL),
    w AS (SELECT * FROM (VALUES ('t', 3.0), ('a', 2.0), ('x', 1.0)) v(field, w)),
    s AS (
      SELECT h.paper_id,
             sum(w.w * ln(1 + (n.N - df.df + 0.5) / (df.df + 0.5)) * h.tf * 2.2 / (h.tf + 1.2 * (0.25 + 0.75 * h.dl / n.avgdl))) AS score,
             count(DISTINCT CASE WHEN h.field IN ('t', 'a') AND h.term NOT LIKE '%\\_%' ESCAPE '\\' THEN h.term END) AS m
      FROM hits h JOIN df USING (field, term) JOIN n USING (field) JOIN w USING (field)
      GROUP BY 1)
    SELECT s.paper_id, s.score, s.m / {max(len(set(q)), 1)}::DOUBLE AS matched, p.title, p.first_seen_date,
           p.source, p.url, length(p.text) > 0 AS has_text
    FROM s JOIN read_parquet('{PATH.as_posix()}') p USING (paper_id)
    ORDER BY s.score DESC LIMIT {int(k)}"""
    return con.execute(sql, [terms]).df()


def get(paper_id: str) -> dict | None:
    pid = resolve_id(paper_id)
    df = load()
    if df.empty:
        return None
    hit = df[df["paper_id"] == pid]
    if hit.empty:
        hit = df[df["aliases"].str.split(",").apply(lambda a: pid in a)]
    return hit.iloc[0].to_dict() if len(hit) else None


def ensure(paper_id: str, text: bool = True, remote: bool = True) -> dict | None:
    """Stored row for a paper, fetching metadata and full text when missing (remote=True)."""
    rec = get(paper_id)
    if rec is None and remote:
        try:
            m = lookup(paper_id)
        except Exception as e:
            print(f"  {paper_id}: lookup failed ({str(e)[:80]})")
            m = None
        if m:
            save([m])
            rec = get(m["paper_id"])
    if rec is not None and remote and re.search(r"month_end|year", str(rec.get("date_source"))) \
            and rec["paper_id"].split(":")[0] in ("nber", "nyfed", "ssrn"):
        try:                                       # exact date from the paper page (merge keeps the earliest)
            m = lookup(rec["paper_id"])
            if m:
                save([m])
                rec = get(rec["paper_id"])
        except Exception as e:
            print(f"  {rec['paper_id']}: page lookup failed ({str(e)[:60]})")
    if rec is not None and text and remote and not rec.get("text"):
        rec = fulltext(dict(rec))
        if rec.get("text"):
            save([rec])
            rec = get(rec["paper_id"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("search")
    s.add_argument("query", nargs="+")
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--sources", default=",".join(SEARCHERS))
    s.add_argument("--fulltext", type=int, default=0, help="download full text for the top N local hits")
    g = sub.add_parser("get")
    g.add_argument("ids", nargs="+")
    lo = sub.add_parser("local")
    lo.add_argument("query", nargs="+")
    lo.add_argument("--k", type=int, default=10)
    sub.add_parser("import")
    sub.add_parser("reindex")
    sub.add_parser("listings")
    r = sub.add_parser("refresh")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--fulltext", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "search":
        q = " ".join(a.query)
        out = save(search_remote(q, a.k, a.sources.split(",")))
        hits = search_local(q, max(a.k, a.fulltext))
        for pid in hits["paper_id"].head(a.fulltext):
            ensure(pid)
        print(f"papers_full: {len(out):,} papers")
        print(search_local(q, a.k)[["paper_id", "score", "matched", "first_seen_date", "title"]].to_string(index=False))
    elif a.cmd == "get":
        for pid in a.ids:
            rec = ensure(pid)
            print(f"{pid}: " + (f"{rec['title'][:80]} | first seen {rec['first_seen_date']} | text {len(rec['text']):,} chars"
                                if rec else "not found"))
    elif a.cmd == "local":
        print(search_local(" ".join(a.query), a.k).to_string(index=False))
    elif a.cmd == "import":
        print(f"papers_full: {len(import_lake()):,} papers")
    elif a.cmd == "reindex":
        reindex()
        print("index rebuilt")
    elif a.cmd == "listings":
        print(f"papers_full: {len(save(listings())):,} papers")
    elif a.cmd == "refresh":
        from lab.alpha import literature
        print(literature.refresh_saved_queries(k=a.k, fulltext=a.fulltext))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
