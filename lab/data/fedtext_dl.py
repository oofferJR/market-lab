"""Federal Reserve text with exact release timestamps: FOMC statements, minutes, SEP releases,
press-conference transcripts, Beige Books, speeches and testimony (federalreserve.gov, free).

    python -m lab.data.fedtext_dl                     # new documents only (incremental)
    python -m lab.data.fedtext_dl --since 2006-01-01  # backfill (~2,000 pages, ~20 min, cached)
    python -m lab.data.fedtext_dl --types statement minutes --since 2015

Timestamps (verified live 2026-10-25):
  * /json/ne-press.json, /json/ne-speeches.json, /json/ne-testimony.json are the listings the
    site's own pages use. Every item since 2009 carries the posting time in Eastern time
    ("9/16/2026 2:00:00 PM"; cross-checked against the RSS pubDate in GMT). Before ~2009 many
    items have a date only -> ts_source='date_only', ts = date 23:59 and available = next
    session (conservative; the true time was usually 14:15 for statements).
  * statement / minutes / sep: the press-release item time (statements 14:00 ET today, 14:15 or
    12:30 in 2006-2012; minutes 14:00 ET three weeks after the meeting).
  * press_conference: transcript PDF /mediacenter/files/FOMCpresconfYYYYMMDD.pdf; ts = start of
    the live press conference (statement + 30 min; 14:15 when the statement was at 12:30).
  * beige_book: yearly index pages; date from the PDF name BeigeBook_YYYYMMDD.pdf, 14:00 ET.
  * speech / testimony: the listing time (posting = delivery time; foreign speeches can be at
    night ET, which is why ts matters).

Output research/fed_text.parquet, one row per document (doc_id = url path), upserted:
    doc_id, type, ts (tz NY), ts_source, date, available, available_session, title, speaker,
    location, meeting_date, url, text, n_words, hawk, dove, hawk_dove (score), hawk_per_1k,
    dove_per_1k, diff_prev_id, diff_changed_share, diff_word_similarity, fetched_at
  * available = available_session = first NY session whose 09:30 open is after ts (same day if
    ts < 09:30 on a weekday, else next business day). For intraday event studies use ts itself.
  * text: the article body as plain text (PDF transcripts by a minimal built-in extractor).

Hawkish/dovish score (transparent dictionary, recomputed on every run):
  Method: noun-modifier co-occurrence counting as in Apel & Blix Grimaldi (2012), "The
  information content of central bank minutes", Sveriges Riksbank Working Paper 261: count
  modifiers ("higher", "weak"...) within 3 words of economic nouns ("inflation", "growth",
  "unemployment"...) inside a sentence. The word lists below are OUR documented adaptation (not
  the paper's exact lists): up-words on price/activity nouns and down-words on slack nouns are
  hawkish; the reverse is dovish; plus a few explicit policy phrases. score = (H - D) / (H + D)
  in [-1, 1] (0 when nothing matched). It is crude by design: use it as a feature, check it
  against the text, and never tune the lists on outcomes.
Statement diff (type='statement' only, vs the previous statement): diff_changed_share = share
of the current statement's sentences that do not appear verbatim (case/space-normalized) in the
previous one; diff_word_similarity = difflib ratio of the two word sequences.
"""
from __future__ import annotations

import argparse
import difflib
import html as htmlmod
import json
import re
import zlib
from html.parser import HTMLParser

import pandas as pd

from lab import config
from lab.data import http, store

BASE = "https://www.federalreserve.gov"
TZ = config.TZ
PATH_NAME = "fed_text.parquet"
TYPES = ["statement", "minutes", "sep", "press_conference", "beige_book", "speech", "testimony"]
COLS = ["doc_id", "type", "ts", "ts_source", "date", "available", "available_session", "title", "speaker",
        "location", "meeting_date", "url", "text", "n_words", "hawk", "dove", "hawk_dove", "hawk_per_1k",
        "dove_per_1k", "diff_prev_id", "diff_changed_share", "diff_word_similarity", "fetched_at"]
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def path():
    return config.RESEARCH / PATH_NAME


# ---------------------------------------------------------------- time helpers
def available_session(ts: pd.Timestamp) -> pd.Timestamp:
    """First NY session date whose 09:30 open is after ts (weekday convention, like the lake)."""
    d = ts.tz_localize(None).normalize()
    if d.weekday() < 5 and ts.hour * 60 + ts.minute < 570:
        return d
    return d + pd.offsets.BDay(1)


def parse_listing_time(s: str) -> tuple[pd.Timestamp, str]:
    """'9/16/2026 2:00:00 PM' (Eastern) -> (tz-aware ts, 'fed_json'); date-only -> 23:59, 'date_only'."""
    s = s.strip()
    if ":" in s:
        t = pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p")
        return t.tz_localize(TZ, ambiguous=False, nonexistent="shift_forward"), "fed_json"
    t = pd.to_datetime(s, format="%m/%d/%Y") + pd.Timedelta(hours=23, minutes=59)
    return t.tz_localize(TZ), "date_only"


# ---------------------------------------------------------------- text extraction
class _Article(HTMLParser):
    """Plain text of the element with id="article" (fallback: <main>/<body>), skipping
    scripts, styles and the share widgets."""
    BLOCK = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "h5", "tr", "table", "ul", "ol"}
    VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr"}

    def __init__(self, target_id="article"):
        super().__init__(convert_charrefs=True)
        self.target, self.depth, self.skip, self.parts = target_id, 0, 0, []
        self.any = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.depth == 0:
            if a.get("id") == self.target:
                self.depth, self.any = 1, True
            return
        if tag in self.VOID:
            if tag == "br":
                self.parts.append("\n")
            return
        self.depth += 1
        cls = (a.get("class") or "").lower()
        if self.skip or tag in ("script", "style", "video", "noscript") or "share" in cls:
            self.skip += 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.depth == 0 or tag in self.VOID:
            return
        self.depth -= 1
        if self.skip:
            self.skip -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.depth and not self.skip:
            self.parts.append(data)


def html_text(raw: bytes | str) -> str:
    h = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    p = _Article()
    p.feed(h)
    if not p.any:
        m = re.search(r"<body.*?>(.*)</body>", h, re.S | re.I)
        h2 = m.group(1) if m else h
        h2 = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", h2, flags=re.S | re.I)
        txt = htmlmod.unescape(re.sub(r"<[^>]+>", "\n", h2))
    else:
        txt = "".join(p.parts)
    lines = [re.sub(r"[ \t\r\xa0]+", " ", ln).strip() for ln in txt.split("\n")]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank and out:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def release_time_on_page(raw: bytes) -> str | None:
    """'For release at 2:00 p.m. EDT' on press-release pages -> '14:00' (used for date-only items)."""
    m = re.search(r"For release at\s+(\d{1,2}):(\d{2})\s*([ap])\.?m", raw.decode("utf-8", "replace"), re.I)
    if not m:
        return None
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    return f"{h:02d}:{m.group(2)}"


def _pdf_string(s: bytes) -> str:
    out, i = bytearray(), 0
    esc = {b"n": b"\n", b"r": b"", b"t": b" ", b"b": b"", b"f": b"", b"(": b"(", b")": b")", b"\\": b"\\"}
    while i < len(s):
        c = s[i:i + 1]
        if c == b"\\" and i + 1 < len(s):
            n = s[i + 1:i + 2]
            if n in esc:
                out += esc[n]
                i += 2
                continue
            m = re.match(rb"[0-7]{1,3}", s[i + 1:i + 4])
            if m:
                out.append(int(m.group(0), 8) & 0xFF)
                i += 1 + len(m.group(0))
                continue
            i += 2
            continue
        out += c
        i += 1
    return out.decode("cp1252", "replace")


def pdf_text(raw: bytes) -> str:
    """Minimal text extractor for simple-font PDFs (Fed transcripts use WinAnsi TrueType fonts):
    inflate content streams, read Tj/TJ/'/" strings, newline on Td/TD/T*/Tm. Returns '' when the
    PDF uses fonts this cannot decode (CID/Type0) - the row is kept with empty text."""
    content = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            d = zlib.decompress(m.group(1))
        except Exception:
            continue
        if (b"Tj" in d or b"TJ" in d) and d[:4096].count(b"\x00") <= 8:
            content.append(d)                          # page content (may be split across streams)
    d = b"\n".join(content)
    parts = []
    for tok in re.finditer(rb"\[((?:\\.|[^\]\\])*)\]\s*TJ|\(((?:\\.|[^)\\])*)\)\s*(?:Tj|'|\")|(T\*|Td|TD|Tm|ET)\b", d, re.S):
        if tok.group(1) is not None:
            for sm in re.finditer(rb"\(((?:\\.|[^)\\])*)\)|(-?\d+\.?\d*)", tok.group(1)):
                if sm.group(1) is not None:
                    parts.append(_pdf_string(sm.group(1)))
                elif float(sm.group(2)) < -200:
                    parts.append(" ")
        elif tok.group(2) is not None:
            parts.append(_pdf_string(tok.group(2)))
        else:
            parts.append("\n" if tok.group(3) in (b"T*", b"TD", b"ET") else " ")
    txt = "".join(parts).replace("\x92", "'").replace("\x93", '"').replace("\x94", '"').replace("\x97", "-")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r" ([,.;:!?)])", r"\1", txt).replace(" \u2019 ", "\u2019").replace(" ' ", "'")
    txt = re.sub(r"\s*\n\s*", "\n", txt)
    return txt.strip()


# ---------------------------------------------------------------- dictionary score
PRICE_NOUNS = {"inflation", "inflationary", "price", "prices", "wage", "wages", "cost", "costs"}
ACTIVITY_NOUNS = {"growth", "economy", "activity", "employment", "spending", "demand", "expansion", "recovery",
                  "hiring", "consumption", "output", "payrolls", "investment"}
SLACK_NOUNS = {"unemployment", "slack", "layoffs", "jobless"}
UP = {"increase", "increased", "increases", "increasing", "higher", "high", "rising", "rose", "rise", "rises",
      "elevated", "strong", "stronger", "strengthening", "strengthened", "solid", "robust", "accelerating",
      "accelerated", "firm", "firming", "upward", "heightened", "faster", "persistent", "tight", "tighter"}
DOWN = {"decrease", "decreased", "decreases", "decreasing", "lower", "low", "falling", "fell", "fall", "declining",
        "declined", "decline", "weak", "weaker", "weakening", "weakened", "soft", "softer", "softening",
        "subdued", "slow", "slower", "slowing", "slowed", "downward", "muted", "sluggish", "diminished",
        "contracting", "moderated", "moderating"}
HAWK_PHRASES = [r"rais\w* the target range", r"increas\w* the target range", r"policy firming",
                r"further tightening", r"additional tightening", r"upside risks? to inflation"]
DOVE_PHRASES = [r"lower\w* the target range", r"reduc\w* the target range", r"cut\w* the target range",
                r"additional accommodation", r"downside risks? to (economic )?(activity|growth|employment)",
                r"increas\w* (its )?(holdings|purchases)"]
WINDOW = 3


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def hawk_dove(text: str) -> tuple[int, int]:
    h = d = 0
    for s in _sentences((text or "").lower()):
        w = re.findall(r"[a-z]+", s)
        for i, tok in enumerate(w):
            cls = "p" if tok in PRICE_NOUNS else "a" if tok in ACTIVITY_NOUNS else "s" if tok in SLACK_NOUNS else None
            if cls is None:
                continue
            ctx = w[max(0, i - WINDOW):i] + w[i + 1:i + 1 + WINDOW]
            up, dn = sum(c in UP for c in ctx), sum(c in DOWN for c in ctx)
            if cls == "s":
                up, dn = dn, up
            h, d = h + up, d + dn
        h += sum(len(re.findall(p, s)) for p in HAWK_PHRASES)
        d += sum(len(re.findall(p, s)) for p in DOVE_PHRASES)
    return h, d


def _norm_sent(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def statement_diff(prev: str, cur: str) -> tuple[float, float]:
    ps = {_norm_sent(s) for s in _sentences(prev or "")}
    cs = [_norm_sent(s) for s in _sentences(cur or "")]
    if not cs:
        return float("nan"), float("nan")
    changed = sum(s not in ps for s in cs) / len(cs)
    sim = difflib.SequenceMatcher(None, re.findall(r"\w+", (prev or "").lower()),
                                  re.findall(r"\w+", (cur or "").lower()), autojunk=False).ratio()
    return round(changed, 4), round(sim, 4)


def score(df: pd.DataFrame) -> pd.DataFrame:
    """(Re)compute dictionary counts and statement diffs on the full table."""
    df = df.copy()
    hd = [hawk_dove(t) for t in df["text"].fillna("")]
    df["hawk"] = [x[0] for x in hd]
    df["dove"] = [x[1] for x in hd]
    tot = df["hawk"] + df["dove"]
    df["hawk_dove"] = ((df["hawk"] - df["dove"]) / tot.where(tot > 0)).fillna(0.0).round(4)
    df["n_words"] = df["text"].fillna("").str.count(r"\w+")
    k = df["n_words"].where(df["n_words"] > 0)
    df["hawk_per_1k"] = (df["hawk"] / k * 1000).round(3)
    df["dove_per_1k"] = (df["dove"] / k * 1000).round(3)
    df["diff_prev_id"] = None
    df["diff_changed_share"] = float("nan")
    df["diff_word_similarity"] = float("nan")
    st = df[(df["type"] == "statement") & (df["text"].fillna("").str.len() > 200)].sort_values("ts")
    prev = None
    for i, r in st.iterrows():
        if prev is not None:
            c, s = statement_diff(prev["text"], r["text"])
            df.at[i, "diff_prev_id"], df.at[i, "diff_changed_share"], df.at[i, "diff_word_similarity"] = prev["doc_id"], c, s
        prev = r
    return df


# ---------------------------------------------------------------- listings
def _get(url, cache_name=None, max_age=None, ok404=False):
    cache = config.RAW / "fedtext" / cache_name if cache_name else None
    return http.get(url, cache=cache, max_age_days=max_age, min_interval=0.5, ok404=ok404)


def _listing(name: str) -> list[dict]:
    raw = _get(f"{BASE}/json/{name}", name, max_age=0.5)
    return json.loads(raw.decode("utf-8-sig").strip())


def _minutes_meeting(title: str) -> pd.Timestamp | None:
    """'Minutes of the Federal Open Market Committee, July 28–29, 2026' / 'April 30-May 1, 2019'
    -> last meeting day."""
    t = htmlmod.unescape(title).replace("–", "-").replace("—", "-")
    m = re.search(r",\s*([A-Za-z]+)\s+(\d{1,2})(?:\s*-\s*(?:([A-Za-z]+)\s+)?(\d{1,2}))?,\s*(\d{4})", t)
    if not m:
        return None
    mon = (m.group(3) or m.group(1)).lower()
    day = m.group(4) or m.group(2)
    if mon not in MONTHS:
        return None
    return pd.Timestamp(int(m.group(5)), MONTHS[mon], int(day))


def classify_press(item: dict) -> str | None:
    if item.get("pt") != "Monetary Policy":
        return None
    t = htmlmod.unescape(item.get("t", "")).lower()
    if "fomc statement" in t:
        return "statement"
    if t.startswith("minutes of the federal open market committee"):
        return "minutes"
    if "economic projections" in t:
        return "sep"
    return None


def documents(since=None, types=None) -> list[dict]:
    """Metadata of every document (no page fetches except the Beige Book yearly indexes)."""
    types = set(types or TYPES)
    since = pd.Timestamp(since or "2006-01-01")
    docs = []
    statements = []
    if types & {"statement", "minutes", "sep", "press_conference"}:
        for it in _listing("ne-press.json"):
            typ = classify_press(it)
            if typ is None:
                continue
            ts, src = parse_listing_time(it["d"])
            url = BASE + it["l"]
            d = {"type": typ, "ts": ts, "ts_source": src, "title": htmlmod.unescape(it["t"]), "speaker": None,
                 "location": None, "url": url, "doc_id": it["l"]}
            if typ == "minutes":
                d["meeting_date"] = _minutes_meeting(it["t"])
            else:
                d["meeting_date"] = ts.tz_localize(None).normalize()
            if typ == "statement":
                statements.append(d)
            docs.append(d)
    if "press_conference" in types:
        seen = set()
        for s in statements:
            md = s["meeting_date"]
            if md < pd.Timestamp("2011-04-27") or md in seen:
                continue
            seen.add(md)
            st = s["ts"]
            if s["ts_source"] != "fed_json":
                continue
            start = st.normalize() + pd.Timedelta(hours=14, minutes=15) if (st.hour, st.minute) == (12, 30) \
                else st + pd.Timedelta(minutes=30)
            p = f"/mediacenter/files/FOMCpresconf{md:%Y%m%d}.pdf"
            docs.append({"type": "press_conference", "ts": start, "ts_source": "statement+30m", "url": BASE + p,
                         "doc_id": p, "title": f"Press conference transcript {md:%Y-%m-%d}", "speaker": "Chair",
                         "location": None, "meeting_date": md})
    for typ, name in (("speech", "ne-speeches.json"), ("testimony", "ne-testimony.json")):
        if typ in types:
            for it in _listing(name):
                ts, src = parse_listing_time(it["d"])
                docs.append({"type": typ, "ts": ts, "ts_source": src, "title": htmlmod.unescape(it.get("t", "")),
                             "speaker": htmlmod.unescape(it.get("s", "")) or None,
                             "location": htmlmod.unescape(it.get("lo", "")) or None, "url": BASE + it["l"],
                             "doc_id": it["l"], "meeting_date": pd.NaT})
    if "beige_book" in types:
        docs += beige_books(since.year)
    docs = [d for d in docs if d["ts"].tz_localize(None) >= since]
    return docs


def parse_beige_index(raw: bytes) -> list[dict]:
    """Yearly Beige Book page -> [{date, url}] using the PDF file date BeigeBook_YYYYMMDD.pdf."""
    h = raw.decode("utf-8", "replace")
    out = []
    for row in re.findall(r"<tr>(.*?)</tr>", h, re.S):
        m = re.search(r'href="([^"]*beigebook\d{6}[^"]*\.htm)"', row)
        p = re.search(r"BeigeBook_(\d{8})\.pdf", row)
        if m and p:
            u = m.group(1)
            u = u if u.startswith("http") else BASE + u
            out.append({"date": pd.Timestamp(p.group(1)), "url": u})
    return out


def beige_books(y0: int) -> list[dict]:
    cur = pd.Timestamp.today().year
    rows = []
    for y in range(max(y0, 2011), cur + 1):
        url = f"{BASE}/monetarypolicy/beigebook{y}.htm" if y < cur else f"{BASE}/monetarypolicy/publications/beige-book-default.htm"
        try:
            raw = _get(url, f"beigebook_index_{y}.htm", max_age=None if y < cur - 1 else 1, ok404=True)
        except Exception as e:
            print(f"  beige book index {y}: {e}")
            continue
        if not raw:
            continue
        for b in parse_beige_index(raw):
            if b["date"].year != y:
                continue
            ts = (b["date"] + pd.Timedelta(hours=14)).tz_localize(TZ)
            rows.append({"type": "beige_book", "ts": ts, "ts_source": "pdf_date+14:00", "url": b["url"],
                         "doc_id": b["url"].replace(BASE, ""), "title": f"Beige Book {b['date']:%Y-%m-%d}",
                         "speaker": None, "location": None, "meeting_date": pd.NaT})
    return rows


# ---------------------------------------------------------------- page fetches
def _cache_name(doc_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", doc_id.strip("/"))


def fetch_text(doc: dict) -> str:
    """Download (cached, immutable) and extract the document text."""
    typ, url = doc["type"], doc["url"]
    if typ == "press_conference":
        raw = _get(url, _cache_name(doc["doc_id"]), ok404=True)
        return pdf_text(raw) if raw else ""
    if typ == "minutes" and doc.get("meeting_date") is not None and pd.notna(doc.get("meeting_date")):
        md = doc["meeting_date"]
        raw = _get(f"{BASE}/monetarypolicy/fomcminutes{md:%Y%m%d}.htm", f"fomcminutes{md:%Y%m%d}.htm", ok404=True)
        if raw:
            return html_text(raw)
    if typ == "sep":
        d = doc["ts"]
        raw = _get(f"{BASE}/monetarypolicy/fomcprojtabl{d:%Y%m%d}.htm", f"fomcprojtabl{d:%Y%m%d}.htm", ok404=True)
        if raw:
            return html_text(raw)
    raw = _get(url, _cache_name(doc["doc_id"]), ok404=True)
    if not raw:
        return ""
    if doc.get("ts_source") == "date_only":
        t = release_time_on_page(raw)
        if t:
            ts = (doc["ts"].tz_localize(None).normalize() + pd.Timedelta(t + ":00")).tz_localize(TZ)
            doc["ts"], doc["ts_source"] = ts, "page_release_time"
    return html_text(raw)


def build_rows(docs: list[dict]) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(docs, 1):
        try:
            d["text"] = fetch_text(d)
        except Exception as e:
            print(f"  {d['url']}: {e}")
            continue
        rows.append(d)
        if i % 25 == 0:
            print(f"\r  fetched {i}/{len(docs)}", end="")
    if len(docs) >= 25:
        print()
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_convert(TZ) if df["ts"].dt.tz is not None else df["ts"]
    df["date"] = df["ts"].dt.tz_localize(None).dt.normalize()
    df["available_session"] = pd.to_datetime([available_session(t) for t in df["ts"]])
    df["available"] = df["available_session"]
    df["meeting_date"] = pd.to_datetime(df.get("meeting_date"))
    df["fetched_at"] = pd.Timestamp.now(tz=TZ).floor("s")
    return df


def update(since=None, types=None, refetch=False) -> pd.DataFrame:
    """since=None: only documents not stored yet (from 2006 on). refetch: re-download those too."""
    p = path()
    old = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=COLS)
    docs = documents(since, types)
    if not refetch and len(old):
        # stored = done, except recent press conferences whose transcript PDF was not up yet
        recent = pd.to_datetime(old["ts"]) > pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=14)
        retry = (old["type"] == "press_conference") & (old["text"].fillna("").str.len() == 0) & recent
        have = set(old.loc[~retry, "doc_id"])
        docs = [d for d in docs if d["doc_id"] not in have]
    print(f"fed text: {len(docs)} new documents")
    new = build_rows(docs)
    if len(new):
        for c in COLS:
            if c not in new:
                new[c] = None
        store.upsert(p, new[COLS], keys=["doc_id"], sort=["ts"])
    if not p.exists():
        raise RuntimeError("fed text: nothing downloaded")
    full = score(pd.read_parquet(p))
    full[COLS].to_parquet(p, index=False)         # derived columns only; rows come from the upsert
    print(f"fed_text: {len(full):,} documents " + ", ".join(f"{k}={v}" for k, v in full["type"].value_counts().items()))
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="date; default: only documents not stored yet")
    ap.add_argument("--types", nargs="*", choices=TYPES, default=None)
    ap.add_argument("--refetch", action="store_true")
    a = ap.parse_args()
    update(a.since, a.types, a.refetch)


if __name__ == "__main__":
    main()
