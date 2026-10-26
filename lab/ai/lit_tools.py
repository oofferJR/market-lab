"""Agent tools for research papers (registered in the MCP server; plain functions too).
Every function returns short markdown, never whole papers."""
from __future__ import annotations

import math
import re

import pandas as pd

from lab.alpha import literature as L
from lab.data import papers_dl as P

READ_CUES = "sharpe t-statistic annualized return alpha sample period data transaction costs robustness"


def papers_find(idea: str, k: int = 10, remote: bool = True) -> str:
    """Relevant papers for an idea: local full-text index first, then arXiv, Semantic Scholar,
    OpenAlex, SSRN (via Crossref) and NBER when the local index has too few strong hits."""
    try:
        hits = L.find(idea, k=k, remote=remote)
    except Exception as e:
        return f"paper search failed: {e}"
    if hits.empty:
        return f"no papers found for '{idea}'" + ("" if remote else " in the local index (remote=False)")
    t = hits.assign(first_seen=hits["first_seen_date"].map(lambda d: "" if pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"),
                    title=hits["title"].str.slice(0, 90), score=hits["score"].round(1),
                    matched=(hits["matched"] * 100).round().astype(int).astype(str) + "%",
                    text=hits["has_text"].map({True: "full", False: "abstract"}))
    return (f"**{len(t)} papers for '{idea}'** (first_seen = earliest public version = pub_date for decay tests)\n\n"
            + t[["paper_id", "first_seen", "title", "matched", "score", "text", "source"]].to_markdown(index=False)
            + "\n\nNext: `paper_claims(id)`, `paper_read(id, query)`, or `prior_work(idea)` for the dossier.")


def _chunks(text: str, size: int = 700) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, buf = [], ""
    for p in paras:
        p = re.sub(r"\s*\n\s*", " ", p)
        while len(p) > size * 1.6:                              # split long paragraphs on sentences
            cut = p.rfind(". ", 0, size) + 1 or size
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if len(buf) + len(p) < size:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return out


def paper_read(paper_id: str, query: str = "", max_chars: int = 6000, fetch: bool = True) -> str:
    """Abstract plus the passages most relevant to `query` (default: results, sample, costs), in
    document order, capped at max_chars. Downloads the full text first when fetch=True."""
    rec = P.ensure(paper_id, text=True, remote=fetch)
    if rec is None:
        return f"unknown paper {paper_id}; find it with papers_find()"
    fs = "" if pd.isna(rec.get("first_seen_date")) else f"{pd.Timestamp(rec['first_seen_date']):%Y-%m-%d}"
    head = [f"## {rec['title']}", f"{rec.get('authors') or ''} | `{rec['paper_id']}` | first seen {fs} "
            f"[{rec.get('date_source')}] | {rec.get('venue') or rec.get('source')} | {rec.get('url')}", "",
            f"**Abstract.** {rec.get('abstract') or '(none stored)'}"]
    text = L._drop_references(rec.get("text") or "")
    if not text:
        return "\n".join(head + ["", "_Full text not available (no open PDF/source, or download blocked); "
                                     "claims below rely on the abstract._"])
    q = P.tokens(query or (rec["title"] + " " + READ_CUES))
    qs = set(q)
    chunks = _chunks(text)
    df = {w: sum(w in set(P.tokens(c)) for c in chunks) for w in qs}
    n = len(chunks)

    def score(c):
        toks = P.tokens(c)
        if not toks:
            return 0.0
        s = sum((1 + math.log(1 + n / (1 + df[w]))) for w in toks if w in qs)
        s += 2.0 * bool(re.search(r"sharpe|t-stat|annuali[sz]ed|basis points|\d+(\.\d+)?\s*%", c, re.I))
        return s / (len(toks) ** 0.3)
    ranked = sorted(range(n), key=lambda i: -score(chunks[i]))
    budget = max_chars - sum(len(h) for h in head)
    pick = []
    for i in ranked:
        if budget - len(chunks[i]) < 0 or score(chunks[i]) <= 0:
            continue
        pick.append(i)
        budget -= len(chunks[i]) + 12
    body = [f"[{i + 1}/{n}] {chunks[i]}" for i in sorted(pick)]
    return "\n".join(head + ["", f"**Passages for '{query or 'results, sample, costs'}'** "
                                 f"({len(pick)} of {n}; {rec.get('text_source')} text, {len(text):,} chars):", ""]
                     + ["\n\n".join(body) or "(no passage matched the query)"])


def paper_claims(paper_id: str, fetch: bool = True) -> str:
    """Testable claims (markets/venues, signal, horizon, sample period, reported Sharpe/t/alpha/
    returns with source sentences, cost treatment) extracted by rules, not an LLM."""
    c = L.claims(paper_id, fetch=fetch)
    if "error" in c:
        return c["error"]
    lines = [f"## Claims: {c['title']} (`{c['paper_id']}`)",
             f"first seen {c['first_seen_date']} [{c['date_source']}] -> pub_date for decay test; basis: {c['text_basis']}; "
             f"overall confidence {c['confidence']}", "",
             "- markets: " + (", ".join(f"{m['name']}" + (f" `{m['venue']}`" if m['venue'] else "") + f" x{m['count']}"
                                       for m in c["markets"]) or "none detected"),
             "- signals: " + (", ".join(f"{s['signal']} x{s['count']}" for s in c["signals"]) or "none detected"),
             "- horizons: " + (", ".join(f"{h['horizon']} x{h['count']}" for h in c["horizons"]) or "none detected")
             + (f"; look-backs/holding: {', '.join(c['lookbacks'])}" if c["lookbacks"] else "")]
    for sp in c["sample_periods"][:3]:
        lines.append(f"- sample {sp['start']}-{sp['end']} [{sp['confidence']}]: \"{sp['sentence'][:200]}\"")
    if not c["sample_periods"]:
        lines.append("- sample period: not found")
    lines += ["", "**Reported numbers** (check each against its sentence):"]
    for nm in c["numbers"][:15]:
        lines.append(f"- {nm['metric']} = {nm['value']:g}{nm['unit']}{(' ' + nm['period']) if nm['period'] else ''} "
                     f"[{nm['confidence']}]: \"{nm['sentence'][:240]}\"")
    if not c["numbers"]:
        lines.append("- none extracted" + (" (abstract only: try paper_read or fetch=True)" if c["text_basis"] == "abstract only" else ""))
    cs = c["costs"]
    lines += ["", f"**Costs:** {'results stated net of costs' if cs['net_of_costs'] else 'mentioned' if cs['mentioned'] else 'not mentioned: assume gross returns'}"]
    lines += [f"- \"{s[:220]}\"" for s in cs["sentences"][:3]]
    return "\n".join(lines)


def prior_work(idea: str, k: int = 5, remote: bool = True) -> str:
    """Markdown block for the dossier 'Prior work' section: top papers, first-seen dates
    (pub_date for the decay test), extracted claims, links."""
    try:
        return L.prior_work_md(idea, k=k, remote=remote)
    except Exception as e:
        return f"prior work search failed: {e}"


def paper_replication(paper_id: str) -> str:
    """Replication checklist: the paper's markets/sample/signal vs what the lake has (coverage)."""
    return L.replication_targets(paper_id)
