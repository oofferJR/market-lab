"""Idea dossiers: one markdown file per idea in notes/ideas/, the durable record of an
exploration (story, counterparty, data map, pre-registered tests, results, verdict).

Pre-registration is the point: the hypothesis, expected sign, horizon and grid are written
here BEFORE a test runs, and each test's report is linked after, so nobody (human or agent)
can quietly re-tell the story to fit the result.
"""
from __future__ import annotations

import re

import pandas as pd

from lab import config

DIR = config.ROOT / "notes" / "ideas"
INDEX = DIR / "INDEX.md"
SECTIONS = ["Idea", "Mechanism and counterparty", "Prior work", "Data map", "Description (before testing)",
            "Pre-registered tests", "Results", "Stress tests", "Verdict and next steps", "Log"]


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:60] or "idea"


def path(s: str):
    return DIR / f"{s}.md"


def new(idea: str, s: str | None = None) -> str:
    """Create the dossier (or return the existing one). Returns the slug."""
    s = s or slug(idea)
    p = path(s)
    DIR.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        body = [f"# {idea}", "", f"_Opened {pd.Timestamp.now():%Y-%m-%d}. Status: exploring._", ""]
        for sec in SECTIONS:
            body += [f"## {sec}", "", "_Original request:_ " + idea if sec == "Idea" else "_pending_", ""]
        p.write_text("\n".join(body))
        _index()
    return s


def read(s: str) -> str:
    p = path(s)
    return p.read_text() if p.exists() else f"(no dossier {s}; ideas: {', '.join(list_ideas()) or 'none'})"


def note(s: str, section: str, text: str, replace: bool = False) -> str:
    """Append (or replace) text under a section; every call is also timestamped in Log."""
    p = path(s)
    if not p.exists():
        raise ValueError(f"no dossier {s}; create it with new()")
    if section not in SECTIONS:
        raise ValueError(f"section must be one of {SECTIONS}")
    doc = p.read_text()
    m = re.search(rf"(## {re.escape(section)}\n)(.*?)(?=\n## |\Z)", doc, re.S)
    old = m.group(2).strip()
    body = text.strip() if (replace or old == "_pending_") else old + "\n\n" + text.strip()
    doc = doc[:m.start(2)] + "\n" + body + "\n" + doc[m.end(2):]
    stamp = f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {section}: {text.strip().splitlines()[0][:100]}"
    lm = re.search(r"(## Log\n)(.*?)(?=\n## |\Z)", doc, re.S)
    lold = lm.group(2).strip()
    doc = doc[:lm.start(2)] + "\n" + ("" if lold == "_pending_" else lold + "\n") + stamp + "\n" + doc[lm.end(2):]
    if section == "Verdict and next steps":
        status = text.strip().split()[0].strip("*:").upper()
        doc = re.sub(r"Status: [^._]+", f"Status: {status}", doc, count=1)
    p.write_text(doc)
    _index()
    return f"updated {p.relative_to(config.ROOT)} [{section}]"


def list_ideas() -> list[str]:
    return sorted(p.stem for p in DIR.glob("*.md") if p.name != "INDEX.md") if DIR.exists() else []


def _index():
    rows = ["# Ideas", "", "| idea | status | opened |", "|---|---|---|"]
    for s in list_ideas():
        t = path(s).read_text()
        title = t.splitlines()[0].lstrip("# ").strip()
        st = re.search(r"Status: ([^._]+)", t)
        op = re.search(r"Opened (\d{4}-\d\d-\d\d)", t)
        rows.append(f"| [{title}]({s}.md) | {st.group(1).strip() if st else '?'} | {op.group(1) if op else ''} |")
    INDEX.write_text("\n".join(rows) + "\n")
