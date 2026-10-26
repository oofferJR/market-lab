"""Prior work for an idea: find papers, read what they claim, and turn that into a dossier
section, a replication checklist and the pub_date for the post-publication decay test.

    from lab.alpha import literature as L
    L.find("time series momentum in futures")          # local index first, then remote sources
    L.claims("arxiv:1702.07374")                        # markets, signal, horizon, sample, numbers
    print(L.prior_work_md("time series momentum"))      # -> idea_note(slug, "Prior work", ...)
    L.pub_date_for("ssrn:2089463")                      # first_seen_date -> run_study(pub_date=...)
    print(L.replication_targets("arxiv:1702.07374"))    # what the paper used vs what the lake has

`claims()` is rule based (regex and keyword lists, no LLM): every extracted number comes with
the sentence it was found in so a human or agent can check it, plus a confidence. It reads
the full text when stored, otherwise only the abstract (and says so).
"""
from __future__ import annotations

import re

import pandas as pd

from lab import config
from lab.data import papers_dl as P

# (pattern, display name, venue or None)
MARKETS = [
    (r"S&P\s?500|\bSPX\b|\bSPY\b|E-mini S&P|\bES futures", "S&P 500", "fut:ES"),
    (r"Nasdaq|\bNQ\b|\bQQQ\b", "Nasdaq 100", "fut:NQ"),
    (r"Russell 2000|\bRTY\b|\bIWM\b", "Russell 2000", "fut:RTY"),
    (r"Dow Jones|\bDJIA\b", "Dow Jones", "fut:YM"),
    (r"Treasur(?:y|ies)|T-notes?|10-year (?:note|bond|yield)|bond futures", "US Treasuries", "fut:ZN"),
    (r"crude oil|\bWTI\b|\bBrent\b|\boil futures", "crude oil", "fut:CL"),
    (r"\bgold\b", "gold", "fut:GC"),
    (r"EUR/?USD|\beuro\b", "EUR/USD", "fut:6E"),
    (r"\byen\b|USD/?JPY", "JPY", "fut:6J"),
    (r"\bVIX\b|volatility index", "VIX", "vx:"),
    (r"bitcoin|\bBTC\b", "bitcoin", "cry:BTCUSDT"),
    (r"ethereum|\bETH\b|\bether\b", "ethereum", "cry:ETHUSDT"),
    (r"crypto(?:currenc(?:y|ies)|s?\b)|digital assets?|altcoins?", "crypto", "cry:"),
    (r"perpetual futures|perps?\b|funding rates?", "crypto perpetuals", "hl:"),
    (r"memecoins?|\bDEX\b|decentrali[sz]ed exchange|Uniswap|Solana", "DEX tokens", "dex:"),
    (r"prediction markets?|Polymarket|Kalshi", "prediction markets", "pm:"),
    (r"\boptions?\b(?! to)|implied volatility|0DTE|straddles?|puts? and calls?", "options", "opt:"),
    (r"\bstocks?\b|equit(?:y|ies)|\bshares\b|cross-section of (?:stock )?returns|\bCRSP\b|\bNYSE\b|A-shares?", "stocks", "stk:"),
    (r"\bETFs?\b|exchange[- ]traded funds?", "ETFs", "stk:"),
    (r"commodit(?:y|ies)", "commodities", "fut:"),
    (r"currenc(?:y|ies)|foreign exchange|\bFX\b", "currencies", "fut:"),
    (r"\bfutures\b", "futures", "fut:"),
    (r"interest rates?|yield curve|term premium", "rates", "fred:"),
    (r"China|Chinese|Japan(?:ese)?|India(?:n)?|Europe(?:an)?|emerging markets?|international", "non-US markets", None),
]
SIGNALS = ["time series momentum", "cross-sectional momentum", "momentum", "reversal", "contrarian", "mean reversion",
           "carry", "value", "trend following", "trend", "breakout", "volatility risk premium", "variance risk premium",
           "low volatility", "volatility targeting", "volatility", "order flow", "order imbalance", "liquidity",
           "sentiment", "attention", "news", "earnings announcement", "post-earnings announcement drift",
           "earnings", "overnight", "gap", "seasonality", "turn of the month", "day of the week", "fomc",
           "macroeconomic announcement", "short interest", "insider", "13f", "funding rate", "basis",
           "term structure", "skew", "gamma", "dealer", "volume", "machine learning", "neural network",
           "pairs trading", "cointegration", "size", "quality", "betting against beta", "factor", "anomaly",
           "rebalancing", "index inclusion", "options expiration", "leveraged etf"]
# words that are ambiguous on their own ("market value", "t-value", "trading volume") need context
SIGNAL_PAT = {
    "value": r"(?<!market )(?<!t-)(?<!book )\bvalue (?:strateg|factor|premium|effect|stocks|investing|portfolio)\w*|book-to-market|\bhml\b",
    "size": r"\bsize (?:effect|factor|premium|anomaly)|\bsmb\b|small[- ]cap",
    "trend": r"\btrend[- ]following|\btrend (?:signal|strateg)\w*",
    "gap": r"\b(?:opening|overnight|price) gaps?\b|\bgap (?:fill|trading|strateg)\w*",
    "basis": r"\b(?:futures|cash[- ]futures|perpetual) basis|basis (?:trade|spread|risk)",
    "news": r"\bnews (?:sentiment|shocks?|flow|arrival|announcements?)|\bheadlines?\b",
    "volume": r"\b(?:abnormal|unusual|trading) volume (?:shock|signal|predict)\w*|volume[- ]based",
    "quality": r"\bquality (?:factor|minus junk|stocks|premium)",
    "factor": r"\bfactor (?:model|premi\w+|returns?|timing|momentum)",
    "earnings": r"\bearnings (?:surprise|announcement|drift|momentum)\w*",
    "dealer": r"\bdealer (?:gamma|hedging|positioning|inventor\w+)",
    "attention": r"\b(?:investor|retail|limited) attention",
}
HORIZONS = {"intraday": r"intraday|intra-day|high[- ]frequency|\bminutes?\b|\bhourly\b",
            "overnight": r"overnight", "daily": r"\bdaily\b|\bone[- ]day\b|\bnext[- ]day\b",
            "weekly": r"\bweekly\b|\bweeks?\b", "monthly": r"\bmonthly\b|\bmonths?\b",
            "quarterly": r"\bquarterly\b", "annual": r"\bannual(?:ly)?\b|\byearly\b|12[- ]month"}
COSTS = r"transaction costs?|trading costs?|bid-ask|slippage|commissions?|net of (?:transaction )?costs|" \
        r"after (?:transaction )?costs|break-?even (?:cost|transaction)|round[- ]trip|market impact|turnover costs?|high turnover"
NUM = r"[-−–]?\d+(?:\.\d+)?"
STRONG = [  # (metric, regex with group 'v'); high confidence: keyword directly tied to the number
    ("sharpe", rf"sharpe ratios?(?: of the \w+(?: \w+)?)?\s*(?:\([^)]{{0,20}}\)\s*)?(?:of|is|was|are|were|equals?|=|:|reaches?|reaching|around|about|near|above|over|exceeds?|exceeding|up to|as high as|between)?\s*(?:approximately |roughly |about )?(?P<v>{NUM})"),
    ("sharpe", rf"(?P<v>{NUM})\s+(?:annuali[sz]ed\s+)?sharpe"),
    ("t_stat", rf"t[- ]?(?:stat(?:istic)?s?|values?|ratios?)\s*(?:of|is|was|are|=|:)?\s*(?P<v>{NUM})"),
    ("t_stat", rf"\(\s*t\s*=\s*(?P<v>{NUM})\s*\)|(?<![\w,^{{}}_.])t\s*=\s*(?P<v2>{NUM})(?![\d.]*\s*%)"),
    ("alpha", rf"alphas?\s*(?:of|is|was|are|=|:)?\s*(?:about |around |approximately )?(?P<v>{NUM})\s*(?:%|percent|basis points|bps)"),
    ("info_ratio", rf"information ratios?\s*(?:of|is|was|=|:)?\s*(?P<v>{NUM})"),
    ("max_drawdown", rf"(?:maximum|max\.?) drawdowns?\s*(?:of|is|was|=|:)?\s*(?P<v>{NUM})\s*%"),
]
SKIP_CTX = r"winsori|outliers?|percentiles?|top and bottom|significan|confidence (?:level|interval)|level of|quantile|of (?:the )?(?:sample|observations|firms|stocks)"
RET_WORDS = r"returns?|profits?|premi(?:um|a)|alphas?|excess|gains?|spread|performance|yields?"
PERIOD = r"(?P<per>per month|a month|monthly|per year|per annum|a year|annually|annuali[sz]ed|p\.a\.|per day|a day|daily|per week|weekly|per trade)"


def _drop_references(text: str) -> str:
    """Cut the bibliography (its years and numbers are other papers' claims)."""
    ms = list(re.finditer(r"\n\s*(?:\d+\.?\s*)?(References|Bibliography|REFERENCES|Literature Cited)\s*\n", text))
    if ms and ms[-1].start() > 0.4 * len(text):
        return text[:ms[-1].start()]
    return text


def _sentences(text: str) -> list[str]:
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", text or "")
    t = re.sub(r"[ \t]+", " ", t)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n{2,}", t)
    return [p.strip() for p in parts if 15 < len(p.strip()) < 1500]


def _num(s: str) -> float | None:
    try:
        return float(s.replace("−", "-").replace("–", "-"))
    except (TypeError, ValueError):
        return None


def _is_year(v: float, raw: str) -> bool:
    return "." not in raw and 1800 <= abs(v) <= 2100


def extract_numbers(sentences: list[str], limit: int = 40) -> list[dict]:
    out, seen = [], set()
    for s in sentences:
        low = s.lower()
        if not re.search(r"sharpe|t-?stat|t-?value|t\s*=|alpha|annuali|per annum|basis point|bps|% per|percent per|"
                         r"return|profit|premium|drawdown|information ratio", low):
            continue
        taken = []
        for metric, pat in STRONG:
            for m in re.finditer(pat, s, re.I):
                raw = m.group("v") or (m.groupdict().get("v2") or "")
                v = _num(raw)
                if v is None or _is_year(v, raw):
                    continue
                if metric in ("t_stat", "sharpe", "info_ratio") and re.match(r"[\d.]*\s*%", s[m.end():m.end() + 3]):
                    continue                                        # '23.13%' is a return, not a t-stat
                span = m.span()
                if any(a <= span[0] < b for a, b in taken):
                    continue
                taken.append(span)
                tail = s[m.end():m.end() + 40]
                per = re.match(rf"\s*(?:%|percent|basis points|bps)?\s*{PERIOD}", tail, re.I)
                unit = "%" if re.match(r"\s*(%|percent)", tail) or s[m.start():m.end()].rstrip().endswith("%") else \
                    "bps" if re.match(r"\s*(basis points|bps)", tail, re.I) or re.search(r"basis points|bps", m.group(0), re.I) else ""
                if metric == "alpha":
                    unit = "bps" if re.search(r"basis points|bps", m.group(0), re.I) else "%"
                key = (metric, v, s[:80])
                if key not in seen:
                    seen.add(key)
                    out.append({"metric": metric, "value": v, "unit": unit,
                                "period": per.group("per").lower() if per else "", "sentence": s[:500], "confidence": "high"})
        for m in re.finditer(rf"(?P<v>{NUM})\s*(?P<u>%|percent|basis points|bps)(?:\s*{PERIOD})?", s, re.I):
            if any(a <= m.start() < b for a, b in taken):
                continue
            v = _num(m.group("v"))
            if v is None:
                continue
            ctx = low[max(0, m.start() - 90):m.end() + 40]
            if not re.search(RET_WORDS, ctx) or re.search(SKIP_CTX, low[max(0, m.start() - 60):m.end() + 30]):
                continue
            metric = "annualized_return" if re.search(r"annuali|per annum|per year|a year|annually|p\.a\.", ctx) else \
                "monthly_return" if re.search(r"per month|a month|monthly", ctx) else \
                "daily_return" if re.search(r"per day|a day|daily", ctx) else "return"
            if re.search(r"\balpha", ctx):
                metric = "alpha"
            unit = "bps" if m.group("u").lower() in ("bps", "basis points") else "%"
            key = (metric, v, s[:80])
            if key not in seen:
                seen.add(key)
                out.append({"metric": metric, "value": v, "unit": unit, "period": (m.group("per") or "").lower(),
                            "sentence": s[:500], "confidence": "medium"})
        if len(out) >= 4 * limit:
            break
    out.sort(key=lambda n: n["confidence"] != "high")              # stable: high first, text order within
    return out[:limit]


def sample_periods(sentences: list[str]) -> list[dict]:
    now = pd.Timestamp.now().year
    out, seen = [], set()
    pat_ctx = re.compile(r"\b(?:from|between|over|covering|during|span(?:s|ning)?|period|sample|data)\b[^.]{0,80}?"
                         r"\b((?:18|19|20)\d{2})(?:[:/\-]\d{1,2})?\b\s*(?:-|–|—|to|through|until|and|thru)\s*"
                         r"(?:[A-Za-z]+\s+)?((?:18|19|20)\d{2})\b", re.I)
    pat_bare = re.compile(r"\b((?:18|19|20)\d{2})\s*[-–—]\s*((?:18|19|20)\d{2})\b")
    for s in sentences:
        for pat, conf in ((pat_ctx, "high"), (pat_bare, "medium")):
            for m in pat.finditer(s):
                a, b = int(m.group(1)), int(m.group(2))
                if not (a < b <= now + 1 and b - a <= 150) or (a, b) in seen:
                    continue
                seen.add((a, b))
                out.append({"start": a, "end": b, "sentence": s[:400], "confidence": conf})
    out.sort(key=lambda x: (x["confidence"] != "high", -(x["end"] - x["start"])))
    return out[:6]


def claims(paper_id: str, fetch: bool = False) -> dict:
    """Structured, checkable claims of one paper (see module doc). fetch=True downloads the full
    text first when only the abstract is stored."""
    rec = P.ensure(paper_id, text=True, remote=True) if fetch else P.get(paper_id)
    if rec is None:
        return {"paper_id": paper_id, "error": "unknown paper (search with find() or fetch with papers_dl get)"}
    full = bool(rec.get("text"))
    body = (rec.get("title") or "") + ". " + (rec.get("abstract") or "") + "\n\n" + _drop_references(rec.get("text") or "")
    sents = _sentences(body)
    low = body.lower()
    markets = []
    for pat, name, venue in MARKETS:
        hits = [s for s in sents if re.search(pat, s, re.I)]
        if hits:
            markets.append({"name": name, "venue": venue, "count": len(hits), "sentence": hits[0][:300]})
    markets.sort(key=lambda m: -m["count"])
    signals, taken = [], set()
    for kw in SIGNALS:
        n = len(re.findall(SIGNAL_PAT.get(kw, rf"\b{re.escape(kw)}\b"), low))
        if n and not any(kw in t for t in taken):
            taken.add(kw)
            signals.append({"signal": kw, "count": n})
    signals.sort(key=lambda x: -x["count"])
    horizons = []
    for h, pat in HORIZONS.items():
        n = len(re.findall(pat, low))
        if n:
            horizons.append({"horizon": h, "count": n})
    horizons.sort(key=lambda x: -x["count"])
    lookbacks = sorted({m.group(0).lower() for m in re.finditer(r"\b\d{1,3}[- ](?:minute|hour|day|week|month|year)s?\b", body, re.I)})[:12]
    numbers = extract_numbers(sents)
    periods = sample_periods(sents)
    cost_s = [s[:400] for s in sents if re.search(COSTS, s, re.I)]
    net = any(re.search(r"net of (?:transaction )?costs|after (?:transaction )?costs|after accounting for (?:transaction|trading) costs", s, re.I) for s in cost_s)
    high = sum(n["confidence"] == "high" for n in numbers)
    conf = "high" if full and high else "medium" if (numbers or periods) else "low"
    if not full and conf == "high":
        conf = "medium"
    return {"paper_id": rec["paper_id"], "title": rec.get("title"), "first_seen_date": _d(rec.get("first_seen_date")),
            "date_source": rec.get("date_source"), "url": rec.get("url"),
            "text_basis": f"full text ({rec.get('text_source')}, {len(rec['text']):,} chars)" if full else "abstract only",
            "markets": markets[:8], "signals": signals[:8], "horizons": horizons, "lookbacks": lookbacks,
            "sample_periods": periods, "numbers": numbers, "costs": {"mentioned": bool(cost_s), "net_of_costs": net,
                                                                     "sentences": cost_s[:6]},
            "confidence": conf}


def _d(x) -> str:
    return "" if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def pub_date_for(paper_id: str) -> str | None:
    """first_seen_date (earliest public version) as 'YYYY-MM-DD': the pub_date for decay tests."""
    rec = P.get(paper_id)
    return _d(rec.get("first_seen_date")) or None if rec else None


def find(idea_text: str, k: int = 10, remote: bool = True, sources=None, strong: float = 0.6) -> pd.DataFrame:
    """Local BM25 index first; when fewer than k strong hits (>= `strong` of the query words in
    title/abstract), search the remote sources, merge (dedupe by id, DOI, title+authors) and
    search again. Returns paper_id, score, matched, title, first_seen_date, source, url, has_text."""
    if not P.PATH.exists() and ((config.RESEARCH / "papers.parquet").exists() or (config.RESEARCH / "openalex.parquet").exists()):
        P.import_lake()
    hits = P.search_local(idea_text, max(k * 2, 20))
    n_strong = int((hits["matched"] >= strong).sum()) if len(hits) else 0
    if n_strong < k and remote:
        recs = P.search_remote(idea_text, max(k, 10), sources)
        if recs:
            P.save(recs)
        hits = P.search_local(idea_text, max(k * 2, 20))
    if hits.empty:
        return hits
    return hits.sort_values(["matched", "score"], ascending=False).head(k).reset_index(drop=True)


def _claims_lines(c: dict, max_numbers: int = 4) -> list[str]:
    out = []
    mk = ", ".join(f"{m['name']}" + (f" (`{m['venue']}`)" if m["venue"] else "") for m in c["markets"][:4])
    sig = ", ".join(s["signal"] for s in c["signals"][:4])
    hz = ", ".join(h["horizon"] for h in c["horizons"][:3])
    sp = c["sample_periods"][0] if c["sample_periods"] else None
    out.append(f"   - markets: {mk or '?'}; signal: {sig or '?'}; horizon: {hz or '?'}"
               + (f"; sample {sp['start']}-{sp['end']}" if sp else "; sample period not found"))
    for n in c["numbers"][:max_numbers]:
        out.append(f"   - {n['metric']} {n['value']:g}{n['unit']}{(' ' + n['period']) if n['period'] else ''} "
                   f"[{n['confidence']}]: \"{n['sentence'][:220]}\"")
    cs = c["costs"]
    out.append(f"   - costs: {'net of costs' if cs['net_of_costs'] else 'mentioned' if cs['mentioned'] else 'not mentioned (assume gross)'}"
               f"; basis: {c['text_basis']}; confidence {c['confidence']}")
    return out


def prior_work_md(idea_text: str, k: int = 5, remote: bool = True, fulltext: int = 2) -> str:
    """Markdown for the dossier 'Prior work' section. Downloads full text for the top
    `fulltext` papers (when remote) so claims come from the paper, not just the abstract."""
    hits = find(idea_text, k=k, remote=remote)
    head = [f"### Literature: \"{idea_text}\" (searched {pd.Timestamp.now():%Y-%m-%d})"]
    if hits.empty:
        return "\n".join(head + ["", "No papers found locally" + ("" if remote else " (remote search off)") +
                                 ". Try other words, or `python -m lab.data.papers_dl search \"...\"`."])
    lines, dates = [], []
    for i, r in enumerate(hits.itertuples(index=False), 1):
        if remote and i <= fulltext and not r.has_text:
            P.ensure(r.paper_id, text=True, remote=True)
        c = claims(r.paper_id)
        if "error" in c:
            continue
        rec = P.get(r.paper_id) or {}
        if c["first_seen_date"] and r.matched >= 0.5:
            dates.append((c["first_seen_date"], r.paper_id))
        jd = _d(rec.get("journal_date"))
        lines.append(f"{i}. **{c['title']}** ({(rec.get('authors') or '')[:80]}; {rec.get('venue') or rec.get('source')}) "
                     f"`{r.paper_id}`, first seen **{c['first_seen_date'] or '?'}** [{c['date_source']}]"
                     + (f", journal {jd}" if jd else "") + (f" - [link]({c['url']})" if c["url"] else ""))
        lines += _claims_lines(c)
    out = head + [""]
    if dates:
        d, pid = min(dates)
        out.append(f"**Decay test:** earliest closely matching paper `{pid}` was public on {d}: pass "
                   f"`pub_date=\"{d}\"` to `run_study` (or `lab.robustness.pre_post`) and compare pre vs post.")
    out += ["", *lines, "", "_Numbers are machine-extracted with their source sentence (regex rules, no LLM); "
            "verify against the paper before relying on them. `paper_read(id, query)` shows passages, "
            "`replication_targets(id)` maps the paper's data to the lake._"]
    return "\n".join(out)


def replication_targets(paper_id: str) -> str:
    """Checklist: what data the paper used vs what the lake has (via coverage())."""
    from lab.alpha import coverage as C
    c = claims(paper_id)
    if "error" in c:
        return c["error"]
    sp = c["sample_periods"][0] if c["sample_periods"] else None
    words = [m["name"] for m in c["markets"][:4]] + [s["signal"] for s in c["signals"][:3]] + \
            [h["horizon"] for h in c["horizons"][:2]]
    hist0 = int(config.HISTORY_START[:4])
    hold = config.HOLDOUT_START
    lines = [f"### Replication targets: {c['title']} (`{c['paper_id']}`)",
             f"Public since {c['first_seen_date'] or '?'} ({c['date_source']}); claims from {c['text_basis']}.", "",
             "**What the paper used**",
             f"- markets: " + (", ".join(f"{m['name']} -> `{m['venue'] or 'no venue'}`" for m in c["markets"][:6]) or "not detected"),
             f"- signal: " + (", ".join(s["signal"] for s in c["signals"][:5]) or "not detected")
             + (f"; look-backs/holding: {', '.join(c['lookbacks'][:6])}" if c["lookbacks"] else ""),
             f"- horizon: " + (", ".join(h["horizon"] for h in c["horizons"][:3]) or "not detected"),
             f"- sample: {sp['start']}-{sp['end']} (\"{sp['sentence'][:160]}\")" if sp else "- sample: not found in text",
             "- reported: " + ("; ".join(f"{n['metric']} {n['value']:g}{n['unit']}" for n in c["numbers"][:6]) or "no numbers extracted"),
             f"- costs: {'net of costs' if c['costs']['net_of_costs'] else 'mentioned' if c['costs']['mentioned'] else 'not mentioned'}",
             "", "**Checklist**"]
    for m in c["markets"][:4]:
        if m["venue"]:
            lines.append(f"- [ ] data for {m['name']}: check `{m['venue']}` in the coverage map below (assets, date range)")
        else:
            lines.append(f"- [ ] {m['name']}: no venue in the lake; say so, or build a connector")
    if sp:
        ov0, ov1 = max(sp["start"], hist0), min(sp["end"], int(hold[:4]) - 1)
        lines.append(f"- [ ] overlap of the paper's sample with lake history (from {config.HISTORY_START}, dev before {hold}): "
                     + (f"{ov0}-{ov1}" if ov0 <= ov1 else "NONE: in-sample replication impossible, test out-of-sample only"))
    lines += ["- [ ] write the signal exactly as described and pre-register it in the dossier before running",
              "- [ ] in-sample replication: does the sign/size match the paper inside its own sample?",
              f"- [ ] post-publication test with `pub_date=\"{c['first_seen_date']}\"`" if c["first_seen_date"] else
              "- [ ] find the publication date before the decay test",
              "- [ ] charge the venue's costs" + ("" if c["costs"]["net_of_costs"] else " (paper reports gross numbers: expect less)"),
              "", C.coverage(" ".join(words) or c["title"])]
    return "\n".join(lines)


def refresh_saved_queries(k: int = 10, fulltext: int = 2, remote: bool = True) -> str:
    """Weekly: for every dossier in notes/ideas/*.md, re-run its title as a saved query (new
    papers get added), and pull full text for the top `fulltext` hits that lack it."""
    from lab.alpha import dossier as D
    if (config.RESEARCH / "papers.parquet").exists() or (config.RESEARCH / "openalex.parquet").exists():
        P.import_lake()
    out = []
    for s in D.list_ideas():
        title = D.path(s).read_text().splitlines()[0].lstrip("# ").strip()
        try:
            hits = find(title, k=k, remote=remote)
        except Exception as e:
            out.append(f"- {s}: failed ({str(e)[:80]})")
            continue
        got = 0
        for r in hits.head(fulltext).itertuples(index=False):
            if remote and not r.has_text:
                rec = P.ensure(r.paper_id, text=True, remote=True)
                got += bool(rec and rec.get("text"))
        out.append(f"- {s}: {len(hits)} papers, {got} new full texts")
    return "\n".join(["saved queries (notes/ideas):", *out]) if out else "no dossiers in notes/ideas"
