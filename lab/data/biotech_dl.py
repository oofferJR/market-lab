"""Biotech catalysts: FDA approvals (openFDA, free, no key) and clinical trials
(ClinicalTrials.gov API v2, free, no key).

Biotech stocks move on binary events: approvals, trial readouts. This puts every FDA
NDA/BLA approval since 2010 on the calendar (matched to tickers where the sponsor is a
listed company) and pulls trial status / completion / results dates for your biotech
list, so "how did XBI trade around approvals" or "what's MRNA's trial pipeline" are
answerable. Note: the FDA's advance PDUFA calendar isn't published as data; sponsors
announce dates themselves.

fda_approvals.parquet   one row per approved submission, merged on (application,
                        submission_type, submission_number), so `--since` runs add rows.
                        NDA + BLA only by default (ANDA generics are ~75% of "ORIG"
                        approvals; `--include-anda` keeps them). available = approval
                        date + 1 business day (approvals often come after the close).
clinical_trials.parquet latest known state per nct_id (merged, trials never dropped)
clinical_trials_snapshots.parquet  one row per (nct_id, fetched_date): status and dates
                        (with ESTIMATED/ACTUAL type) as of each fetch, for history.
                        available = lastUpdatePostDate + 1 business day (the record has
                        looked like this since it was last posted), else the fetch time.

    python -m lab.data.biotech_dl fda --since 2010
    python -m lab.data.biotech_dl trials                     # config.BIOTECH sponsors
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from lab import config
from lab.data import http, store
from lab.data.research_dl import available_from_date, available_from_ts

OUT = config.LAKE / "biotech"
OUT.mkdir(parents=True, exist_ok=True)
CT_API = "https://clinicaltrials.gov/api/v2/studies"
CT_FIELDS = ("protocolSection.identificationModule,protocolSection.statusModule,"
             "protocolSection.sponsorCollaboratorsModule,protocolSection.designModule.phases,"
             "protocolSection.conditionsModule.conditions")

# ClinicalTrials.gov lead-sponsor search terms per ticker (checked live 2026-10 with
# query.lead: e.g. "Moderna" matches 0 lead-sponsored studies, "ModernaTX" 117).
CT_SPONSORS = {
    "VRTX": ["Vertex Pharmaceuticals"], "REGN": ["Regeneron Pharmaceuticals"], "MRNA": ["ModernaTX"],
    "BIIB": ["Biogen"], "GILD": ["Gilead"], "AMGN": ["Amgen"], "ALNY": ["Alnylam Pharmaceuticals"],
    "BMRN": ["BioMarin Pharmaceutical"], "INCY": ["Incyte"], "SRPT": ["Sarepta Therapeutics"],
    "EXEL": ["Exelixis"], "NBIX": ["Neurocrine Biosciences"], "IONS": ["Ionis Pharmaceuticals", "Akcea Therapeutics"],
    "CRSP": ["CRISPR Therapeutics"], "BNTX": ["BioNTech"], "NVAX": ["Novavax"], "PFE": ["Pfizer"],
    "MRK": ["Merck Sharp & Dohme"], "ABBV": ["AbbVie"], "BMY": ["Bristol-Myers Squibb"], "AZN": ["AstraZeneca"],
    "NVO": ["Novo Nordisk"], "VKTX": ["Viking Therapeutics"], "SMMT": ["Summit Therapeutics"],
}
# openFDA sponsor_name first word -> ticker for the tracked list (openFDA abbreviates:
# "VERTEX PHARMS", "MODERNATX INC", "MERCK SHARP DOHME"...)
FDA_SPONSORS = {
    "VERTEX": "VRTX", "REGENERON": "REGN", "MODERNATX": "MRNA", "MODERNA": "MRNA", "BIOGEN": "BIIB",
    "GILEAD": "GILD", "AMGEN": "AMGN", "ALNYLAM": "ALNY", "BIOMARIN": "BMRN", "INCYTE": "INCY",
    "SAREPTA": "SRPT", "EXELIXIS": "EXEL", "NEUROCRINE": "NBIX", "IONIS": "IONS", "CRISPR": "CRSP",
    "BIONTECH": "BNTX", "NOVAVAX": "NVAX", "PFIZER": "PFE", "ABBVIE": "ABBV", "BRISTOL": "BMY",
    "ASTRAZENECA": "AZN", "NOVO": "NVO", "VIKING": "VKTX", "SUMMIT": "SMMT",
}


def _sponsor_map() -> dict[str, str]:
    """first meaningful word of SEC company name -> ticker, for fuzzy sponsor matching"""
    try:
        s = pd.read_parquet(config.FUNDAMENTALS / "sectors.parquet")
    except Exception:
        return {}
    s = s[s["sector"] == "Health care"]
    m = {}
    for name, sym in zip(s["name"], s["symbol"]):
        w = re.sub(r"[^A-Z ]", "", str(name).upper()).split()
        if w and len(w[0]) > 3:
            m.setdefault(w[0], sym)
    return m


def _fda_symbol(sponsors: pd.Series) -> pd.Series:
    up = sponsors.fillna("").str.upper()
    first = up.str.replace(r"[^A-Z ]", "", regex=True).str.split().str[0]
    sym = first.map({**_sponsor_map(), **FDA_SPONSORS})
    sym[first.eq("MERCK") & ~up.str.contains("KGAA|SERONO")] = "MRK"
    return sym


def parse_fda(res: dict, year: int) -> list[dict]:
    rows = []
    for a in res.get("results", []):
        brands = ", ".join(sorted({p.get("brand_name", "") for p in a.get("products", [])}))[:200]
        app = a.get("application_number") or ""
        for s in a.get("submissions", []):
            d = s.get("submission_status_date", "")
            if s.get("submission_status") == "AP" and d.startswith(str(year)):
                rows.append({"date": pd.to_datetime(d), "application": app,
                             "app_type": re.match(r"[A-Z]*", app).group(0),
                             "sponsor": a.get("sponsor_name"), "brands": brands,
                             "submission_type": s.get("submission_type"),
                             "submission_number": s.get("submission_number"),
                             "class": s.get("submission_class_code_description"),
                             "priority": s.get("review_priority"),
                             "original_approval": s.get("submission_type") == "ORIG"})
    return rows


def _calendar_merge(new: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, source="openFDA"):
    """Replace only `source` rows dated within [start, end] in calendar/events.parquet;
    everything else (other sources, older openFDA years) is kept."""
    path = config.CALENDAR / "events.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=new.columns)
    d = pd.to_datetime(old["date"]) if len(old) else pd.Series(dtype="datetime64[ns]")
    drop = old["source"].eq(source) & (d >= start) & (d <= end) if len(old) else pd.Series(dtype=bool)
    out = pd.concat([old[~drop] if len(old) else old, new], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["date", "time"], na_position="last").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"calendar: {len(out):,} events")


def _migrate_fda(path, start, end, include_anda):
    """files from the old full-overwrite writer have no submission_number: drop their rows in
    the range being refreshed (re-fetched now) so they can't duplicate the new ones."""
    if not path.exists():
        return
    old = pd.read_parquet(path)
    if "submission_number" in old.columns:
        return
    old["app_type"] = old["application"].fillna("").str.extract(r"^([A-Z]*)", expand=False)
    keep = ~pd.to_datetime(old["date"]).between(start, end)
    if not include_anda:
        keep &= old["app_type"].ne("ANDA")
    old["submission_number"] = None
    old[keep].to_parquet(path, index=False)


def fda(since=2010, include_anda=False, until: int | None = None):
    until = until or pd.Timestamp.now().year
    rows = []
    for y in range(since, until + 1):
        skip = 0
        while True:
            q = f"submissions.submission_status_date:[{y}0101 TO {y}1231]"
            try:
                res = json.loads(http.get("https://api.fda.gov/drug/drugsfda.json",
                                          params={"search": q, "limit": 1000, "skip": skip}, min_interval=0.3, ok404=True) or b"{}")
            except Exception as e:
                print(f"  {y}: {e}")
                break
            items = res.get("results", [])
            rows += parse_fda(res, y)
            if len(items) < 1000:
                break
            skip += 1000
        print(f"  {y}: {sum(r['date'].year == y for r in rows)} approved submissions (all application types)")
    df = pd.DataFrame(rows)
    if df.empty:
        print("fda: no approvals returned")
        return
    if not include_anda:
        df = df[df["app_type"].isin(["NDA", "BLA"])].copy()
    df["symbol"] = _fda_symbol(df["sponsor"])
    df["available"] = available_from_date(df["date"]).values
    start, end = pd.Timestamp(f"{since}-01-01"), pd.Timestamp(f"{until}-12-31")
    path = OUT / "fda_approvals.parquet"
    _migrate_fda(path, start, end, include_anda)
    out = store.upsert(path, df, keys=["application", "submission_type", "submission_number"], sort=["date"])
    print(f"fda: {len(out):,} approvals stored")
    big = df[df["original_approval"] & df["app_type"].isin(["NDA", "BLA"])]
    _calendar_merge(pd.DataFrame({"date": big["date"], "time": "", "type": "fda_approval",
                                  "name": "FDA approval: " + big["brands"].str[:60] + " (" + big["sponsor"].fillna("") + ")",
                                  "symbol": big["symbol"], "source": "openFDA"}), start, end)
    return out


def _struct(sm, name):
    s = sm.get(name) or {}
    return s.get("date"), s.get("type")


def parse_trials(res: dict, query: str, symbol: str | None) -> list[dict]:
    rows = []
    for st in res.get("studies", []) or []:
        ps = st.get("protocolSection", {})
        idm, sm, dm = ps.get("identificationModule", {}), ps.get("statusModule", {}), ps.get("designModule", {})
        lead = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name")
        r = {"sponsor_query": query, "symbol": symbol, "lead_sponsor": lead, "nct_id": idm.get("nctId"),
             "title": idm.get("briefTitle"), "status": sm.get("overallStatus"),
             "phase": ",".join(dm.get("phases", []) or []),
             "conditions": ", ".join((ps.get("conditionsModule", {}).get("conditions") or [])[:5])}
        for col, key in (("start", "startDateStruct"), ("primary_completion", "primaryCompletionDateStruct"),
                         ("completion", "completionDateStruct"), ("results_posted", "resultsFirstPostDateStruct"),
                         ("first_posted", "studyFirstPostDateStruct"), ("last_update_posted", "lastUpdatePostDateStruct")):
            r[col], r[f"{col}_type"] = _struct(sm, key)
        rows.append(r)
    return rows


def _targets(sponsors=None, tickers=None) -> list[tuple[str, str | None]]:
    if sponsors:
        inv = {n.lower(): t for t, ns in CT_SPONSORS.items() for n in ns}
        return [(s, inv.get(s.lower())) for s in sponsors]
    out = []
    names = None
    for t in tickers or config.BIOTECH:
        if t in CT_SPONSORS:
            out += [(n, t) for n in CT_SPONSORS[t]]
        else:                                           # untracked ticker: SEC name minus suffixes
            names = names if names is not None else _names_map()
            if t in names:
                out.append((names[t], t))
    return out


def trials(sponsors=None, collaborations=False, fetched_at: pd.Timestamp | None = None):
    """collaborations=True searches query.spons (lead OR collaborator) instead of query.lead."""
    fetched_at = fetched_at or pd.Timestamp.now(tz=config.TZ)
    param = "query.spons" if collaborations else "query.lead"
    rows = []
    for sp, sym in _targets(sponsors):
        token, n, seen = None, 0, set()
        while True:
            params = {param: sp, "pageSize": 1000, "format": "json", "fields": CT_FIELDS}
            if token:
                params["pageToken"] = token
            try:
                res = json.loads(http.get(CT_API, params=params, min_interval=0.3))
            except Exception as e:
                print(f"  {sp}: {str(e)[:120]}")
                break
            got = parse_trials(res, sp, sym)
            rows += got
            n += len(got)
            token = res.get("nextPageToken")
            if not token or not got or token in seen:
                break
            seen.add(token)
        print(f"  {sp}: {n} studies")
    return save_trials(rows, fetched_at)


def save_trials(rows: list[dict], fetched_at: pd.Timestamp):
    df = pd.DataFrame(rows)
    if df.empty or "nct_id" not in df:
        print("trials: no studies returned")
        return None
    df = df.dropna(subset=["nct_id"]).drop_duplicates("nct_id", keep="first").copy()
    for c in ("start", "primary_completion", "completion", "results_posted", "first_posted", "last_update_posted"):
        df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
    df["fetched_at"] = fetched_at.tz_convert(config.TZ)
    df["fetched_date"] = df["fetched_at"].dt.tz_localize(None).dt.normalize()
    fetch_avail = available_from_ts(df["fetched_at"]).values
    posted_avail = available_from_date(df["last_update_posted"]).values
    df["available"] = pd.Series(posted_avail).where(pd.notna(posted_avail), pd.Series(fetch_avail)).values
    df["available"] = df["available"].astype("datetime64[ns]")
    store.upsert(OUT / "clinical_trials_snapshots.parquet", df, keys=["nct_id", "fetched_date"],
                 sort=["fetched_date", "nct_id"])
    out = store.upsert(OUT / "clinical_trials.parquet", df, keys=["nct_id"], sort=["nct_id"])
    print(f"trials: {len(df):,} fetched, {len(out):,} known")
    return out


def _names_map() -> dict[str, str]:
    try:
        s = pd.read_parquet(config.FUNDAMENTALS / "sectors.parquet").set_index("symbol")["name"]
        return {t: re.sub(r"\b(INC|CORP|CORPORATION|PLC|LTD|N\.?V\.?|SE|AG|HOLDINGS?)\b\.?", "", str(n).upper()).strip(" ,.")
                for t, n in s.items()}
    except Exception:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fda", "trials"])
    ap.add_argument("--since", type=int, default=2010)
    ap.add_argument("--include-anda", action="store_true", help="keep ANDA generic approvals")
    ap.add_argument("--sponsors", nargs="*")
    ap.add_argument("--collaborations", action="store_true", help="also trials where the sponsor is a collaborator")
    a = ap.parse_args(argv)
    if a.what == "fda":
        fda(a.since, include_anda=a.include_anda)
    else:
        trials(a.sponsors, collaborations=a.collaborations)


if __name__ == "__main__":
    main()
