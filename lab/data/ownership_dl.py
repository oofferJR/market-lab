"""Who's buying: insiders, hedge funds, Congress, short sellers. All free, official sources.

  insiders   SEC Form 3/4/5 bulk datasets (quarterly zips since 2006): every insider
             buy/sell with owner name, title, shares, price, filing date.
             Code P = open-market purchase (the informative one), S = sale.
             4/A and 5/A amendments replace the transactions they amend.
  13f        SEC Form 13F bulk datasets: quarterly holdings of every institution with
             >$100M. Kept: one row per filing (manager-quarter), per-issuer totals (how many
             funds hold it, total value in DOLLARS) and full positions for managers listed
             in config/managers.txt. VALUE was in $1000s before 2023-01-03; normalized.
  congress   House Clerk financial-disclosure index: every Periodic Transaction Report
             (stock trade filing) with member, date and PDF link. The agent can read the PDF.
  shorts     FINRA daily short-sale volume for every ticker (Reg SHO files). CNMS = the
             consolidated OFF-EXCHANGE (TRF/ADF/ORF) volume only, not total market volume.

Every table has `available` = first NYSE session the row could be known before the open.
Every writer merges into the existing parquet (re-runs and --since runs add, never wipe).

    export MARKET_LAB_UA="Your Name you@email.com"
    python -m lab.data.ownership_dl insiders --since 2015
    python -m lab.data.ownership_dl 13f --since 2020
    python -m lab.data.ownership_dl congress --since 2014
    python -m lab.data.ownership_dl shorts --start 2018-08-01
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import date

import pandas as pd

from lab import config
from lab.data import http
from lab.data.edgar_dl import NYSE_HOLIDAYS, next_session, require_ua, session_on_or_after
from lab.data.store import upsert

OUT = config.LAKE / "ownership"
OUT.mkdir(parents=True, exist_ok=True)
SEC = "https://www.sec.gov"
MANAGERS = config.ROOT / "config" / "managers.txt"
F13_DOLLARS_FROM = pd.Timestamp("2023-01-03")   # 13F VALUE: $1000s before, whole dollars from this filing date
F13_DEADLINE_DAYS = 45


def _sec_date(s: pd.Series) -> pd.Series:
    """SEC bulk files use 31-JUL-2026; fall back to anything else pandas understands."""
    d = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    rest = d.isna() & s.notna()
    if rest.any():
        d[rest] = pd.to_datetime(s[rest], errors="coerce", format="mixed")
    return d


def _fill_available(path, date_col):
    """Rows written by older versions of this connector have no `available`: backfill."""
    df = pd.read_parquet(path)
    if "available" not in df or df["available"].isna().any():
        av = next_session(df[date_col])
        df["available"] = df["available"].fillna(av) if "available" in df else av
        df.to_parquet(path, index=False)
    return df


def _zip_links(page: str, since: int) -> list[str]:
    html = http.get(f"{SEC}{page}", min_interval=0.15, max_age_days=1,
                    cache=config.RAW / "sec" / (page.strip("/").replace("/", "_") + ".html")).decode("utf-8", "ignore")
    links = sorted(set(re.findall(r'href="([^"]+\.zip)"', html)))
    keep, seen = [], set()
    for l in links:
        name = l.split("/")[-1]
        years = [int(y) for y in re.findall(r"(20\d\d)", name)]   # 01dec2025-28feb2026 -> 2026 counts
        if name in seen or not years or max(years) < since:
            continue
        seen.add(name)
        keep.append(l if l.startswith("http") else SEC + (l if l.startswith("/") else "/" + l))
    return keep


def _tsv(z: zipfile.ZipFile, name: str, usecols=None) -> pd.DataFrame:
    member = next((m for m in z.namelist() if m.upper().endswith(name.upper())), None)
    if member is None:
        return pd.DataFrame()
    hdr = pd.read_csv(z.open(member), sep="\t", nrows=0).columns
    cols = [c for c in usecols if c in hdr] if usecols else None
    return pd.read_csv(z.open(member), sep="\t", dtype=str, usecols=cols, on_bad_lines="skip",
                       low_memory=False, quoting=csv.QUOTE_NONE)


# ---------------------------------------------------------------- insiders (Forms 3/4/5)
def parse_insider_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        sub = _tsv(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DATE_OF_ORIG_SUB",
                                         "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"])
        own = _tsv(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME",
                                              "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
        tr = _tsv(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE",
                                            "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                            "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS",
                                            "DIRECT_INDIRECT_OWNERSHIP"])
    if tr.empty:
        return pd.DataFrame()
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A", "5", "5/A"])]       # Form 3 = holdings only
    own = own.drop_duplicates("ACCESSION_NUMBER")                       # joint filings: first owner
    df = tr.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(own, on="ACCESSION_NUMBER", how="left")
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={"issuertradingsymbol": "symbol", "issuername": "issuer", "issuercik": "issuer_cik",
                            "rptownercik": "owner_cik", "rptownername": "owner",
                            "rptowner_relationship": "relationship", "rptowner_title": "title",
                            "trans_acquired_disp_cd": "acq_disp"})
    for c in ("trans_date", "filing_date", "period_of_report", "date_of_orig_sub"):
        df[c] = _sec_date(df[c])
    for c in ("trans_shares", "trans_pricepershare", "shrs_ownd_folwng_trans"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["value_usd"] = df["trans_shares"] * df["trans_pricepershare"]
    df["symbol"] = df["symbol"].str.upper().str.strip()
    # filing date only (Form 4 can be accepted until 22:00 ET) -> usable from the next session
    df["available"] = next_session(df["filing_date"])
    return df


def collapse_insider_amendments(df: pd.DataFrame) -> pd.DataFrame:
    """A 4/A (5/A) replaces what it amends instead of adding a duplicate trade:
    1) the original it names (same issuer + owner, filed on DATE_OF_ORIG_SUB) loses its
       rows for every (trans_date, trans_code) the amendment restates;
    2) any earlier row with the same issuer/owner/trans_date/code/shares as a later
       amendment row is dropped (latest accession wins)."""
    if df.empty or "document_type" not in df:
        return df
    df = df.reset_index(drop=True)
    is_am = df["document_type"].astype(str).str.endswith("/A")
    if not is_am.any():
        return df
    am, drop = df[is_am], pd.Series(False, index=df.index)
    # rule 1: linked original
    link = am[["issuer_cik", "owner_cik", "date_of_orig_sub", "trans_date", "trans_code"]].dropna(
        subset=["date_of_orig_sub"]).drop_duplicates()
    if len(link):
        cand = df[~is_am].reset_index().merge(
            link, left_on=["issuer_cik", "owner_cik", "filing_date", "trans_date", "trans_code"],
            right_on=["issuer_cik", "owner_cik", "date_of_orig_sub", "trans_date", "trans_code"], how="inner")
        drop[cand["index"].unique()] = True
    # rule 2: same trade key, keep the latest accession
    key = ["issuer_cik", "owner_cik", "trans_date", "trans_code", "trans_shares"]
    latest = am.sort_values(["filing_date", "accession_number"]).drop_duplicates(key, keep="last")[
        key + ["accession_number", "filing_date"]].rename(columns={"accession_number": "_am_acc", "filing_date": "_am_fd"})
    m = df.reset_index().merge(latest, on=key, how="inner")
    m = m[(m["accession_number"] != m["_am_acc"]) & (m["filing_date"] <= m["_am_fd"])]
    drop[m["index"].unique()] = True
    return df[~drop].reset_index(drop=True)


def _write_insiders(new: pd.DataFrame) -> pd.DataFrame:
    p = OUT / "insider_trades.parquet"
    if p.exists():   # files from the previous version have no row key: drop their rows we are re-loading
        old = pd.read_parquet(p)
        if "nonderiv_trans_sk" not in old or old["nonderiv_trans_sk"].isna().any():
            legacy = old["nonderiv_trans_sk"].isna() if "nonderiv_trans_sk" in old else pd.Series(True, index=old.index)
            old[~(legacy & old["accession_number"].isin(set(new["accession_number"])))].to_parquet(p, index=False)
    out = upsert(p, new, ["accession_number", "nonderiv_trans_sk"])
    out = collapse_insider_amendments(out).sort_values(["filing_date", "accession_number"]).reset_index(drop=True)
    out.to_parquet(p, index=False)
    return _fill_available(p, "filing_date")


def insiders(since=2015):
    require_ua()
    frames = []
    for url in _zip_links("/data-research/sec-markets-data/insider-transactions-data-sets", since):
        raw = http.get(url, min_interval=0.15, timeout=300, cache=config.RAW / "sec_insider" / url.split("/")[-1])
        df = parse_insider_zip(raw)
        if len(df):
            frames.append(df)
        print(f"  {url.split('/')[-1]}: {len(df):,} transactions")
    if not frames:
        return
    out = _write_insiders(pd.concat(frames, ignore_index=True))
    print(f"insiders: {len(out):,} rows; open-market buys: {(out['trans_code'] == 'P').sum():,}")


# ---------------------------------------------------------------- 13F
def f13_deadline(period: pd.Series) -> pd.Series:
    """Filing deadline: 45 days after quarter end, rolled to the next business day."""
    return session_on_or_after(pd.to_datetime(period) + pd.Timedelta(days=F13_DEADLINE_DAYS))


def select_f13(fl: pd.DataFrame) -> set[str]:
    """Which filings make up each manager-quarter: the latest original-or-RESTATEMENT
    (a restatement replaces the whole report), plus every NEW HOLDINGS amendment filed
    after it (those add positions)."""
    keep = set()
    fl = fl.sort_values(["filing_date", "accession_number"])
    for _, g in fl.groupby(["cik", "period"], sort=False):
        typ = g["amendment_type"].fillna("").astype(str).str.upper()
        base_mask = (g["submission_type"] == "13F-HR") | typ.str.contains("RESTATE")
        if base_mask.any():
            pos = g.index.get_loc(g.index[base_mask.to_numpy()][-1])
            after = g.iloc[pos + 1:]
            keep.add(g.iloc[pos]["accession_number"])
            keep.update(after.loc[after["amendment_type"].fillna("").str.upper().str.contains("NEW"), "accession_number"])
        else:
            keep.update(g["accession_number"])
    return keep


def parse_f13_zip(raw: bytes, watch: list[str], src: str):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        sub = _tsv(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"])
        cov = _tsv(z, "COVERPAGE.tsv", ["ACCESSION_NUMBER", "FILINGMANAGER_NAME", "ISAMENDMENT", "AMENDMENTTYPE", "REPORTTYPE"])
        info = _tsv(z, "INFOTABLE.tsv", ["ACCESSION_NUMBER", "INFOTABLE_SK", "NAMEOFISSUER", "CUSIP", "VALUE",
                                         "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
    if sub.empty or "SUBMISSIONTYPE" not in sub:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    fl = sub[sub["SUBMISSIONTYPE"].isin(["13F-HR", "13F-HR/A"])].merge(cov, on="ACCESSION_NUMBER", how="left")
    fl.columns = [c.lower() for c in fl.columns]
    fl = fl.rename(columns={"submissiontype": "submission_type", "periodofreport": "period",
                            "filingmanager_name": "manager", "amendmenttype": "amendment_type",
                            "isamendment": "is_amendment", "reporttype": "report_type"})
    fl["filing_date"], fl["period"] = _sec_date(fl["filing_date"]), _sec_date(fl["period"])
    fl["available"] = next_session(fl["filing_date"])
    fl["deadline"] = f13_deadline(fl["period"])
    fl["on_time"] = fl["filing_date"] <= fl["deadline"]
    fl["value_scale"] = (fl["filing_date"] < F13_DOLLARS_FROM).map({True: 1000, False: 1})
    fl["src"] = src
    if info.empty or fl.empty:
        return fl, pd.DataFrame(), pd.DataFrame()
    info.columns = [c.lower() for c in info.columns]
    df = info.merge(fl[["accession_number", "cik", "manager", "period", "filing_date", "available", "submission_type",
                        "amendment_type", "on_time", "value_scale"]], on="accession_number", how="inner")
    df["value_usd"] = pd.to_numeric(df["value"], errors="coerce") * df["value_scale"]
    df["sshprnamt"] = pd.to_numeric(df["sshprnamt"], errors="coerce")
    df = df.drop(columns=["value", "value_scale"])
    # issuer totals: on-time filings only, amendments resolved, common/ETF share positions (no options, no bonds)
    ontime = fl[fl["on_time"]]
    inc = select_f13(ontime) if len(ontime) else set()
    fl["in_totals"] = fl["accession_number"].isin(inc)
    t = df[df["accession_number"].isin(inc) & df["putcall"].isna() & (df["sshprnamttype"].fillna("SH") == "SH")]
    part = t.groupby(["period", "cusip"]).agg(
        nameofissuer=("nameofissuer", "first"), n_managers=("cik", "nunique"), total_value_usd=("value_usd", "sum"),
        total_shares=("sshprnamt", "sum"), max_filing_date=("filing_date", "max")).reset_index()
    part["src"] = src
    pos = pd.DataFrame()
    if watch:
        pos = df[df["manager"].str.upper().str.contains("|".join(map(re.escape, watch)), na=False)]
    return fl, part, pos


def build_f13_totals(partials: pd.DataFrame) -> pd.DataFrame:
    """Sum the per-file partial aggregates (each file covers a disjoint filing-date window).
    available = first session after the 45-day deadline: only on-time filings are counted,
    so the number was fully public by then and is never revised by late filers/amendments."""
    a = partials.groupby(["period", "cusip"]).agg(
        nameofissuer=("nameofissuer", "first"), n_managers=("n_managers", "sum"),
        total_value_usd=("total_value_usd", "sum"), total_shares=("total_shares", "sum"),
        max_filing_date=("max_filing_date", "max")).reset_index()
    a["deadline"] = f13_deadline(a["period"])
    a["available"] = next_session(a["deadline"])
    return a.sort_values(["period", "cusip"]).reset_index(drop=True)


def thirteen_f(since=2020):
    require_ua()
    watch = [l.strip().upper() for l in MANAGERS.read_text().splitlines() if l.strip() and not l.startswith("#")] \
        if MANAGERS.exists() else []
    for url in _zip_links("/data-research/sec-markets-data/form-13f-data-sets", since):
        name = url.split("/")[-1]
        raw = http.get(url, min_interval=0.15, timeout=600, cache=config.RAW / "sec_13f" / name)
        fl, part, pos = parse_f13_zip(raw, watch, name)
        # write per file (each zip is ~3M positions): every write merges, so a crash loses nothing
        if len(fl):
            upsert(OUT / "f13_filings.parquet", fl, ["accession_number"], sort=["filing_date", "accession_number"])
        if len(part):
            upsert(OUT / "f13_issuer_partials.parquet", part, ["src", "period", "cusip"])
        wp = OUT / "f13_watchlist_positions.parquet"
        if len(pos) and wp.exists() and "infotable_sk" not in pd.read_parquet(wp).columns:
            wp.rename(wp.with_suffix(".legacy.parquet"))   # old layout (no row key / manager CIK): rebuilt from cached zips
        if len(pos):
            p = upsert(OUT / "f13_watchlist_positions.parquet", pos, ["accession_number", "infotable_sk"])
            fl_all = p.drop_duplicates("accession_number")[["accession_number", "cik", "period", "filing_date",
                                                           "submission_type", "amendment_type"]]
            p[p["accession_number"].isin(select_f13(fl_all))].reset_index(drop=True).to_parquet(
                OUT / "f13_watchlist_positions.parquet", index=False)
        print(f"  {name}: {len(fl):,} filings, {len(part):,} issuer rows")
    pp = OUT / "f13_issuer_partials.parquet"
    if pp.exists():
        build_f13_totals(pd.read_parquet(pp)).to_parquet(OUT / "f13_issuer_totals.parquet", index=False)


# ---------------------------------------------------------------- House PTRs
def parse_house_zip(raw: bytes, y: int) -> pd.DataFrame:
    """{y}FD.zip holds {y}FD.xml and {y}FD.txt (same index). Columns vary by year: older
    files add `Filing Year`/`DisclosureType` and mark PTRs with DisclosureType=PTR,
    newer ones use FilingType=P. XML is preferred (immune to quotes/tabs in names)."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        xmlm = next((m for m in names if m.lower().endswith(".xml")), None)
        txtm = next((m for m in names if m.lower().endswith(".txt")), None)
        df = pd.DataFrame()
        if xmlm:
            try:
                root = ET.fromstring(z.read(xmlm))
                df = pd.DataFrame([{c.tag: (c.text or "").strip() for c in m} for m in root.iter("Member")])
            except ET.ParseError:
                df = pd.DataFrame()
        if df.empty and txtm:
            b = z.read(txtm)
            try:
                s = b.decode("utf-8-sig")
            except UnicodeDecodeError:
                s = b.decode("latin-1")
            df = pd.read_csv(io.StringIO(s), sep="\t", dtype=str, quoting=csv.QUOTE_NONE).fillna("")
    if df.empty:
        return df
    df.columns = [c.replace(" ", "") for c in df.columns]
    ft = df.get("FilingType", pd.Series("", index=df.index)).fillna("")
    dt = df.get("DisclosureType", pd.Series("", index=df.index)).fillna("")
    df = df[(ft == "P") | (dt.str.upper() == "PTR")].copy()
    if df.empty:
        return df
    yr = pd.to_numeric(df.get("Year", y), errors="coerce").fillna(y).astype(int).astype(str)
    out = pd.DataFrame({
        "member": (df["First"].fillna("") + " " + df["Last"].fillna("")).str.strip(),
        "district": df.get("StateDst"), "year": yr.astype(int), "filing_type": df.get("FilingType"),
        "filing_date": pd.to_datetime(df["FilingDate"], errors="coerce", format="mixed"),
        "DocID": df["DocID"].astype(str).str.strip(),
    })
    out["pdf"] = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/" + yr + "/" + out["DocID"] + ".pdf"
    out["available"] = next_session(out["filing_date"])     # date only: next session
    return out.reset_index(drop=True)


def congress(since=2014):
    rows = []
    this = date.today().year
    for y in range(since, this + 1):
        try:  # past years still receive late filings, so cached copies expire
            raw = http.get(f"https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{y}FD.zip", timeout=120,
                           cache=config.RAW / "house" / f"{y}FD.zip", max_age_days=1 if y >= this - 1 else 30)
        except Exception as e:
            print(f"  {y}: {e}")
            continue
        df = parse_house_zip(raw, y)
        if len(df):
            rows.append(df)
        print(f"  {y}: {len(df)} trade reports")
    if rows:
        upsert(OUT / "house_trade_reports.parquet", pd.concat(rows, ignore_index=True), ["DocID"],
               sort=["filing_date", "DocID"])
        _fill_available(OUT / "house_trade_reports.parquet", "filing_date")


# ---------------------------------------------------------------- FINRA short volume
def parse_finra(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str)
    df = df[pd.to_numeric(df["ShortVolume"], errors="coerce").notna()].copy()   # drops the record-count footer
    df = df.rename(columns={"Date": "date", "Symbol": "symbol", "ShortVolume": "short_volume",
                            "ShortExemptVolume": "short_exempt_volume", "TotalVolume": "total_volume",
                            "Market": "markets"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ("short_volume", "short_exempt_volume", "total_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["short_ratio"] = df["short_volume"] / df["total_volume"]
    df["available"] = next_session(df["date"])          # file posts ~18:00 ET on day D
    cols = ["date", "symbol", "short_volume", "short_exempt_volume", "total_volume", "short_ratio", "markets", "available"]
    return df[[c for c in cols if c in df.columns]]


def shorts(start="2018-08-01", end=None):
    now = pd.Timestamp.now(tz=config.TZ)
    if end is None:   # today's file appears ~18:00 ET
        end = now.normalize() if now.hour >= 19 else now.normalize() - pd.Timedelta(days=1)
    end = pd.Timestamp(end).tz_localize(None) if pd.Timestamp(end).tz is not None else pd.Timestamp(end)
    p = OUT / "finra_short_volume.parquet"
    done = set(pd.to_datetime(pd.read_parquet(p, columns=["date"])["date"]).dt.normalize()) if p.exists() else set()
    days = pd.bdate_range(start, end, freq="C", holidays=list(NYSE_HOLIDAYS))
    frames = []
    for d in days:
        if d in done:
            continue
        try:  # missing files return 403 (not 404): don't burn the full retry budget on them
            raw = http.get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d:%Y%m%d}.txt",
                           ok404=True, min_interval=0.1, retries=2)
        except Exception:
            continue
        if not raw:
            continue
        frames.append(parse_finra(raw))
        print(f"\r{d:%Y-%m-%d}", end="")
        if len(frames) >= 120:
            upsert(p, pd.concat(frames, ignore_index=True), ["date", "symbol"]); frames = []
    if frames:
        upsert(p, pd.concat(frames, ignore_index=True), ["date", "symbol"], sort=["date", "symbol"])
    if p.exists():
        _fill_available(p, "date")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["insiders", "13f", "congress", "shorts"])
    ap.add_argument("--since", type=int, default=2015)
    ap.add_argument("--start", default="2018-08-01")
    a = ap.parse_args()
    if a.what == "insiders":
        insiders(a.since)
    elif a.what == "13f":
        thirteen_f(max(a.since, 2013))
    elif a.what == "congress":
        congress(max(a.since, 2008))
    else:
        shorts(a.start)


if __name__ == "__main__":
    main()
