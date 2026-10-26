"""Investor sentiment and leverage surveys, each with an honest `available` date.

  * AAII Sentiment Survey (weekly): % bullish / neutral / bearish individual investors.
    The survey week closes Wednesday night; the spreadsheet dates rows by the Thursday it is
    reported. Release time on Thursday is not guaranteed before 09:30 ET, so
    available = reported Thursday + 1 business day (Friday).
  * NAAIM Exposure Index (weekly): average equity exposure of active managers, asked at the
    Wednesday close. Each week's "USE_Data-since-Inception_<Wed>.xlsx" is uploaded on Thursday
    (10:00-12:00 ET in the WordPress media timestamps). available = first business day after
    the upload of the first file containing the row; rows older than the media library
    (pre May 2024) use Wednesday + 2 business days (Friday). NOTE: since 2026-08-01 NAAIM is
    subscription-only with a 3-month public delay; the last public file is 2026-08-19.
  * FINRA margin statistics (monthly, $ millions): debit balances in margin accounts and free
    credit balances. Published around the third week of the following month: available =
    first business day after the 22nd of the following month; a month first seen within 14
    days of that date gets the later of the rule and the next session after we first saw it
    (first-seen availability is kept on later runs).
  * CNN Fear & Greed (daily, ~1 year of history per call): composite score + its 7 inputs.
    Values are the end-of-day reading; available = date + 1 business day. The endpoint answers
    HTTP 418 to scripted requests without browser headers; this connector does not spoof them.
    Save the JSON from a browser to data/raw/cnn/fear_greed.json to load it by hand.
  * Not connected: ICI weekly fund flows and money-market assets (ici.org returns HTTP 403 /
    Akamai "Access Denied" to every scripted request); Investors Intelligence (paid).

Outputs (data/lake/macro/, all upserted, never replaced):
  sentiment.parquet   long table: source, series, date (period / survey date), value,
                      release (when published, if known), available, fetched_at
  Series: aaii_bullish, aaii_neutral, aaii_bearish (fractions 0-1), aaii_bull_bear (spread),
          aaii_bullish_8wk; naaim_mean, naaim_bearish, naaim_q1, naaim_median, naaim_q3,
          naaim_bullish, naaim_stdev, naaim_sp500; finra_debit, finra_free_credit_cash,
          finra_free_credit_margin ($ millions); cnn_fg (0-100) and cnn_<component> raw inputs.

Usage:  python -m lab.data.sentiment_dl [--only aaii naaim finra cnn]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import struct
import zipfile
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import pandas as pd

from lab import config
from lab.data import http, store

BDAY = pd.offsets.BDay()
OUT = config.MACRO / "sentiment.parquet"
RAW = config.RAW / "sentiment"
KEYS = ["source", "series", "date"]

AAII_URL = "https://www.aaii.com/files/surveys/sentiment.xls"
NAAIM_MEDIA = "https://naaim.org/wp-json/wp/v2/media"
FINRA_URL = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"
CNN_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"


def _now_ny() -> pd.Timestamp:
    return pd.Timestamp.now(tz=config.TZ)


# ====================================================================== spreadsheet readers
# No xlrd/openpyxl in the venv, so: a minimal OLE2 + BIFF8 reader for .xls (numbers, RK,
# MULRK, shared strings, cached formula numbers) and a zip+xml reader for .xlsx.
def _ole_stream(blob: bytes, names=("Workbook", "Book")) -> bytes:
    if blob[:8] != bytes.fromhex("D0CF11E0A1B11AE1"):
        raise ValueError("not an OLE2 (.xls) file")
    ssz = 1 << struct.unpack_from("<H", blob, 0x1E)[0]
    mssz = 1 << struct.unpack_from("<H", blob, 0x20)[0]
    n_fat, dir_start = struct.unpack_from("<II", blob, 0x2C)
    cutoff, mfat_start, n_mfat, difat_start, n_difat = struct.unpack_from("<IIIII", blob, 0x38)

    def sector(i):
        return blob[512 + i * ssz: 512 + (i + 1) * ssz]

    difat = list(struct.unpack_from("<109I", blob, 0x4C))
    s = difat_start
    for _ in range(n_difat):
        d = struct.unpack(f"<{ssz // 4}I", sector(s))
        difat += d[:-1]
        s = d[-1]
    fat = []
    for i in difat[:n_fat]:
        fat += struct.unpack(f"<{ssz // 4}I", sector(i))

    def chain(start):
        out, s, seen = [], start, 0
        while s < 0xFFFFFFFA and seen < len(fat) + 1:
            out.append(s)
            s = fat[s]
            seen += 1
        return out

    dirs = b"".join(sector(i) for i in chain(dir_start))
    entries = []
    for k in range(len(dirs) // 128):
        e = dirs[k * 128:(k + 1) * 128]
        nlen = struct.unpack_from("<H", e, 64)[0]
        name = e[:max(nlen - 2, 0)].decode("utf-16-le", "ignore")
        etype = e[66]
        start, size = struct.unpack_from("<II", e, 116)
        entries.append((name, etype, start, size))
    root = entries[0]
    for name, etype, start, size in entries:
        if name in names and etype == 2:
            if size >= cutoff:
                return b"".join(sector(i) for i in chain(start))[:size]
            mini = b"".join(sector(i) for i in chain(root[2]))           # mini stream lives in root
            mfat = []
            for i in chain(mfat_start):
                mfat += struct.unpack(f"<{ssz // 4}I", sector(i))
            out, s = [], start
            while s < 0xFFFFFFFA:
                out.append(mini[s * mssz:(s + 1) * mssz])
                s = mfat[s]
            return b"".join(out)[:size]
    raise ValueError("no Workbook stream in the .xls")


def _rk(v: int) -> float:
    if v & 2:
        x = float(v >> 2 if v < 0x80000000 else (v >> 2) - (1 << 30))
    else:
        x = struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFC) << 32))[0]
    return x / 100 if v & 1 else x


def _sst(chunks: list[bytes]) -> list[str]:
    """Shared string table; strings may continue across CONTINUE records (each continuation
    of character data starts with a fresh option-flags byte)."""
    ci, pos = 0, 8
    buf = chunks[0]
    total = struct.unpack_from("<I", buf, 4)[0]

    def take(n):
        nonlocal ci, pos, buf
        out = b""
        while n > 0:
            if pos >= len(buf):
                ci += 1
                buf, pos = chunks[ci], 0
            k = min(n, len(buf) - pos)
            out += buf[pos:pos + k]
            pos += k
            n -= k
        return out

    out = []
    for _ in range(total):
        if pos >= len(buf):
            if ci + 1 >= len(chunks):
                break
            ci += 1
            buf, pos = chunks[ci], 0
        cch = struct.unpack("<H", take(2))[0]
        flags = take(1)[0]
        runs = struct.unpack("<H", take(2))[0] if flags & 0x08 else 0
        ext = struct.unpack("<I", take(4))[0] if flags & 0x04 else 0
        chars, left, wide = [], cch, flags & 1
        while left > 0:
            avail = len(buf) - pos
            if avail <= 0:
                ci += 1
                buf, pos = chunks[ci], 0
                wide = buf[0] & 1                              # new flags byte at a split
                pos = 1
                continue
            n = min(left, avail // 2 if wide else avail)
            if n == 0:                                         # odd byte left in a wide run
                pos = len(buf)
                continue
            raw = buf[pos:pos + n * (2 if wide else 1)]
            chars.append(raw.decode("utf-16-le" if wide else "latin-1"))
            pos += len(raw)
            left -= n
        take(4 * runs + ext)
        out.append("".join(chars))
    return out


def read_xls(blob: bytes, sheet: int = 0) -> dict[tuple[int, int], object]:
    """{(row, col): value} for one sheet of a BIFF8 .xls (numbers as float, text as str)."""
    wb = _ole_stream(blob)
    recs, i = [], 0
    while i + 4 <= len(wb):
        rt, ln = struct.unpack_from("<HH", wb, i)
        recs.append((i, rt, wb[i + 4:i + 4 + ln]))
        i += 4 + ln
    sheets, sst = [], []
    k = 0
    while k < len(recs):
        off, rt, d = recs[k]
        if rt == 0x0085:
            sheets.append(struct.unpack_from("<I", d, 0)[0])
        elif rt == 0x00FC:
            chunks = [d]
            while k + 1 < len(recs) and recs[k + 1][1] == 0x003C:
                k += 1
                chunks.append(recs[k][2])
            sst = _sst(chunks)
        elif rt == 0x000A:                                     # end of globals
            break
        k += 1
    start = sheets[sheet]
    cells = {}
    for off, rt, d in recs:
        if off < start:
            continue
        if rt == 0x000A and off > start:
            break
        if rt == 0x0203:
            r, c = struct.unpack_from("<HH", d)
            cells[(r, c)] = struct.unpack_from("<d", d, 6)[0]
        elif rt == 0x027E:
            r, c = struct.unpack_from("<HH", d)
            cells[(r, c)] = _rk(struct.unpack_from("<I", d, 6)[0])
        elif rt == 0x00BD:
            r, c0 = struct.unpack_from("<HH", d)
            n = (len(d) - 6) // 6
            for j in range(n):
                cells[(r, c0 + j)] = _rk(struct.unpack_from("<I", d, 4 + j * 6 + 2)[0])
        elif rt == 0x00FD:
            r, c = struct.unpack_from("<HH", d)
            idx = struct.unpack_from("<I", d, 6)[0]
            if idx < len(sst):
                cells[(r, c)] = sst[idx]
        elif rt == 0x0006:
            r, c = struct.unpack_from("<HH", d)
            if d[12:14] != b"\xff\xff":
                cells[(r, c)] = struct.unpack_from("<d", d, 6)[0]
    return cells


def read_xlsx(blob: bytes, sheet: int = 0) -> dict[tuple[int, int], object]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(io.BytesIO(blob))
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            strings.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    sheets = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
    sheets.sort(key=lambda n: int(re.findall(r"\d+", n.rsplit("/", 1)[1])[0]))
    root = ET.fromstring(z.read(sheets[sheet]))
    cells = {}
    for c in root.iter(f"{{{ns['m']}}}c"):
        ref = c.get("r")
        m = re.match(r"([A-Z]+)(\d+)", ref)
        col = 0
        for ch in m.group(1):
            col = col * 26 + ord(ch) - 64
        rc = (int(m.group(2)) - 1, col - 1)
        t = c.get("t")
        v = c.find("m:v", ns)
        if t == "inlineStr":
            cells[rc] = "".join(x.text or "" for x in c.iter(f"{{{ns['m']}}}t"))
        elif v is None or v.text is None:
            continue
        elif t == "s":
            cells[rc] = strings[int(v.text)]
        elif t in ("str", "e"):
            cells[rc] = v.text
        else:
            try:
                cells[rc] = float(v.text)
            except ValueError:
                cells[rc] = v.text
    return cells


def _grid(cells: dict) -> pd.DataFrame:
    if not cells:
        return pd.DataFrame()
    nr = max(r for r, _ in cells) + 1
    nc = max(c for _, c in cells) + 1
    g = [[None] * nc for _ in range(nr)]
    for (r, c), v in cells.items():
        g[r][c] = v
    return pd.DataFrame(g)


def _excel_date(x) -> pd.Timestamp | None:
    if isinstance(x, (int, float)) and 1000 < x < 100000:
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(x))
    if isinstance(x, str):
        t = pd.to_datetime(x.strip(), errors="coerce")
        return None if pd.isna(t) else t.normalize()
    return None


def session_after(ts) -> pd.Timestamp:
    """First NY session date whose 09:30 open is after the moment `ts` (naive = NY time)."""
    t = pd.Timestamp(ts)
    t = t.tz_localize(config.TZ) if t.tzinfo is None else t.tz_convert(config.TZ)
    d = t.tz_localize(None).normalize()
    if d.weekday() < 5 and (t.hour, t.minute) < (9, 30):
        return d
    return d + BDAY


def _long(source: str, df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    """wide (date, release, available, <cols>) -> long rows."""
    out = []
    for col, series in cols.items():
        if col not in df:
            continue
        f = df[["date", "release", "available"]].copy()
        f["value"] = pd.to_numeric(df[col], errors="coerce")
        f["series"] = series
        out.append(f.dropna(subset=["value"]))
    o = pd.concat(out, ignore_index=True)
    o["source"] = source
    o["fetched_at"] = _now_ny()
    for c in ("date", "release", "available"):
        o[c] = pd.to_datetime(o[c]).astype("datetime64[us]")
    return o[["source", "series", "date", "value", "release", "available", "fetched_at"]]


# ====================================================================== AAII
def parse_aaii(blob: bytes) -> pd.DataFrame:
    g = _grid(read_xls(blob))
    hdr = None
    for i in range(min(20, len(g))):
        row = [str(x).strip().lower() if x is not None else "" for x in g.iloc[i].tolist()]
        if row[:4] == ["date", "bullish", "neutral", "bearish"]:
            hdr = i
            break
    if hdr is None:
        raise RuntimeError("AAII sheet layout changed: no 'Date, Bullish, Neutral, Bearish' header row")
    label = (str(g.iloc[hdr - 1, 6] or "") + " " + str(g.iloc[hdr, 6] or "")).lower()
    if "spread" not in label:
        raise RuntimeError(f"AAII sheet layout changed: column G is {label!r}, expected Bull-Bear Spread")
    body = g.iloc[hdr + 1:]
    body = body[body[0].map(lambda x: isinstance(x, float)) & body[1].map(lambda x: isinstance(x, float))]
    df = pd.DataFrame({"date": body[0].map(_excel_date), "bullish": body[1], "neutral": body[2],
                       "bearish": body[3], "bullish_8wk": body[5], "bull_bear": body[6]})
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last")
    df["release"] = df["date"]                                  # dated by the reporting Thursday
    df["available"] = df["date"] + BDAY                         # Thursday release time not guaranteed pre-open
    return _long("aaii", df, {"bullish": "aaii_bullish", "neutral": "aaii_neutral", "bearish": "aaii_bearish",
                              "bullish_8wk": "aaii_bullish_8wk", "bull_bear": "aaii_bull_bear"})


def aaii() -> pd.DataFrame:
    blob = http.get(AAII_URL, cache=RAW / "aaii_sentiment.xls",
                    max_age_days=0.5, min_interval=1)
    return parse_aaii(blob)


# ====================================================================== NAAIM
NAAIM_COLS = {"mean": "naaim_mean", "most bearish": "naaim_bearish", "quart 1": "naaim_q1",
              "quart 2": "naaim_median", "quart 3": "naaim_q3", "most bullish": "naaim_bullish",
              "standard deviation": "naaim_stdev", "s&p 500": "naaim_sp500"}


def naaim_files(pages: list[bytes]) -> pd.DataFrame:
    """WordPress media rows -> survey_date (from the file name), published (NY), url."""
    rows = []
    for p in pages:
        for m in json.loads(p):
            url = m.get("source_url", "")
            hit = re.search(r"USE_Data-since-Inception_(\d{4}-\d{2}-\d{2})", url)
            if not hit or not url.endswith(".xlsx"):
                continue
            pub = pd.Timestamp(m.get("date_gmt") or m["date"], tz="UTC" if m.get("date_gmt") else config.TZ)
            rows.append({"survey_date": pd.Timestamp(hit.group(1)), "published": pub.tz_convert(config.TZ), "url": url})
    f = pd.DataFrame(rows)
    if f.empty:
        return f
    return f.sort_values("published").drop_duplicates("survey_date", keep="first").sort_values("survey_date").reset_index(drop=True)


def naaim_available(dates: pd.Series, files: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """release/available per survey Wednesday: the upload of the first file whose survey date
    is within 7 days on/after it; older rows: Wednesday + 2 business days (Thursday release)."""
    rel, av = [], []
    for d in pd.to_datetime(dates):
        cand = files[(files["survey_date"] >= d) & (files["survey_date"] <= d + pd.Timedelta(days=7))] if len(files) else files
        if len(cand):
            pub = cand.iloc[0]["published"]
            rel.append(pub.tz_localize(None).normalize())
            av.append(session_after(pub))
        else:
            rel.append(d + BDAY)
            av.append(d + 2 * BDAY)
    return pd.Series(rel, index=dates.index), pd.Series(av, index=dates.index)


def parse_naaim(blob: bytes, files: pd.DataFrame) -> pd.DataFrame:
    g = _grid(read_xlsx(blob))
    hdr = [str(x).strip().lower() if x is not None else "" for x in g.iloc[0].tolist()]
    if not hdr or hdr[0] != "date":
        raise RuntimeError(f"NAAIM layout changed: first header {hdr[:3]}")
    colmap = {}
    for j, h in enumerate(hdr):
        for k, s in NAAIM_COLS.items():
            if h.startswith(k) and s not in colmap.values():
                colmap[j] = s
    body = g.iloc[1:]
    body = body[body[0].map(lambda x: isinstance(x, float))]
    df = pd.DataFrame({"date": body[0].map(_excel_date)})
    for j, s in colmap.items():
        df[s] = body[j].values
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="first")    # sheet is newest-first; tail has dupes
    df["release"], df["available"] = naaim_available(df["date"], files)
    return _long("naaim", df, {s: s for s in colmap.values()})


def naaim() -> pd.DataFrame:
    pages = []
    for p in range(1, 10):
        blob = http.get(NAAIM_MEDIA, params={"search": "USE_Data", "per_page": 100, "page": p, "orderby": "date",
                                             "_fields": "date,date_gmt,source_url"},
                        cache=RAW / f"naaim_media_p{p}.json", max_age_days=0.5)
        pages.append(blob)
        if len(json.loads(blob)) < 100:
            break
    files = naaim_files(pages)
    if files.empty:
        raise RuntimeError("NAAIM: no USE_Data xlsx in the media library")
    last = files.sort_values("survey_date").iloc[-1]
    blob = http.get(last["url"], cache=RAW / last["url"].rsplit("/", 1)[1])
    if last["survey_date"] < _now_ny().tz_localize(None) - pd.Timedelta(days=21):
        print(f"  naaim: latest public file is {last['survey_date']:%Y-%m-%d} (subscription-only since 2026-08; 3-month public delay)")
    return parse_naaim(blob, files)


# ====================================================================== FINRA margin
FINRA_COLS = {"debit balances": "finra_debit", "free credit balances in customers' cash": "finra_free_credit_cash",
              "free credit balances in customers' securities margin": "finra_free_credit_margin"}


def finra_release(period_end) -> pd.Timestamp:
    p = pd.Timestamp(period_end)
    nxt = (p + pd.offsets.MonthBegin(1)).replace(day=22)
    return nxt


def parse_finra(blob: bytes, fetched: pd.Timestamp | None = None, seen: dict | None = None) -> pd.DataFrame:
    """`seen`: {(series, date): available} already stored (first-seen dates are kept)."""
    g = _grid(read_xlsx(blob))
    hdr = [str(x).strip().lower() if x is not None else "" for x in g.iloc[0].tolist()]
    colmap = {j: s for j, h in enumerate(hdr) for k, s in FINRA_COLS.items() if h.startswith(k)}
    if len(colmap) < 1 or not hdr[0].startswith("year-month"):
        raise RuntimeError(f"FINRA layout changed: {hdr}")
    body = g.iloc[1:]
    body = body[body[0].map(lambda x: isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}", x.strip()) is not None)]
    df = pd.DataFrame({"date": pd.to_datetime(body[0].str.strip() + "-01") + pd.offsets.MonthEnd(0)})
    for j, s in colmap.items():
        df[s] = body[j].values
    fetched = fetched if fetched is not None else _now_ny()
    df["release"] = df["date"].map(finra_release)
    df["available"] = df["release"] + BDAY                     # ~3rd week: after the 22nd, to be safe
    recent = fetched.tz_localize(None).normalize() < df["release"] + pd.Timedelta(days=14)   # first seen near release
    df.loc[recent, "available"] = df.loc[recent, "available"].clip(lower=session_after(fetched))
    out = _long("finra", df, {s: s for s in colmap.values()})
    if seen:
        key = list(zip(out["series"], out["date"]))
        old = pd.Series([seen.get(k) for k in key], index=out.index)
        out.loc[old.notna(), "available"] = pd.to_datetime(old[old.notna()]).astype("datetime64[us]")
    return out


def finra() -> pd.DataFrame:
    blob = http.get(FINRA_URL, cache=RAW / "finra_margin.xlsx", max_age_days=1)
    seen = {}
    if OUT.exists():
        o = pd.read_parquet(OUT)
        o = o[o["source"] == "finra"]
        seen = {(s, pd.Timestamp(d)): a for s, d, a in zip(o["series"], o["date"], o["available"])}
    return parse_finra(blob, seen=seen)


# ====================================================================== CNN Fear & Greed
def parse_cnn(blob: bytes) -> pd.DataFrame:
    d = json.loads(blob)
    rows = []
    for k, v in d.items():
        if not isinstance(v, dict) or "data" not in v:
            continue
        series = "cnn_fg" if k == "fear_and_greed_historical" else f"cnn_{k}"
        for p in v["data"]:
            rows.append({"series": series, "x": p["x"], "value": p["y"]})
    if not rows:
        raise RuntimeError("CNN Fear & Greed: no historical series in the payload")
    f = pd.DataFrame(rows)
    f["date"] = pd.to_datetime(f["x"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    f = f.sort_values("x").drop_duplicates(["series", "date"], keep="last")   # last reading of the day
    f = f[f["date"].dt.day_of_week < 5]
    f["release"] = f["date"]
    f["available"] = f["date"] + BDAY
    f["source"] = "cnn"
    f["fetched_at"] = _now_ny()
    for c in ("date", "release", "available"):
        f[c] = f[c].astype("datetime64[us]")
    return f[["source", "series", "date", "value", "release", "available", "fetched_at"]].reset_index(drop=True)


def cnn() -> pd.DataFrame:
    manual = config.RAW / "cnn" / "fear_greed.json"
    try:
        blob = http.get(CNN_URL, retries=1, timeout=30)
    except Exception as e:
        if manual.exists():
            print(f"  cnn: download failed ({e}); using {manual}")
            blob = manual.read_bytes()
        else:
            raise SystemExit(f"CNN Fear & Greed blocked ({e}); the endpoint only serves browser User-Agents, "
                             f"which this connector does not impersonate. Save the graphdata JSON from a browser to {manual}")
    return parse_cnn(blob)


# ====================================================================== runner
SOURCES = {"aaii": aaii, "naaim": naaim, "finra": finra, "cnn": cnn}
NOT_CONNECTED = {"ici_flows": "ici.org answers HTTP 403 (Akamai Access Denied) to scripted requests",
                 "ici_mmf": "ici.org answers HTTP 403 (Akamai Access Denied) to scripted requests",
                 "investors_intelligence": "paid subscription"}


def run(only=None) -> dict:
    report, frames = {}, []
    for name in (only or SOURCES):
        try:
            df = SOURCES[name]()
            frames.append(df)
            report[name] = f"{len(df):,} rows, {df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}"
        except SystemExit as e:
            report[name] = f"skipped ({e})"
        except Exception as e:
            report[name] = f"FAILED ({e})"
    if frames:
        store.upsert(OUT, pd.concat(frames, ignore_index=True), keys=KEYS, sort=KEYS)
    for k, v in NOT_CONNECTED.items():
        report[k] = f"not connected: {v}"
    for k, v in report.items():
        print(f"  {k:24s} {v}")
    if not frames:
        raise SystemExit("no sentiment source succeeded")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SOURCES))
    run(ap.parse_args().only)


if __name__ == "__main__":
    main()
