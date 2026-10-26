"""World events (wars, strikes, sanctions, protests, diplomacy) from GDELT. Free, no key.

GDELT machine-codes global news into events (who did what to whom, where, how many
articles covered it, tone). One file per day since April 2013. This connector streams
each day and keeps only compact aggregates plus the day's most-covered conflict events
(with source URLs an AI agent can read), so 13 years ends up a few MB instead of ~30 GB.

    python -m lab.data.gdelt_dl --start 2013-04-01

Output:
  news/gdelt_daily.parquet   one row per day: conflict intensity overall and by hotspot,
                             sanctions/coercion, protests, tone, z-scores vs the prior 60d
  news/gdelt_top.parquet     top 15 most-covered conflict/coercion events per day + URLs

Point-in-time: the file for day D covers events through 23:59 UTC on D and is published
around 07:00 UTC (03:00 ET) on D+1, i.e. before that day's 09:30 ET open. `date` = D (the
GDELT/UTC day); `available` = D + 1 business day. Join on `available`, never on `date`:
day D's news is not knowable during D's session.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd

from lab import config
from lab.data import http, store

URL = "https://data.gdeltproject.org/events/{d}.export.CSV.zip"

# column positions (GDELT 1.0 daily files, 58 columns; 2.0 files have 61)
IDX = {58: dict(a1=6, a2=16, root=28, quad=29, gold=30, ment=31, arts=33, tone=34, geo=51, geoname=50, url=57),
       61: dict(a1=6, a2=16, root=28, quad=29, gold=30, ment=31, arts=33, tone=34, geo=53, geoname=52, url=60)}

# FIPS country codes of hotspots that move oil, defense, chips or risk appetite
HOTSPOTS = {"US": "us", "CH": "china", "TW": "taiwan", "RS": "russia", "UP": "ukraine",
            "IR": "iran", "IS": "israel", "SA": "saudi", "KN": "north_korea", "IZ": "iraq",
            "SY": "syria", "YM": "yemen", "VE": "venezuela"}
ROOTS = {"14": "protest", "16": "reduce_relations", "17": "coerce_sanctions",
         "18": "assault", "19": "fight", "20": "mass_violence"}


def parse_day(raw: bytes, d: pd.Timestamp):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), sep="\t", header=None, dtype=str,
                         on_bad_lines="skip", quoting=3)
    ix = IDX.get(df.shape[1])
    if ix is None:
        raise ValueError(f"unexpected GDELT layout: {df.shape[1]} columns")
    quad = pd.to_numeric(df[ix["quad"]], errors="coerce")
    arts = pd.to_numeric(df[ix["arts"]], errors="coerce").fillna(1)
    tone = pd.to_numeric(df[ix["tone"]], errors="coerce")
    gold = pd.to_numeric(df[ix["gold"]], errors="coerce")
    root = df[ix["root"]].astype(str).str.zfill(2)
    geo = df[ix["geo"]].fillna("")
    conflict = quad == 4                       # material conflict
    row = {"date": d, "events": len(df), "articles": arts.sum(),
           "conflict_share": arts[conflict].sum() / arts.sum(),
           "tone": np.average(tone.fillna(0), weights=arts),
           "goldstein": np.average(gold.fillna(0), weights=arts)}
    for code, name in ROOTS.items():
        row[f"{name}_articles"] = arts[root == code].sum()
    for fips, name in HOTSPOTS.items():
        m = geo == fips
        row[f"{name}_conflict_articles"] = arts[m & conflict].sum()
    sel = root.isin(["13", "15", "16", "17", "18", "19", "20"])
    top = df[sel].assign(articles=arts[sel], tone=tone[sel]).nlargest(15, "articles")
    top = pd.DataFrame({"date": d, "root": root[top.index].map(lambda r: ROOTS.get(r, f"cameo_{r}")),
                        "actor1": top[ix["a1"]], "actor2": top[ix["a2"]], "where": top[ix["geoname"]],
                        "articles": top["articles"], "tone": top["tone"], "url": top[ix["url"]]})
    return row, top


def add_available(df: pd.DataFrame) -> pd.DataFrame:
    """available = GDELT day + 1 business day (published ~03:00 ET the next morning)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["available"] = (df["date"] + pd.offsets.BDay(1)).astype("datetime64[ns]")
    return df


def add_zscores(daily: pd.DataFrame, window=60) -> pd.DataFrame:
    """z-score of each intensity column vs the PRIOR 60 days (no lookahead). z > 3 = the
    world got loud about this today."""
    if "available" not in daily.columns:
        daily = add_available(daily)
    d = daily.sort_values("date").set_index("date")
    cols = [c for c in d.columns if c.endswith("_articles") or c in ("conflict_share", "tone")]
    for c in cols:
        base = d[c].shift(1).rolling(window, min_periods=20)
        share = d[c] / d["articles"] if c.endswith("_articles") else d[c]
        bshare = (d[c] / d["articles"]).shift(1).rolling(window, min_periods=20) if c.endswith("_articles") else base
        d[f"z_{c}"] = (share - bshare.mean()) / bshare.std()
    return d.reset_index()


def download(start, end):
    days, tops = [], []
    path_d, path_t = config.NEWS / "gdelt_daily.parquet", config.NEWS / "gdelt_top.parquet"
    done = set()
    if path_d.exists():
        old = pd.read_parquet(path_d)
        done = set(old["date"])
        days = old.drop(columns=[c for c in old.columns if c.startswith("z_")]).to_dict("records")
        tops = [pd.read_parquet(path_t)] if path_t.exists() else []
    for d in pd.date_range(start, end):
        if d in done:
            continue
        try:
            raw = http.get(URL.format(d=d.strftime("%Y%m%d")), ok404=True, min_interval=0.3, timeout=120)
            if raw is None:
                continue
            row, top = parse_day(raw, d)
        except Exception as e:
            print(f"\n  {d:%Y-%m-%d}: {e}")
            continue
        days.append(row); tops.append(top)
        print(f"\r{d:%Y-%m-%d} {row['events']:,} events", end="")
        if len(days) % 60 == 0:
            _save(days, tops, path_d, path_t)
    _save(days, tops, path_d, path_t)
    print()


def _save(days, tops, path_d, path_t):
    if not days:
        return
    # z-scores need the whole history, so the full daily table is rebuilt and merged in
    daily = add_zscores(add_available(pd.DataFrame(days).drop(columns="available", errors="ignore")))
    store.upsert(path_d, daily, ["date"], sort=["date"])
    top = add_available(pd.concat(tops, ignore_index=True).drop(columns="available", errors="ignore"))
    store.upsert(path_t, top, ["date", "url", "actor1", "actor2"], sort=["date"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2013-04-01")
    ap.add_argument("--end", default=(pd.Timestamp(date.today()) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    a = ap.parse_args()
    download(a.start, a.end)


if __name__ == "__main__":
    main()
