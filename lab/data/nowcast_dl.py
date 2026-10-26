"""Cleveland Fed inflation nowcasts, point-in-time: for every business day since Aug-2013, the
nowcast published that day for each target month/quarter (CPI, core CPI, PCE, core PCE), plus
the actual print on its release day. Free, no key.

    python -m lab.data.nowcast_dl                    # full daily vintage history (3 json files, ~20 MB)
    python -m lab.data.nowcast_dl --since 2026-09-01 # only store as-of dates from then on

Source (verified live 2026-10): the chart files behind
https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting
    /-/media/files/webcharts/inflationnowcasting/nowcast_month.json     m/m %, one chart per target month
    /-/media/files/webcharts/inflationnowcasting/nowcast_year.json      y/y %, one chart per target month
    /-/media/files/webcharts/inflationnowcasting/nowcast_quarter.json   q/q SAAR %, one chart per quarter
Each chart (subcaption "2026-9" or "2026:Q3") has one point per business day (labels MM/DD,
year inferred from the target period) for 4 nowcast series and 4 "Actual ..." series; the
actual appears only on its release date and the nowcast series stops the day before. So the
whole daily vintage history is downloadable, not just the latest snapshot.

Table macro/inflation_nowcast.parquet:
  as_of_date   business day the value was shown for
  target       cpi_mom core_cpi_mom pce_mom core_pce_mom | *_yoy | *_qoq_saar
  target_period  "YYYY-MM" (month / year files) or "YYYYQn" (quarter file)
  kind         "nowcast" or "actual" (the print, placed on its release date; value as currently
               shown by the Cleveland Fed, which may include later revisions -> for an exact
               first-release surprise prefer ALFRED first vintages)
  value        percent
  available    nowcast: as_of_date + 1 business day (updated ~10:00 ET, after the open);
               actual: as_of_date (BLS CPI / BEA PCE are released 08:30 ET, before the open)
Point-in-time safety: re-runs only overwrite rows whose as_of_date is within the last
`REWRITE_DAYS` days; older stored rows are kept as first seen even if the file is revised.
`surprises()` gives actual minus the last nowcast before each release.
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd

from lab import config
from lab.data import http
from lab.data.store import upsert

BASE = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_{}.json"
FILES = {"month": "mom", "year": "yoy", "quarter": "qoq_saar"}
SERIES = {"CPI Inflation": "cpi", "Core CPI Inflation": "core_cpi",
          "PCE Inflation": "pce", "Core PCE Inflation": "core_pce"}
RAW = config.RAW / "cleveland_nowcast"
OUT = config.MACRO / "inflation_nowcast.parquet"
KEYS = ["as_of_date", "target", "target_period", "kind"]
REWRITE_DAYS = 10


def _period(sub: str, freq: str) -> tuple[str, pd.Timestamp] | None:
    sub = (sub or "").strip()
    try:
        if freq == "quarter":
            y, q = sub.split(":Q")
            y, q = int(y), int(q)
            return f"{y}Q{q}", pd.Timestamp(y, 3 * q - 2, 1)
        y, m = sub.split("-")
        y, m = int(y), int(m)
        return f"{y}-{m:02d}", pd.Timestamp(y, m, 1)
    except (ValueError, AttributeError):
        return None


def _date(label: str, anchor: pd.Timestamp) -> pd.Timestamp | None:
    """MM/DD -> the date in year-1/year/year+1 closest to anchor (+45 days); the charts span
    only a few months around the target period, so this is unambiguous."""
    try:
        mm, dd = (int(x) for x in label.strip().split("/")[:2])
    except ValueError:
        return None
    mid = anchor + pd.Timedelta(days=45)
    best = None
    for y in (anchor.year - 1, anchor.year, anchor.year + 1):
        try:
            d = pd.Timestamp(y, mm, dd)
        except ValueError:          # 02/29 in a non-leap year
            continue
        if best is None or abs(d - mid) < abs(best - mid):
            best = d
    return best


def parse(raw: bytes, freq: str) -> pd.DataFrame:
    """One chart file (list of charts) -> long rows."""
    charts = json.loads(raw.decode("utf-8-sig"))
    suffix = FILES[freq]
    rows = []
    for ch in charts:
        per = _period(ch.get("chart", {}).get("subcaption"), freq)
        if per is None:
            continue
        tp, anchor = per
        # date labels in order; vline entries ("CPI Aug") are release markers, not points
        cats = [c.get("label", "") for c in (ch.get("categories") or [{}])[0].get("category", [])
                if not c.get("vline")]
        for ds in ch.get("dataset", []):
            name = ds.get("seriesname", "")
            kind = "actual" if name.startswith("Actual ") else "nowcast"
            base = SERIES.get(name.removeprefix("Actual "))
            if base is None:
                continue
            for i, pt in enumerate(ds.get("data", [])):
                v = pt.get("value")
                if v in ("", None):
                    continue
                tt = (pt.get("tooltext") or "").split("{br}")
                label = tt[1] if len(tt) > 1 and "/" in tt[1] else (cats[i] if i < len(cats) else "")
                d = _date(label, anchor)
                try:
                    val = float(v)
                except ValueError:
                    continue
                if d is not None:
                    rows.append((d, f"{base}_{suffix}", tp, kind, val))
    df = pd.DataFrame(rows, columns=["as_of_date", "target", "target_period", "kind", "value"])
    if df.empty:
        return df
    df["available"] = df["as_of_date"].where(df["kind"].eq("actual"), df["as_of_date"] + pd.offsets.BDay(1))
    return df.drop_duplicates(KEYS, keep="last").reset_index(drop=True)


def download(since: str | None = None) -> pd.DataFrame:
    frames = []
    for freq in FILES:
        try:
            raw = http.get(BASE.format(freq), params={"sc_lang": "en"}, cache=RAW / f"nowcast_{freq}.json",
                           max_age_days=0.5, timeout=120)
        except Exception as e:
            print(f"  nowcast_{freq}: {e}")
            continue
        df = parse(raw, freq)
        print(f"  nowcast_{freq}: {len(df):,} rows" + (f" ({df['as_of_date'].min().date()} .. "
                                                        f"{df['as_of_date'].max().date()})" if len(df) else ""))
        frames.append(df)
    if not frames or all(f.empty for f in frames):
        print("  no nowcast data")
        return pd.DataFrame()
    new = pd.concat(frames, ignore_index=True)
    if since:
        new = new[new["as_of_date"] >= pd.Timestamp(since)]
    if OUT.exists():      # point-in-time: keep first-seen values for older as-of dates
        old = pd.read_parquet(OUT, columns=KEYS)
        cutoff = pd.Timestamp(date.today()) - pd.Timedelta(days=REWRITE_DAYS)
        seen = new.merge(old.assign(_old=True), on=KEYS, how="left")["_old"].fillna(False).astype(bool).to_numpy()
        new = new[~(seen & (new["as_of_date"] < cutoff).to_numpy())]
    out = upsert(OUT, new, keys=KEYS, sort=["as_of_date", "target", "target_period", "kind"])
    print(f"  inflation_nowcast: +{len(new):,} rows -> {len(out):,}")
    return out


def surprises(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per target & period: release date, actual, last nowcast before the release, surprise."""
    df = pd.read_parquet(OUT) if df is None else df
    act = df[df["kind"] == "actual"].rename(columns={"as_of_date": "release_date", "value": "actual"})
    act = act.sort_values("release_date").drop_duplicates(["target", "target_period"], keep="first")
    nc = df[df["kind"] == "nowcast"].merge(act[["target", "target_period", "release_date"]],
                                           on=["target", "target_period"])
    nc = nc[nc["as_of_date"] < nc["release_date"]].sort_values("as_of_date")
    last = nc.groupby(["target", "target_period"]).tail(1)[["target", "target_period", "as_of_date", "value"]]
    out = act[["target", "target_period", "release_date", "actual"]].merge(
        last.rename(columns={"as_of_date": "nowcast_date", "value": "nowcast"}), on=["target", "target_period"])
    out["surprise"] = out["actual"] - out["nowcast"]
    out["available"] = out["release_date"]
    return out.sort_values(["release_date", "target"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="only store as-of dates on/after YYYY-MM-DD")
    a = ap.parse_args()
    download(a.since)


if __name__ == "__main__":
    main()
