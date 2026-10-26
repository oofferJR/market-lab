"""NOAA CPC weighted heating/cooling degree days (US, daily, free, no key).

    python -m lab.data.weather_dl                 # continue from the last stored year
    python -m lab.data.weather_dl --since 1981    # full history

Source (verified live 2026-10-25): https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/
  <YYYY>/<Weight>.<Heating|Cooling>.txt   pipe-delimited, one row per region (census divisions
  1-9 and CONUS), one column per day (YYYYMMDD); 1981+.
  climatology/1981-2010/<Weight>.<...>.txt  same layout with MMDD columns = daily normals.
Weights fetched: Population (HDD + CDD, the standard demand proxy), UtilityGas and Electricity
(heating only: HDD weighted by homes heating with gas / electricity - the nat-gas demand proxy).

Output macro/degree_days.parquet, one row per (date, region, kind, weight), upserted:
    date, region (CONUS | div1..div9 = census divisions: 1 New England, 2 Middle Atlantic,
    3 E N Central, 4 W N Central, 5 South Atlantic, 6 E S Central, 7 W S Central, 8 Mountain,
    9 Pacific), kind (hdd | cdd), weight (population | utility_gas | electricity), value (degree
    days, base 65F), normal (1981-2010 daily normal), anomaly (= value - normal), available,
    fetched_at
`available`: CPC posts day D's value early in the morning of D+2 (the file stamped
2026-10-24 08:07 ended on 10-22), so available = D + 2 calendar days, rolled forward to a
weekday when that is a weekend. CPC can revise recent days after first posting; the stored
value is the latest fetch (each run re-reads the last 30 days).
"""
from __future__ import annotations

import argparse
import io
from datetime import date

import pandas as pd

from lab import config
from lab.data import http, store

BASE = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/"
FILES = {  # (weight label, kind): file stem
    ("population", "hdd"): "Population.Heating", ("population", "cdd"): "Population.Cooling",
    ("utility_gas", "hdd"): "UtilityGas.Heating", ("electricity", "hdd"): "Electricity.Heating",
}
FIRST_YEAR = 1981
PATH_NAME = "degree_days.parquet"
COLS = ["date", "region", "kind", "weight", "value", "normal", "anomaly", "available", "fetched_at"]


def path():
    return config.MACRO / PATH_NAME


def _region(r: str) -> str:
    r = str(r).strip()
    return "CONUS" if r.upper() == "CONUS" else f"div{r}"


def parse_daily(raw: bytes) -> pd.DataFrame:
    """CPC daily file -> long rows (date, region, value)."""
    lines = [ln for ln in raw.decode("utf-8", "replace").splitlines() if "|" in ln]
    if not lines:
        return pd.DataFrame(columns=["date", "region", "value"])
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    df = df.melt(id_vars=df.columns[0], var_name="day", value_name="value").rename(columns={df.columns[0]: "region"})
    df["date"] = pd.to_datetime(df["day"].str.strip(), format="%Y%m%d", errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["region"] = df["region"].map(_region)
    return df.dropna(subset=["date", "value"])[["date", "region", "value"]]


def parse_climatology(raw: bytes) -> pd.DataFrame:
    lines = [ln for ln in raw.decode("utf-8", "replace").splitlines() if "|" in ln]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    df = df.melt(id_vars=df.columns[0], var_name="mmdd", value_name="normal").rename(columns={df.columns[0]: "region"})
    df["mmdd"] = df["mmdd"].str.strip()
    df["normal"] = pd.to_numeric(df["normal"], errors="coerce")
    df["region"] = df["region"].map(_region)
    return df.dropna(subset=["normal"])[["region", "mmdd", "normal"]]


def available_from_date(d: pd.Series) -> pd.Series:
    t = pd.to_datetime(d) + pd.Timedelta(days=2)
    return t.where(t.dt.day_of_week < 5, t + pd.offsets.BDay(1))


def _get(url, name, age):
    return http.get(url, cache=config.RAW / "degree_days" / name, max_age_days=age, min_interval=0.5, ok404=True)


def last_date() -> pd.Timestamp | None:
    p = path()
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["date"])["date"]
    return pd.Timestamp(d.max()) if len(d) else None


def update(since=None, end=None) -> pd.DataFrame:
    if since is None:
        last = last_date()
        y0 = (last - pd.Timedelta(days=30)).year if last is not None else FIRST_YEAR   # re-read recent revisions
    else:
        y0 = max(pd.Timestamp(str(since)).year, FIRST_YEAR)
    y1 = pd.Timestamp(end).year if end else date.today().year
    cur = date.today().year
    frames = []
    for (weight, kind), stem in FILES.items():
        clim_raw = _get(f"{BASE}climatology/1981-2010/{stem}.txt", f"clim_{stem}.txt", None)
        clim = parse_climatology(clim_raw) if clim_raw else None
        for y in range(y0, y1 + 1):
            age = 0.5 if y >= cur else (30 if y == cur - 1 else None)
            try:
                raw = _get(f"{BASE}{y}/{stem}.txt", f"{y}_{stem}.txt", age)
            except Exception as e:
                print(f"  degree days {stem} {y}: {e}")
                continue
            if not raw:
                continue
            df = parse_daily(raw)
            df["kind"], df["weight"] = kind, weight
            if clim is not None:
                df["mmdd"] = df["date"].dt.strftime("%m%d")
                df = df.merge(clim, on=["region", "mmdd"], how="left").drop(columns="mmdd")
            else:
                df["normal"] = float("nan")
            frames.append(df)
    if not frames:
        raise RuntimeError("degree days: nothing downloaded")
    df = pd.concat(frames, ignore_index=True)
    df["anomaly"] = df["value"] - df["normal"]
    df["available"] = available_from_date(df["date"])
    df["fetched_at"] = pd.Timestamp.now(tz=config.TZ).floor("s")
    out = store.upsert(path(), df[COLS], keys=["date", "region", "kind", "weight"],
                       sort=["date", "weight", "kind", "region"])
    print(f"degree_days: {len(out):,} rows, {out['date'].min():%Y-%m-%d} .. {out['date'].max():%Y-%m-%d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None)
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    update(a.since, a.end)


if __name__ == "__main__":
    main()
