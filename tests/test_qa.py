"""lab.qa must pass clean data and catch each planted defect; journal.build must refuse
while a critical failure stands.
Run:  python tests/test_qa.py
"""
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_qa_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config, lake, qa
from lab.data import synthetic


def crit(res, check):
    return res[(res["check"] == check) & (res["severity"] == "critical")]


def main():
    synthetic.write("ES", start="2020-01-01", end="2020-12-31", seed=2)
    lake.build_daily_futures()
    clean = qa.run(only=["dupes", "timezone", "spikes", "rolls", "rowcounts"])
    assert not (clean["severity"] == "critical").any(), clean[clean["severity"] == "critical"]

    f = config.bars_dir("futures", "ES") / "2020.parquet"
    b = pd.read_parquet(f)
    # 1) duplicate minute
    dup = b.iloc[[1000]]
    # 2) timezone bug: June shifted one hour later
    june = (b.index.month == 6)
    shifted = b[june].copy()
    shifted.index = shifted.index + pd.Timedelta(hours=1)
    b = pd.concat([b[~june], shifted, dup]).sort_index()
    # 3) bad print: one close 8% off that snaps back next minute
    i = b.index.get_loc(b.index[b.index.month == 9][500])
    i = i if isinstance(i, int) else i.start
    b.iloc[i, b.columns.get_loc("close")] *= 1.08
    b.to_parquet(f)
    res = qa.run(only=["dupes", "timezone", "spikes"])
    assert len(crit(res, "dupes")), "missed duplicate bar"
    assert len(crit(res, "timezone")) and "2020-06" in crit(res, "timezone")["message"].iat[0], "missed DST shift"
    assert len(crit(res, "spikes")), "missed bad print"
    print("caught: duplicate bar, timezone shift, bad print")

    # 4) history wiped between runs
    d = config.DAILY / "asset_class=futures" / "2020.parquet"
    pd.read_parquet(d).head(50).to_parquet(d, index=False)
    res = qa.run(only=["rowcounts"])
    assert len(crit(res, "rowcounts")), "missed a table shrinking"
    print("caught: row-count drop")

    # 5) sessions: drop a week of trading days
    days = qa.trading_days("2024-01-01", "2024-12-31")
    assert pd.Timestamp("2024-07-04") not in days and pd.Timestamp("2024-03-29") not in days  # July 4th, Good Friday
    assert pd.Timestamp("2024-11-11") in days                                                   # Veterans Day: open

    # 6) the gate stops card builds
    qa.run()
    from lab.ai import journal
    try:
        journal.build()
        raise AssertionError("journal.build ran despite critical QA failures")
    except qa.QAError as e:
        print("cards refused:", str(e).splitlines()[0])
    print("ok")


if __name__ == "__main__":
    main()
