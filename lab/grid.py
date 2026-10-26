"""Session grid: every RTH session as a row, every minute as a column.

Turning bars into [days x minutes] arrays makes event detection, forward returns and
time-of-day baselines plain numpy indexing, so a full 15-year scan takes seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lab import config
from lab.data import store

MIN_BASE_DAYS = 60          # sessions of history before a time-of-day baseline is trusted


def _ffill_rows(a: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs along each row (leading NaNs stay NaN); same as DataFrame.ffill(axis=1)."""
    idx = np.where(np.isnan(a), 0, np.arange(a.shape[1])[None, :])
    np.maximum.accumulate(idx, axis=1, out=idx)
    return a[np.arange(a.shape[0])[:, None], idx]


@dataclass
class Grid:
    sym: str
    dates: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    tick: float

    @property
    def n_min(self) -> int:
        return self.close.shape[1]

    @classmethod
    def from_bars(cls, bars: pd.DataFrame, sym: str) -> "Grid":
        r = store.rth(bars, sym)
        s, e = config.session(sym)
        n = (int(e[:2]) * 60 + int(e[3:])) - (int(s[:2]) * 60 + int(s[3:]))
        dates = pd.DatetimeIndex(sorted(r["date"].unique()))
        di = dates.get_indexer(r["date"])
        mi = r["minute"].to_numpy()
        arrs = {}
        for c in ["open", "high", "low", "close", "volume"]:
            a = np.full((len(dates), n), np.nan)
            a[di, mi] = r[c].to_numpy()
            arrs[c] = a
        # forward-fill missing minutes (no trades) with last close; o/h/l = that close
        c = _ffill_rows(arrs["close"])
        for k in ["open", "high", "low"]:
            arrs[k] = np.where(np.isnan(arrs[k]), c, arrs[k])
        arrs["close"] = c
        arrs["volume"] = np.nan_to_num(arrs["volume"])
        return cls(sym, dates, arrs["open"], arrs["high"], arrs["low"], arrs["close"],
                   arrs["volume"], config.tick(sym))

    def forward(self, minute: np.ndarray, rows: np.ndarray, h: int) -> np.ndarray:
        """Close at minute+h minus open at minute+1 (entry = next bar's open), in ticks.
        NaN if the horizon runs past the session close."""
        entry_m, exit_m = minute + 1, minute + h
        ok = exit_m < self.n_min
        out = np.full(len(rows), np.nan)
        out[ok] = (self.close[rows[ok], exit_m[ok]] - self.open[rows[ok], entry_m[ok]]) / self.tick
        return out

    def _diff(self, h: int) -> np.ndarray:
        """[days x minutes] forward return in ticks from every minute (NaN past the close)."""
        out = np.full(self.close.shape, np.nan)
        n = self.n_min - h
        if n > 0:
            out[:, :n] = (self.close[:, h:h + n] - self.open[:, 1:1 + n]) / self.tick
        return out

    def baseline(self, h: int) -> np.ndarray:
        """Average forward return in ticks from each minute of the day, across ALL days.
        Descriptive only (it sees the future); event studies use `baseline_past`."""
        cache = self.__dict__.setdefault("_base_cache", {})
        if h not in cache:
            cache[h] = np.nanmean(self._diff(h), axis=0)
        return cache[h]

    def baseline_past(self, h: int, min_days: int = MIN_BASE_DAYS) -> np.ndarray:
        """[days x minutes]: average forward return from each minute over the sessions
        BEFORE each day (expanding window, no lookahead). This is what an event has to
        beat: 'a random entry at that time of day, as known at the time'. NaN until
        `min_days` prior sessions exist."""
        cache = self.__dict__.setdefault("_base_past_cache", {})
        if (h, min_days) not in cache:
            d = self._diff(h)
            ok = ~np.isnan(d)
            s = np.cumsum(np.where(ok, d, 0.0), axis=0)
            c = np.cumsum(ok, axis=0)
            s = np.vstack([np.zeros((1, d.shape[1])), s[:-1]])      # strictly prior days
            c = np.vstack([np.zeros((1, d.shape[1])), c[:-1]])
            with np.errstate(invalid="ignore", divide="ignore"):
                cache[(h, min_days)] = np.where(c >= min_days, s / c, np.nan)
        return cache[(h, min_days)]
