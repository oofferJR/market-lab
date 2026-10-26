"""Shared download helper: retries, polite rate limiting, local caching."""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

DEFAULT_UA = "market-lab research script (set MARKET_LAB_UA to 'Name email')"


def ua() -> str:
    """Read at request time so keys loaded after import (lab.keys) are honoured."""
    return os.environ.get("MARKET_LAB_UA", DEFAULT_UA)


UA = ua()           # kept for modules that import the constant
_last: dict[str, float] = {}


def get(url: str, *, params=None, headers=None, min_interval=0.0, retries=4, timeout=60,
        cache: Path | None = None, ok404=False, max_age_days: float | None = None) -> bytes | None:
    """GET with retry/backoff. `min_interval` spaces requests to the same host.
    `cache`: if the file exists, read it instead of downloading; otherwise save to it.
    `max_age_days`: re-download a cached file older than this. Leave None only for files
    that never change (dated archives); anything that gets new rows needs an age."""
    if cache is not None and cache.exists() and cache.stat().st_size > 0:
        age = (time.time() - cache.stat().st_mtime) / 86400
        if max_age_days is None or age < max_age_days:
            return cache.read_bytes()
    host = url.split("/")[2]
    h = {"User-Agent": ua(), **(headers or {})}
    for attempt in range(retries):
        wait = _last.get(host, 0) + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout)
            if r.status_code == 404 and ok404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(r.content)
            return r.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 2)
    return None
