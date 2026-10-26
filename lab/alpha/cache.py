"""Speed without changing a single number: a disk cache keyed by source-file fingerprints,
and a fork-based parallel map.

Disk cache
  Lives in `MARKET_LAB_DATA/cache/<kind>/` (outside the lake, so DuckDB views never see it).
  Each entry stores the exact object (pickle protocol 5: numpy buffers, full pandas metadata,
  so a cached frame is bit-identical to a fresh one) plus a FINGERPRINT of everything it was
  built from: (path, mtime_ns, size) of every source parquet, and for derived objects a hash
  of the code that builds them. Any change to a source file (an update, a re-download) or to
  that code changes the fingerprint and the entry is rebuilt on the next read. Nothing to
  invalidate by hand; `python -m lab.alpha.cache clear` (or deleting the folder) is always safe.
  MARKET_LAB_CACHE=0 disables it.

Parallel map
  `pmap(fn, items)` runs fn over items in MARKET_LAB_WORKERS forked processes (default
  min(8, cpu count); 1 = in-process). Workers inherit the parent's memory (grids, features,
  registered events, even ones defined in a test script), so nothing large is pickled; only
  results travel back. Order is preserved, every item runs the same code as in-process, so
  results are identical. Falls back to in-process when fork is unavailable or a pool breaks.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import warnings
from pathlib import Path
from typing import Callable, Iterable

from lab import config

VERSION = 1


def root() -> Path:
    return Path(os.environ.get("MARKET_LAB_CACHE_DIR") or (config.DATA / "cache"))


def enabled() -> bool:
    return os.environ.get("MARKET_LAB_CACHE", "1") != "0"


# ---------------------------------------------------------------- fingerprints
def fingerprint(paths: Iterable, *extra) -> str:
    """Hash of (path, mtime_ns, size) for every file, plus any extra values."""
    h = hashlib.sha1(repr((VERSION, extra)).encode())
    for p in sorted(str(p) for p in paths):
        try:
            s = os.stat(p)
            h.update(f"{p}|{s.st_mtime_ns}|{s.st_size}\n".encode())
        except OSError:
            h.update(f"{p}|missing\n".encode())
    return h.hexdigest()


def code_hash(*modules) -> str:
    """Hash of the source of the modules that build a cached object."""
    h = hashlib.sha1()
    for m in modules:
        f = getattr(m, "__file__", None)
        h.update(Path(f).read_bytes() if f and Path(f).exists() else repr(m).encode())
    return h.hexdigest()


def lake_files(view_dir: str, asset_class: str, symbol: str | None = None) -> list[Path]:
    """Source parquet files that can hold rows of (asset_class[, symbol]) in a hive lake dir
    (bars_1m/, daily/): that partition's files, plus anything outside the standard layout."""
    def walk(d: Path, key: str, want: str | None):
        out = []
        try:
            kids = list(os.scandir(d))
        except OSError:
            return out
        for e in kids:
            if e.is_dir():
                if want is not None and e.name.startswith(key + "=") and e.name != f"{key}={want}":
                    continue
                if key == "asset_class" and e.name.startswith("asset_class="):
                    out += walk(Path(e.path), "symbol", symbol)
                else:
                    out += walk(Path(e.path), key, want)
            elif e.name.endswith(".parquet"):
                out.append(Path(e.path))
        return out
    base = config.LAKE / view_dir
    return walk(base, "asset_class", asset_class) if base.exists() else []


# ---------------------------------------------------------------- store
def _path(kind: str, key) -> Path:
    return root() / kind / (hashlib.sha1(repr(key).encode()).hexdigest() + ".pkl")


def load(kind: str, key, fp: str):
    """The cached object for key if it was built from the same fingerprint, else None."""
    if not enabled():
        return None
    p = _path(kind, key)
    try:
        with open(p, "rb") as fh:
            head = pickle.load(fh)
            if head != {"key": repr(key), "fp": fp}:
                return None
            return pickle.load(fh)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
        return None


def save(kind: str, key, fp: str, obj) -> None:
    if not enabled():
        return
    p = _path(kind, key)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"key": repr(key), "fp": fp}, fh, protocol=5)
            pickle.dump(obj, fh, protocol=5)
        os.replace(tmp, p)                       # atomic: readers never see half a file
    except OSError:
        pass


def clear(kind: str | None = None) -> None:
    shutil.rmtree(root() / kind if kind else root(), ignore_errors=True)


# ---------------------------------------------------------------- parallel map
_IN_WORKER = False


def workers(n: int | None = None) -> int:
    if n is None:
        env = os.environ.get("MARKET_LAB_WORKERS", "").strip()
        n = int(env) if env else min(8, os.cpu_count() or 1)
    return max(1, int(n))


def pmap(fn: Callable, items: Iterable, n: int | None = None) -> list:
    """[fn(x) for x in items], split over forked worker processes when it pays off.

    Plain os.fork + one pipe per worker (no semaphores, no pickling of fn or inputs: workers
    inherit memory); each worker takes every k-th item and sends back its pickled results.
    An exception in a worker is re-raised here; a worker that dies without answering makes
    the whole map run in-process instead."""
    items = list(items)
    k = min(workers(n), len(items))
    if k <= 1 or _IN_WORKER or not hasattr(os, "fork"):
        return [fn(x) for x in items]
    out = _fork_map(fn, items, k)
    return out if out is not None else [fn(x) for x in items]


def _fork_map(fn, items, k):
    import selectors
    import sys
    sys.stdout.flush(); sys.stderr.flush()        # or children would re-emit buffered output
    procs = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*fork.*", category=DeprecationWarning)
        for j in range(k):
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:                          # ---- worker
                global _IN_WORKER
                _IN_WORKER = True
                code = 0
                try:
                    os.close(r)
                    try:
                        payload = pickle.dumps(("ok", [(i, fn(items[i])) for i in range(j, len(items), k)]), protocol=5)
                    except BaseException as e:    # noqa: BLE001 - shipped to the parent and re-raised there
                        try:
                            payload = pickle.dumps(("err", e), protocol=5)
                        except Exception:
                            payload = pickle.dumps(("err", RuntimeError(repr(e))), protocol=5)
                    with os.fdopen(w, "wb") as fh:
                        fh.write(payload)
                    sys.stdout.flush(); sys.stderr.flush()
                except BaseException:             # noqa: BLE001
                    code = 1
                finally:
                    os._exit(code)
            os.close(w)
            procs.append((pid, r))
    bufs: dict[int, list[bytes]] = {r: [] for _, r in procs}
    sel = selectors.DefaultSelector()
    for _, r in procs:
        sel.register(r, selectors.EVENT_READ)
    live = len(procs)
    while live:
        for key, _ in sel.select():
            chunk = os.read(key.fd, 1 << 20)
            if chunk:
                bufs[key.fd].append(chunk)
            else:
                sel.unregister(key.fd); os.close(key.fd); live -= 1
    sel.close()
    for pid, _ in procs:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    res = [None] * len(items)
    for _, r in procs:
        try:
            status, val = pickle.loads(b"".join(bufs[r]))
        except Exception:
            return None                           # a worker died: caller reruns in-process
        if status == "err":
            raise val
        for i, v in val:
            res[i] = v
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["clear"]:
        clear()
        print("cleared", root())
    else:
        n = sum(1 for _ in root().rglob("*.pkl")) if root().exists() else 0
        mb = sum(p.stat().st_size for p in root().rglob("*.pkl")) / 1e6 if n else 0
        print(f"{root()}: {n} entries, {mb:.0f} MB; workers={workers()}")
