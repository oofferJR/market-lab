"""Privacy layer for the market-lab MCP server.

The server is meant to run only on this machine, over stdio (no network port), started by
your own Claude client. Keys live in the macOS Keychain (or ~/.config/market-lab/keys.env)
and are loaded into the server process's environment; they are never part of a tool result:

  * every tool's output passes through `redact()`, which masks any stored key value that
    appears in it (belt and braces: no tool is supposed to print one)
  * agent-supplied SQL runs on a DuckDB connection locked to the lake folder (lab.ai.tools._db)
  * every call is appended to a local audit log ($MARKET_LAB_DATA/logs/mcp_audit.jsonl):
    tool, arguments (truncated, redacted), duration, ok/error. Nothing leaves the machine.
"""
from __future__ import annotations

import functools
import json
import os
import re
import time

from lab import config

AUDIT = config.DATA / "logs" / "mcp_audit.jsonl"
MIN_SECRET_LEN = 8


def _secret_values() -> list[str]:
    """Current values of every catalogued secret key present in the environment."""
    try:
        from lab import keys
        names = [k["env"] for k in keys.CATALOG if k.get("secret", True)]
    except Exception:
        names = []
    vals = {os.environ.get(n, "") for n in names}
    return sorted((v for v in vals if len(v) >= MIN_SECRET_LEN), key=len, reverse=True)


def redact(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    for v in _secret_values():
        if v in text:
            text = text.replace(v, f"[redacted:{v[:2]}…{v[-2:]}]")
    return text


def _short(x, n=400) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= n else s[:n] + "…"


def audit(tool: str, args: dict, ok: bool, seconds: float, err: str = "") -> None:
    try:
        AUDIT.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool, "ok": ok, "seconds": round(seconds, 3),
               "args": redact(_short(args)), "error": redact(_short(err, 300)) if err else ""}
        with open(AUDIT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        os.chmod(AUDIT, 0o600)
    except Exception:
        pass                                # auditing must never break a tool


def guard(fn):
    """Wrap a tool: redact its output, audit the call, turn crashes into short errors."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        try:
            out = fn(*args, **kwargs)
        except Exception as e:
            audit(fn.__name__, kwargs or {"args": args}, False, time.time() - t0, f"{type(e).__name__}: {e}")
            return redact(f"error: {type(e).__name__}: {e}")
        audit(fn.__name__, kwargs or {"args": args}, True, time.time() - t0)
        return redact(out) if isinstance(out, str) else out
    return wrapper


def install(mcp) -> None:
    """Make every later @mcp.tool() registration go through guard()."""
    raw = mcp.tool

    def private_tool(*a, **k):
        deco = raw(*a, **k)
        return lambda fn: deco(guard(fn))
    mcp.tool = private_tool
