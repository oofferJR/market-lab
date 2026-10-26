"""The private MCP server never hands out a key, even when asked to echo one, can't read files
outside the lake, audits every call, and keeps tool schemas intact.
Run:  python tests/test_mcp_private.py
"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile

os.environ["MARKET_LAB_DATA"] = tempfile.mkdtemp(prefix="market_lab_mcp_")
os.environ.setdefault("MARKET_LAB_NO_KEYS", "1")
FAKE = "db-FAKEsecretVALUE0123456789abcd"
os.environ["DATABENTO_API_KEY"] = FAKE
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config
from lab.ai import mcp_server as M
from lab.ai import private


def call(name, **args):
    r = asyncio.run(M.mcp.call_tool(name, args))
    blocks = r[0] if isinstance(r, tuple) else getattr(r, "content", r)
    return "".join(getattr(b, "text", str(b)) for b in blocks)


def main():
    (config.LAKE / "macro").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"series": ["X"], "date": pd.to_datetime(["2026-01-02"]), "value": [1.0],
                  "available": pd.to_datetime(["2026-01-03"])}).to_parquet(config.LAKE / "macro" / "fred_long.parquet")

    tools = {t.name: t for t in asyncio.run(M.mcp.list_tools())}
    assert "query" in json.dumps(tools["sql"].input_schema), "guard must keep the tool's parameter schema"
    assert {"keys_status", "data_status", "run_update", "job_status"} <= set(tools)

    # 1) a tool asked to echo the key gets it masked
    out = call("sql", query=f"select '{FAKE}' as k")
    assert FAKE not in out and "redacted" in out, out
    # 2) keys_status shows masked values only
    ks = call("keys_status")
    assert FAKE not in ks and "DATABENTO_API_KEY" in ks
    # 3) SQL can't read files outside the lake, even through functions the regex misses
    secret_file = pathlib.Path(os.environ["MARKET_LAB_DATA"]).parent / "pretend_keys.env"
    secret_file.write_text("TOPSECRET=hunter2hunter2\n")
    for q in [f"select * from read_csv_auto('{secret_file}')", f"select * from sniff_csv('{secret_file}')"]:
        o = call("sql", query=q)
        assert "hunter2" not in o and "TOPSECRET" not in o, o
    # 4) legit lake reads still work
    assert "X" in call("sql", query="select series from fred")
    # 5) audit log exists, is private, and never contains the key
    log = private.AUDIT.read_text()
    assert '"tool": "sql"' in log and FAKE not in log
    assert oct(private.AUDIT.stat().st_mode)[-3:] == "600"
    # 6) ops tool input validation
    assert "unknown steps" in call("run_update", steps=["rm -rf"])
    assert "bad job id" in call("job_status", job_id="../../etc")
    # 7) prompts and resources
    prompts = {p.name for p in asyncio.run(M.mcp.list_prompts())}
    assert {"explore", "daily_brief", "test_idea"} <= prompts
    print("ok")


if __name__ == "__main__":
    main()
