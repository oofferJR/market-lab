#!/bin/zsh
# Install market-lab as YOUR private MCP server (local stdio only; keys stay in your Keychain).
#
#   zsh scripts/install_mcp.sh            # rebuild Python env if needed, self-check, register
#   zsh scripts/install_mcp.sh --remove   # unregister from Claude Code and Claude desktop
#
# What it does:
#   1. makes sure .venv312 (Python 3.12 + requirements) works at THIS folder's path; the env
#      holds absolute paths, so it is rebuilt after the project folder moves
#   2. runs the server's self-check (tool count, how many keys are set; never prints a key)
#   3. registers it for Claude Code at user scope (every project) via `claude mcp add`
#   4. adds it to the Claude desktop app config (backup written first)
# The server talks only to the client that launches it (stdio, no network port).
set -euo pipefail
ROOT="${0:A:h:h}"
PY="$ROOT/.venv312/bin/python"
SERVER="$ROOT/lab/ai/mcp_server.py"
DESKTOP_CFG="$HOME/Library/Application Support/Claude/claude_desktop_config.json"

if [[ "${1:-}" == "--remove" ]]; then
  command -v claude >/dev/null && claude mcp remove --scope user market-lab || true
  if [[ -f "$DESKTOP_CFG" ]]; then
    cp "$DESKTOP_CFG" "$DESKTOP_CFG.bak.$(date +%s)"
    /usr/bin/python3 - "$DESKTOP_CFG" <<'PYEOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c.get("mcpServers", {}).pop("market-lab", None)
json.dump(c, open(p, "w"), indent=2)
PYEOF
  fi
  echo "market-lab MCP removed."; exit 0
fi

# 1. Python environment
if ! "$PY" -c "import mcp, duckdb, pandas" 2>/dev/null; then
  echo "Building Python 3.12 environment in $ROOT ..."
  /usr/bin/python3 -m venv "$ROOT/.venv-tools"
  "$ROOT/.venv-tools/bin/pip" install -q --upgrade pip uv
  export UV_PYTHON_INSTALL_DIR="$ROOT/.pythons" UV_CACHE_DIR="${TMPDIR:-/tmp}/market-lab-uv"
  rm -rf "$ROOT/.venv312"
  "$ROOT/.venv-tools/bin/uv" python install 3.12
  "$ROOT/.venv-tools/bin/uv" venv -p 3.12 "$ROOT/.venv312"
  VIRTUAL_ENV="$ROOT/.venv312" "$ROOT/.venv-tools/bin/uv" pip install -q -r "$ROOT/requirements.txt"
fi

# 2. self-check
"$PY" "$SERVER" --check

# 3. Claude Code (user scope = available in every project; the repo's .mcp.json covers this folder anyway)
if command -v claude >/dev/null; then
  claude mcp remove --scope user market-lab >/dev/null 2>&1 || true
  claude mcp add --scope user market-lab -- "$PY" "$SERVER"
  echo "Registered with Claude Code (user scope)."
else
  echo "Claude Code CLI not found; skipped. (Inside this repo, .mcp.json already registers it.)"
fi

# 4. Claude desktop app
mkdir -p "${DESKTOP_CFG:h}"
[[ -f "$DESKTOP_CFG" ]] && cp "$DESKTOP_CFG" "$DESKTOP_CFG.bak.$(date +%s)" || echo '{}' > "$DESKTOP_CFG"
/usr/bin/python3 - "$DESKTOP_CFG" "$PY" "$SERVER" <<'PYEOF'
import json, sys
p, py, server = sys.argv[1:4]
try:
    c = json.load(open(p))
except Exception:
    c = {}
c.setdefault("mcpServers", {})["market-lab"] = {"command": py, "args": [server]}
json.dump(c, open(p, "w"), indent=2)
PYEOF
echo "Added to Claude desktop config (restart the app to load it)."
echo "Done. Keys: $PY $ROOT/scripts/set_keys.py"
