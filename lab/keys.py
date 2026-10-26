"""API keys: catalog, storage (macOS Keychain or a 0600 file), and loading into os.environ.

    from lab import keys; keys.load()      # env vars already set always win
    keys.status()                          # [(env, set?, source, masked), ...]

Enter keys with `python scripts/set_keys.py` (see docs/KEYS.md). Storage, in load order:

  1. the process environment (CI, `ssh host 'FRED_API_KEY=... cmd'`, direnv...): never overridden
  2. ~/.config/market-lab/keys.env  (0600 file in a 0700 dir; SSH/Linux fallback)
  3. macOS Keychain: ONE generic-password item, service "market-lab", account "keys",
     holding all keys as compressed JSON, so loading costs one `security` call (~10 ms).

The file beats the Keychain because it is only written when the Keychain was unreachable
(SSH session, locked keychain, Linux) or on request; saving a key to the Keychain removes it
from the file, so the newest value always wins.

Secrets never go in argv (visible to `ps`): writes to the Keychain are sent to
`security -i` (interactive mode) on stdin. Nothing here prints a secret; use mask().

Env knobs: MARKET_LAB_NO_KEYS=1 (load() does nothing), MARKET_LAB_KEYS_STORE=auto|keychain|file,
MARKET_LAB_KEYS_DIR (file-store directory; tests), MARKET_LAB_KEYCHAIN_SERVICE (default market-lab).
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import warnings
import zlib
from pathlib import Path

# ----------------------------------------------------------------------------- catalog
# free: True = no money needed for this repo's usage (may still need signup/approval).
# format_hint: regex the value is expected to match (a mismatch warns, it does not block).
# test: what `set_keys.py --test` does; every test is read-only and spends no money.
CATALOG: list[dict] = [
    dict(env="DATABENTO_API_KEY", free=False, secret=True,
         what_it_unlocks="CME Globex futures 1-min bars (equity index, rates, FX, energy, metals, ags)",
         required_for="update step `futures`",
         cost="$125 free credit for new accounts (historical data; expires, check terms), then pay per GB",
         signup_url="https://databento.com/signup  (key: portal -> API keys)",
         format_hint=r"^db-[A-Za-z0-9]{29}$",
         test="GET hist.databento.com metadata.list_datasets (free metadata call)"),
    dict(env="MASSIVE_S3_KEY", free=False, secret=True,
         what_it_unlocks="Massive (ex-Polygon) flat files: US stocks/ETF daily + 1-min, options",
         required_for="update step `stocks` (with MASSIVE_S3_SECRET)",
         cost="paid plan with Flat Files access (Stocks Starter ~$29/mo at last check; check massive.com/pricing)",
         signup_url="https://massive.com/pricing  (keys: dashboard -> Flat Files / S3 keys)",
         format_hint=r"^[A-Za-z0-9-]{16,64}$",
         test="S3 ListObjectsV2 on bucket flatfiles, MaxKeys=1 (needs the secret too)"),
    dict(env="MASSIVE_S3_SECRET", free=False, secret=True,
         what_it_unlocks="secret half of the Massive flat-file S3 key pair",
         required_for="update step `stocks`",
         cost="same plan as MASSIVE_S3_KEY",
         signup_url="https://massive.com/dashboard",
         format_hint=r"^\S{20,80}$",
         test="tested together with MASSIVE_S3_KEY"),
    dict(env="MASSIVE_API_KEY", free=False, secret=True,
         what_it_unlocks="Massive REST API: ticker news, reference data",
         required_for="update step `news`",
         cost="free Basic tier exists (5 calls/min, check); news/history depth depends on plan",
         signup_url="https://massive.com/dashboard/keys",
         format_hint=r"^[A-Za-z0-9_]{20,40}$",
         test="GET api.massive.com/v3/reference/tickers?limit=1 (Bearer header)"),
    dict(env="FRED_API_KEY", free=True, secret=True,
         what_it_unlocks="FRED/ALFRED: release calendar, first-release (vintage) values",
         required_for="update step `calendar` (and vintage pulls in `fred`)",
         cost="free",
         signup_url="https://fredaccount.stlouisfed.org/apikeys",
         format_hint=r"^[a-z0-9]{32}$",
         test="GET api.stlouisfed.org/fred/series?series_id=GDP"),
    dict(env="EIA_API_KEY", free=True, secret=True,
         what_it_unlocks="EIA v2: weekly oil/gas inventories",
         required_for="update step `macro_extra` (EIA part)",
         cost="free",
         signup_url="https://www.eia.gov/opendata/register.php",
         format_hint=r"^[A-Za-z0-9]{32,48}$",
         test="GET api.eia.gov/v2/ (route list, no data)"),
    dict(env="ETHERSCAN_API_KEY", free=True, secret=True,
         what_it_unlocks="Etherscan v2 (EVM chains): labeled-wallet tracking",
         required_for="update step `onchain` (wallet part)",
         cost="free tier",
         signup_url="https://etherscan.io/apis  (account -> API keys)",
         format_hint=r"^[A-Z0-9]{34}$",
         test="v2 account balance of the zero address on chain 1"),
    dict(env="HELIUS_API_KEY", free=True, secret=True,
         what_it_unlocks="Solana RPC / wallet transaction history",
         required_for="Solana wallet tracking (planned; nothing skips today)",
         cost="low-cost/free tier with monthly credits; plans changed in 2026, check helius.dev pricing",
         signup_url="https://dashboard.helius.dev",
         format_hint=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
         test="JSON-RPC getHealth on mainnet.helius-rpc.com (1 credit)"),
    dict(env="OPENALEX_API_KEY", free=True, secret=True,
         what_it_unlocks="OpenAlex works/citations (keys required for API calls since early 2026)",
         required_for="update step `openalex`",
         cost="free key with a daily free usage allowance; heavy use is metered",
         signup_url="https://openalex.org/settings/api",
         format_hint=r"^\S{16,128}$",
         test="GET api.openalex.org/works?per-page=1"),
    dict(env="SEMANTIC_SCHOLAR_API_KEY", free=True, secret=True, optional=True,
         what_it_unlocks="Semantic Scholar paper search for the literature engine (keyless is rate-limited to uselessness)",
         required_for="papers (Semantic Scholar part; arXiv/OpenAlex/Crossref/NBER work without it)",
         cost="free (request a key)",
         signup_url="https://www.semanticscholar.org/product/api",
         format_hint=r"^[A-Za-z0-9]{20,60}$",
         test=None),
    dict(env="YOUTUBE_API_KEY", free=True, secret=True,
         what_it_unlocks="YouTube Data API v3: video counts/views for attention series",
         required_for="update step `attention` (YouTube part)",
         cost="free (10,000 quota units/day default)",
         signup_url="https://console.cloud.google.com/apis/library/youtube.googleapis.com  (then Credentials -> API key)",
         format_hint=r"^AIza[0-9A-Za-z_-]{35}$",
         test="GET youtube/v3/videoCategories?regionCode=US (1 quota unit)"),
    dict(env="REDDIT_CLIENT_ID", free=True, secret=True,
         what_it_unlocks="Reddit API: subreddit posts + ticker mentions",
         required_for="update step `attention` (Reddit part, with REDDIT_CLIENT_SECRET)",
         cost="free, but new apps need Reddit approval since Nov 2025 (Responsible Builder Policy)",
         signup_url="https://www.reddit.com/prefs/apps  (create a 'script' app)",
         format_hint=r"^[A-Za-z0-9_-]{14,30}$",
         test="OAuth client_credentials token request (needs the secret too)"),
    dict(env="REDDIT_CLIENT_SECRET", free=True, secret=True,
         what_it_unlocks="secret half of the Reddit app credentials",
         required_for="update step `attention` (Reddit part)",
         cost="free",
         signup_url="https://www.reddit.com/prefs/apps",
         format_hint=r"^[A-Za-z0-9_-]{20,40}$",
         test="tested together with REDDIT_CLIENT_ID"),
    dict(env="MARKET_LAB_UA", free=True, secret=False,
         what_it_unlocks="contact User-Agent required by SEC EDGAR fair-access rules and OpenAlex",
         required_for="steps `edgar`, `ownership`, `openalex` (and polite HTTP generally)",
         cost="free; not a secret",
         signup_url="(none) use 'Your Name you@example.com'",
         format_hint=r"^\S.*\s\S+@\S+\.\S+$",
         test=None),
    dict(env="OPENFDA_API_KEY", free=True, secret=True,
         what_it_unlocks="openFDA higher rate limits (works without a key)",
         required_for="optional; step `biotech` runs without it at lower limits",
         cost="free",
         signup_url="https://open.fda.gov/apis/authentication/",
         format_hint=r"^[A-Za-z0-9]{40}$",
         test="GET api.fda.gov/drug/enforcement.json?limit=1"),
    dict(env="ALPACA_API_KEY_ID", free=True, secret=True, optional=True,
         what_it_unlocks="Alpaca PAPER trading + 1-min bars for scripts/forward_test.py",
         required_for="forward tests on paper (scripts/forward_test.py --broker alpaca)",
         cost="free paper account",
         signup_url="https://app.alpaca.markets  (paper account -> API keys)",
         format_hint=r"^(PK|AK)[A-Z0-9]{14,30}$",
         test="GET paper-api.alpaca.markets/v2/account (read-only; needs the secret too)"),
    dict(env="ALPACA_API_SECRET_KEY", free=True, secret=True, optional=True,
         what_it_unlocks="secret half of the Alpaca key pair (placeholder)",
         required_for="nothing yet",
         cost="free paper account",
         signup_url="https://app.alpaca.markets",
         format_hint=r"^\S{30,50}$",
         test="tested together with ALPACA_API_KEY_ID"),
]
BY_ENV = {k["env"]: k for k in CATALOG}
PAIRS = {"MASSIVE_S3_SECRET": "MASSIVE_S3_KEY", "REDDIT_CLIENT_SECRET": "REDDIT_CLIENT_ID",
         "ALPACA_API_SECRET_KEY": "ALPACA_API_KEY_ID"}

# ----------------------------------------------------------------------------- helpers
ACCOUNT = "keys"
_NAME = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_TOKEN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SECURITY = "/usr/bin/security"
_LINE_MAX = 4000            # `security -i` reads commands with a ~4096-byte line buffer
_INJECTED: dict[str, tuple[str, str]] = {}   # env -> (source, value) set by load()


class KeyStoreError(RuntimeError):
    pass


def service() -> str:
    s = os.environ.get("MARKET_LAB_KEYCHAIN_SERVICE", "market-lab")
    if not _TOKEN.match(s):
        raise KeyStoreError("MARKET_LAB_KEYCHAIN_SERVICE must be [A-Za-z0-9._-]")
    return s


def keys_dir() -> Path:
    d = os.environ.get("MARKET_LAB_KEYS_DIR")
    return Path(d) if d else Path.home() / ".config" / "market-lab"


def keys_file() -> Path:
    return keys_dir() / "keys.env"


def store_pref() -> str:
    p = os.environ.get("MARKET_LAB_KEYS_STORE", "auto").lower()
    return p if p in ("auto", "keychain", "file") else "auto"


def keychain_possible() -> bool:
    return sys.platform == "darwin" and os.path.exists(_SECURITY)


def mask(value: str | None, env: str | None = None) -> str:
    """'db-ABCDEFGH...wxyz' -> 'db-****wxyz'. Short values reveal nothing."""
    if not value:
        return ""
    if env and not BY_ENV.get(env, {}).get("secret", True):
        return value
    prefix = ""
    m = re.match(r"^(db-|AIza|PK|AK)", value)
    if m and len(value) >= 12:
        prefix = m.group(1)
    tail = value[-4:] if len(value) >= 12 else ""
    return f"{prefix}****{tail}"


def redact(text: str, *secrets: str | None) -> str:
    """Remove secrets from an error message (requests puts URLs with api_key= in errors)."""
    text = str(text)
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, mask(s))
    return re.sub(r"(?i)(api[_-]?key|apikey|key|token|secret)=[^&\s'\"]+", r"\1=****", text)


def check_name(name: str) -> str:
    if not _NAME.match(name or ""):
        raise KeyStoreError(f"bad key name {name!r} (expected UPPER_SNAKE_CASE)")
    return name


def clean_value(value: str) -> str:
    v = (value or "").strip()
    if any(c in v for c in "\r\n\x00"):
        raise KeyStoreError("value contains a newline or NUL")
    return v


def check_format(env: str, value: str) -> str | None:
    """None if the value looks right (or there is no hint), else a warning (never the value)."""
    hint = BY_ENV.get(env, {}).get("format_hint")
    if hint and value and not re.match(hint, value):
        return f"{env}: value ({len(value)} chars, {mask(value, env)}) does not match expected format {hint}"
    return None

# ----------------------------------------------------------------------------- file store


def _file_read(path: Path | None = None) -> dict[str, str]:
    path = path or keys_file()
    try:
        st = path.stat()
    except FileNotFoundError:
        return {}
    if st.st_mode & 0o077:
        warnings.warn(f"{path} is readable by other users (mode {stat.filemode(st.st_mode)}); "
                      f"run: chmod 600 '{path}'", stacklevel=3)
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _NAME.match(name):
            continue
        try:
            parts = shlex.split(rest, comments=False, posix=True)
        except ValueError:
            parts = [rest.strip()]
        out[name] = parts[0] if parts else ""
    return out


def _file_write(data: dict[str, str], path: Path | None = None) -> Path:
    """Atomic write, 0600 file in a 0700 dir. The file is shell-sourceable."""
    path = path or keys_file()
    d = path.parent
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".keys.", suffix=".tmp")   # created 0600
    try:
        with os.fdopen(fd, "w") as f:
            f.write("# market-lab API keys. Written by scripts/set_keys.py; keep mode 0600.\n"
                    "# Shell use: set -a; . ~/.config/market-lab/keys.env; set +a\n")
            for k in sorted(data):
                f.write(f"{check_name(k)}={shlex.quote(clean_value(data[k]))}\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    try:
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return path

# ----------------------------------------------------------------------------- keychain store


def _encode(data: dict[str, str]) -> str:
    raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    return "mlk1:" + base64.b64encode(zlib.compress(raw, 9)).decode()


def _decode(blob: str) -> dict[str, str]:
    blob = blob.strip()
    if blob.startswith("mlk1:"):
        d = json.loads(zlib.decompress(base64.b64decode(blob[5:])))
    elif blob.startswith("{"):
        d = json.loads(blob)
    else:
        raise KeyStoreError("Keychain item has an unknown format")
    return {str(k): str(v) for k, v in d.items()}


def _keychain_read() -> tuple[dict[str, str] | None, str]:
    """(data, state): state 'ok' | 'empty' | 'unavailable: <why>'. data None if unavailable."""
    if not keychain_possible():
        return None, "unavailable: not macOS"
    try:
        r = subprocess.run([_SECURITY, "find-generic-password", "-s", service(), "-a", ACCOUNT, "-w"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"unavailable: {type(e).__name__}"
    if r.returncode == 44:          # errSecItemNotFound
        return {}, "empty"
    if r.returncode != 0:           # e.g. 36/51: locked or no UI over SSH
        why = (r.stderr.strip().splitlines() or ["?"])[-1][:120]
        return None, f"unavailable: {why}"
    try:
        return _decode(r.stdout), "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"unavailable: unreadable item ({type(e).__name__})"


def _keychain_write(data: dict[str, str]) -> None:
    """Write the whole dict as one item. The secret goes through stdin of `security -i`,
    never argv; then read back to verify (interactive mode's exit code is not reliable)."""
    if not keychain_possible():
        raise KeyStoreError("Keychain not available on this OS")
    enc = _encode(data)
    line = (f"add-generic-password -U -s {service()} -a {ACCOUNT} "
            f"-l market-lab-api-keys -D market-lab-keys -w {enc}\n")
    if len(line) > _LINE_MAX:
        raise KeyStoreError("too many/long keys for one Keychain item; use --store file")
    try:
        r = subprocess.run([_SECURITY, "-i"], input=line, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise KeyStoreError(f"Keychain write failed: {type(e).__name__}") from None
    back, state = _keychain_read()
    if back != data:
        first = next((ln for ln in r.stderr.splitlines() if enc not in ln), "")[:160]
        raise KeyStoreError(f"Keychain write failed ({state}; {first.strip() or 'rc=%d' % r.returncode})")

# ----------------------------------------------------------------------------- public API


def read_all() -> dict[str, tuple[str, str]]:
    """Every stored key -> (value, source), file beating keychain. Does not look at env."""
    pref = store_pref()
    out: dict[str, tuple[str, str]] = {}
    if pref in ("auto", "keychain") and keychain_possible():
        kc, _ = _keychain_read()
        for k, v in (kc or {}).items():
            out[k] = (v, "keychain")
    if pref in ("auto", "file"):
        for k, v in _file_read().items():
            out[k] = (v, "file")
    return out


def load(override: bool = False) -> dict[str, str]:
    """Put stored keys into os.environ, skipping names already set (env wins) unless
    override=True. Silent when nothing is stored. Returns {env: source} of what it set."""
    if os.environ.get("MARKET_LAB_NO_KEYS") == "1":
        return {}
    try:
        stored = read_all()
    except Exception as e:  # noqa: BLE001  (never break an import over keys)
        warnings.warn(f"market-lab keys not loaded: {type(e).__name__}", stacklevel=2)
        return {}
    done = {}
    for k, (v, src) in stored.items():
        if not v or not _NAME.match(k):
            continue
        if override or not os.environ.get(k):
            os.environ[k] = v
            _INJECTED[k] = (src, v)
            done[k] = src
    return done


def status() -> list[tuple[str, bool, str | None, str]]:
    """[(env, set?, source, masked)] for every catalog key plus any extra stored names.
    source: 'env' (set outside market-lab), 'file', 'keychain', or None."""
    stored = read_all()
    names = [k["env"] for k in CATALOG] + sorted(set(stored) - set(BY_ENV))
    rows = []
    for n in names:
        ev = os.environ.get(n)
        if ev and _INJECTED.get(n, (None, None))[1] != ev:
            rows.append((n, True, "env", mask(ev, n)))
        elif n in stored and stored[n][0]:
            v, src = stored[n]
            rows.append((n, True, src, mask(v, n)))
        elif ev:
            rows.append((n, True, _INJECTED[n][0], mask(ev, n)))
        else:
            rows.append((n, False, None, ""))
    return rows


def resolve_store(store: str | None = None) -> str:
    """'keychain' or 'file' for writes. auto = Keychain if reachable, else file."""
    s = (store or store_pref()).lower()
    if s == "file":
        return "file"
    if s == "keychain":
        if not keychain_possible():
            raise KeyStoreError("Keychain not available on this OS; use --store file")
        return "keychain"
    if keychain_possible() and _keychain_read()[0] is not None:
        return "keychain"
    return "file"


def save(updates: dict[str, str | None], store: str | None = None) -> str:
    """Apply {env: value} (None or '' deletes) and return the store written.
    Deletes are applied to every reachable store. A value saved to the Keychain is removed
    from the file so a stale file entry cannot shadow it."""
    explicit = (store or store_pref()).lower() == "keychain"
    target = resolve_store(store)
    sets = {check_name(k): clean_value(v) for k, v in updates.items() if v}
    dels = {check_name(k) for k, v in updates.items() if not v}
    fdata = _file_read()
    if target == "keychain":
        try:
            kc, state = _keychain_read()
            if kc is None:
                raise KeyStoreError(f"Keychain {state}; use --store file")
            new = {k: v for k, v in kc.items() if k not in dels} | sets
            if new != kc:
                _keychain_write(new)
        except KeyStoreError as e:
            if explicit:
                raise
            warnings.warn(f"{e}; saved to {keys_file()} instead", stacklevel=2)
            target = "file"
    if target == "keychain":
        fnew = {k: v for k, v in fdata.items() if k not in dels and k not in sets}
    else:
        fnew = {k: v for k, v in fdata.items() if k not in dels} | sets
        if dels and store_pref() != "file" and keychain_possible():
            kc, _ = _keychain_read()
            if kc and dels & set(kc):
                try:
                    _keychain_write({k: v for k, v in kc.items() if k not in dels})
                except KeyStoreError:
                    pass
    if fnew != fdata or (target == "file" and not keys_file().exists()):
        _file_write(fnew)
    for k in dels:          # forget what load() put in env for deleted keys
        if k in _INJECTED and os.environ.get(k) == _INJECTED[k][1]:
            os.environ.pop(k, None)
            _INJECTED.pop(k, None)
    return target
