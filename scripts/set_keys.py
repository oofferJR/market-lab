"""Enter, check and manage market-lab API keys (stored in the macOS Keychain, or in
~/.config/market-lab/keys.env when the Keychain is unreachable, e.g. over SSH).

    .venv312/bin/python scripts/set_keys.py              # interactive: every key, hidden input
    .venv312/bin/python scripts/set_keys.py --test       # ... and test each new value (free calls)
    .venv312/bin/python scripts/set_keys.py --list       # status only (masked)
    .venv312/bin/python scripts/set_keys.py --check      # status + test every key that is set
    .venv312/bin/python scripts/set_keys.py --set FRED_API_KEY          # one key, hidden prompt
    op read op://vault/fred/key | .venv312/bin/python scripts/set_keys.py --set FRED_API_KEY --stdin
    .venv312/bin/python scripts/set_keys.py --delete FRED_API_KEY
    .venv312/bin/python scripts/set_keys.py --import-env # copy exported env vars into storage
    ... --store file|keychain                            # force a store (default: auto)

At a prompt: Enter keeps the current value, "-" deletes it. Values are never echoed or
printed; status shows them masked (db-****abcd). See docs/KEYS.md.
"""
from __future__ import annotations

import argparse
import getpass
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lab import keys as K  # noqa: E402  (lab.keys has no heavy imports)

TIMEOUT = (4, 8)    # connect, read seconds


# ----------------------------------------------------------------------------- display
def _group(entry: dict) -> str:
    if entry.get("optional"):
        return "Optional / later (broker, paper trading)"
    return "Free" if entry["free"] else "Paid (or paid plan needed)"


def _ordered() -> list[dict]:
    """Free first, then paid, then optional placeholders."""
    return sorted(K.CATALOG, key=lambda e: (bool(e.get("optional")), not e["free"]))


def print_status(show_catalog: bool = False) -> None:
    rows = {r[0]: r for r in K.status()}
    pref = K.store_pref()
    kc_state = K._keychain_read()[1] if pref != "file" and K.keychain_possible() else "not used"
    print(f"Storage: Keychain service '{K.service()}' account '{K.ACCOUNT}' ({kc_state}); "
          f"file {K.keys_file()} ({'exists' if K.keys_file().exists() else 'absent'})")
    groups: dict[str, list[dict]] = {}
    for e in _ordered():
        groups.setdefault(_group(e), []).append(e)
    for g, entries in groups.items():
        print(f"\n{g}")
        for e in entries:
            _, is_set, src, masked = rows[e["env"]]
            state = f"{masked:<16} [{src}]" if is_set else "-- not set --"
            print(f"  {e['env']:<22} {state:<32} {e['what_it_unlocks'][:70]}")
            if show_catalog:
                print(f"  {'':<22} cost: {e['cost']}\n  {'':<22} get it: {e['signup_url']}")
    extra = [r for n, r in rows.items() if n not in K.BY_ENV]
    if extra:
        print("\nOther stored names")
        for n, is_set, src, masked in extra:
            print(f"  {n:<22} {masked:<16} [{src}]")
    print()


# ----------------------------------------------------------------------------- free validation calls
def _ua() -> str:
    return os.environ.get("MARKET_LAB_UA") or "market-lab set_keys.py"


def _http(method, url, *, secrets=(), **kw):
    import requests
    kw.setdefault("timeout", TIMEOUT)
    kw.setdefault("headers", {}).setdefault("User-Agent", _ua())
    try:
        return requests.request(method, url, **kw), None
    except Exception as e:  # noqa: BLE001
        return None, K.redact(f"{type(e).__name__}", *secrets)


def _by_status(r, err, ok=(200,), bad=(400, 401, 403)):
    if r is None:
        return None, f"no answer ({err})"
    if r.status_code in ok:
        return True, f"OK (HTTP {r.status_code})"
    if r.status_code in bad:
        return False, f"rejected (HTTP {r.status_code})"
    return None, f"inconclusive (HTTP {r.status_code})"


def t_fred(v, _):
    r, e = _http("GET", "https://api.stlouisfed.org/fred/series", secrets=[v],
                 params={"series_id": "GDP", "api_key": v, "file_type": "json"})
    return _by_status(r, e)


def t_eia(v, _):
    r, e = _http("GET", "https://api.eia.gov/v2/", secrets=[v], params={"api_key": v})
    return _by_status(r, e)


def t_databento(v, _):
    r, e = _http("GET", "https://hist.databento.com/v0/metadata.list_datasets", secrets=[v], auth=(v, ""))
    return _by_status(r, e)


def t_massive_api(v, _):
    base = os.environ.get("MASSIVE_API_BASE", "https://api.massive.com")
    r, e = _http("GET", f"{base}/v3/reference/tickers", secrets=[v], params={"limit": 1},
                 headers={"Authorization": f"Bearer {v}"})
    return _by_status(r, e)


def t_massive_s3(secret, vals):
    key = vals.get("MASSIVE_S3_KEY")
    if not key or not secret:
        return None, "needs both MASSIVE_S3_KEY and MASSIVE_S3_SECRET"
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError
    except ImportError:
        return None, "boto3 not installed"
    try:
        c = boto3.Session(aws_access_key_id=key, aws_secret_access_key=secret).client(
            "s3", endpoint_url=os.environ.get("MASSIVE_S3_ENDPOINT", "https://files.massive.com"),
            config=Config(signature_version="s3v4", connect_timeout=4, read_timeout=8,
                          retries={"max_attempts": 1}))
        c.list_objects_v2(Bucket="flatfiles", Prefix="us_stocks_sip/", Delimiter="/", MaxKeys=1)
        return True, "OK (listed flatfiles/us_stocks_sip/)"
    except ClientError as ex:
        code = ex.response.get("Error", {}).get("Code", "?")
        if code == "AccessDenied":
            return False, "AccessDenied (wrong key pair, or plan lacks flat files)"
        return False, f"rejected ({code})"
    except Exception as ex:  # noqa: BLE001
        return None, f"no answer ({type(ex).__name__})"


def t_etherscan(v, _):
    r, e = _http("GET", "https://api.etherscan.io/v2/api", secrets=[v], params=dict(
        chainid=1, module="account", action="balance", tag="latest",
        address="0x0000000000000000000000000000000000000000", apikey=v))
    if r is None or r.status_code != 200:
        return _by_status(r, e)
    try:
        j = r.json()
    except ValueError:
        return None, "inconclusive (non-JSON reply)"
    if str(j.get("status")) == "1":
        return True, "OK"
    msg = str(j.get("result", ""))
    return (False, "rejected (invalid API key)") if "invalid api key" in msg.lower() \
        else (None, f"inconclusive ({K.redact(msg[:80], v)})")


def t_helius(v, _):
    r, e = _http("POST", "https://mainnet.helius-rpc.com/", secrets=[v], params={"api-key": v},
                 json={"jsonrpc": "2.0", "id": 1, "method": "getHealth"})
    ok, msg = _by_status(r, e)
    if ok is False and r is not None and r.status_code == 403:
        msg += " - invalid key, or plan lacks mainnet RPC"
    return ok, msg


def t_openalex(v, _):
    r, e = _http("GET", "https://api.openalex.org/works", secrets=[v],
                 params={"per-page": 1, "select": "id", "api_key": v})
    return _by_status(r, e)


def t_youtube(v, _):
    r, e = _http("GET", "https://www.googleapis.com/youtube/v3/videoCategories", secrets=[v],
                 params={"part": "snippet", "regionCode": "US", "key": v})
    if r is not None and r.status_code == 403:
        return False, "HTTP 403 (key OK but YouTube Data API v3 not enabled, or key restricted)"
    return _by_status(r, e)


def t_reddit(secret, vals):
    cid = vals.get("REDDIT_CLIENT_ID")
    if not cid or not secret:
        return None, "needs both REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET"
    r, e = _http("POST", "https://www.reddit.com/api/v1/access_token", secrets=[cid, secret],
                 auth=(cid, secret), data={"grant_type": "client_credentials"})
    if r is not None and r.status_code == 200:
        try:
            ok = "access_token" in r.json()
        except ValueError:
            ok = False
        return (True, "OK (token issued)") if ok else (False, "rejected (no token)")
    return _by_status(r, e)


def t_openfda(v, _):
    r, e = _http("GET", "https://api.fda.gov/drug/enforcement.json", secrets=[v],
                 params={"limit": 1, "api_key": v})
    return _by_status(r, e)


def t_alpaca(secret, vals):
    kid = vals.get("ALPACA_API_KEY_ID")
    if not kid or not secret:
        return None, "needs both ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY"
    r, e = _http("GET", "https://paper-api.alpaca.markets/v2/account", secrets=[kid, secret],
                 headers={"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": secret})
    return _by_status(r, e)


TESTS = {
    "FRED_API_KEY": t_fred, "EIA_API_KEY": t_eia, "DATABENTO_API_KEY": t_databento,
    "MASSIVE_API_KEY": t_massive_api, "MASSIVE_S3_SECRET": t_massive_s3,
    "ETHERSCAN_API_KEY": t_etherscan, "HELIUS_API_KEY": t_helius,
    "OPENALEX_API_KEY": t_openalex, "YOUTUBE_API_KEY": t_youtube,
    "REDDIT_CLIENT_SECRET": t_reddit, "OPENFDA_API_KEY": t_openfda,
    "ALPACA_API_SECRET_KEY": t_alpaca,
}
# the first half of a pair is tested when its secret is known
_PAIR_OF = {v: k for k, v in K.PAIRS.items()}


def run_test(env: str, values: dict[str, str]) -> tuple[bool | None, str] | None:
    """Test `env` using values (current + newly entered). None if there is no test."""
    target = _PAIR_OF.get(env, env)
    fn = TESTS.get(target)
    if fn is None or not values.get(target):
        return None
    try:
        return fn(values[target], values)
    except Exception as ex:  # noqa: BLE001  never leak a traceback with a key in it
        return None, f"test error ({type(ex).__name__})"


def _say_test(env: str, res) -> None:
    if res is None:
        return
    ok, msg = res
    tag = {True: "PASS", False: "FAIL", None: "????"}[ok]
    print(f"    test {_PAIR_OF.get(env, env)}: {tag} {msg}")


# ----------------------------------------------------------------------------- input
def _current_values() -> dict[str, str]:
    """Env (wins) over stored values: what lab.keys.load() would give a fresh process."""
    vals = {k: v for k, (v, _) in K.read_all().items()}
    for e in K.BY_ENV:
        if os.environ.get(e):
            vals[e] = os.environ[e]
    return vals


def _yes(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _accept(env: str, value: str, vals: dict[str, str], test: bool, interactive: bool) -> bool:
    warn = K.check_format(env, value)
    if warn:
        print(f"    warning: {warn}")
        if interactive and not _yes("    save anyway? [y/N] "):
            return False
    if test:
        trial = dict(vals, **{env: value})
        res = run_test(env, trial)
        _say_test(env, res)
        if res and res[0] is False and interactive and not _yes("    save anyway? [y/N] "):
            return False
    return True


def interactive(store: str | None, test: bool) -> int:
    print(__doc__.split("\n\n")[0] + "\n")
    print_status(show_catalog=True)
    target = K.resolve_store(store)
    print(f"New values will be saved to: {target}"
          + (f" ({K.keys_file()})" if target == "file" else f" (Keychain item '{K.service()}')"))
    print('Hidden input. Enter = keep, "-" = delete, Ctrl-C = quit without saving.\n')
    rows = {r[0]: r for r in K.status()}
    vals = _current_values()
    updates: dict[str, str | None] = {}
    try:
        for e in _ordered():
            env = e["env"]
            _, is_set, src, masked = rows[env]
            cur = f"{masked} from {src}" if is_set else "not set"
            if src == "env":
                cur += "; env var wins over storage"
            ask = input if not e.get("secret", True) else getpass.getpass
            raw = ask(f"{env} [{cur}]: ").strip()
            if not raw:
                continue
            if raw == "-":
                updates[env] = None
                vals.pop(env, None)
                print("    will delete")
                continue
            try:
                raw = K.clean_value(raw)
            except K.KeyStoreError as ex:
                print(f"    skipped: {ex}")
                continue
            if _accept(env, raw, vals, test, interactive=True):
                updates[env] = raw
                vals[env] = raw
                print(f"    will save {K.mask(raw, env)}")
    except (KeyboardInterrupt, EOFError):
        print("\nAborted; nothing saved.")
        return 130
    if not updates:
        print("No changes.")
        return 0
    used = K.save(updates, store)
    print(f"\nSaved {len(updates)} change(s) to {used}.")
    print_status()
    return 0


def set_one(name: str, store: str | None, from_stdin: bool, test: bool) -> int:
    K.check_name(name)
    if name not in K.BY_ENV:
        print(f"note: {name} is not in the catalog; storing it anyway", file=sys.stderr)
    if from_stdin and not sys.stdin.isatty():
        raw = sys.stdin.readline()
    else:
        raw = getpass.getpass(f"{name} (hidden; '-' deletes): ")
    raw = raw.strip()
    if not raw:
        print("empty input; nothing changed", file=sys.stderr)
        return 1
    if raw == "-":
        used = K.save({name: None}, store)
        print(f"deleted {name} ({used})")
        return 0
    raw = K.clean_value(raw)
    vals = _current_values()
    if not _accept(name, raw, vals, test, interactive=sys.stdin.isatty()):
        print("not saved")
        return 1
    used = K.save({name: raw}, store)
    print(f"saved {name} = {K.mask(raw, name)} ({used})")
    return 0


def import_env(store: str | None, test: bool) -> int:
    found = {e: os.environ[e].strip() for e in K.BY_ENV if os.environ.get(e, "").strip()}
    if not found:
        print("none of the catalog variables are exported in this shell")
        return 1
    vals = _current_values()
    for e, v in found.items():
        print(f"  {e} = {K.mask(v, e)}")
        _accept(e, v, vals, test, interactive=False)
    used = K.save(found, store)
    print(f"imported {len(found)} key(s) into {used}")
    return 0


def check_all() -> int:
    print_status()
    vals = _current_values()
    bad = 0
    seen = set()
    for e in K.CATALOG:
        env = e["env"]
        if not vals.get(env):
            continue
        warn = K.check_format(env, vals[env])
        if warn:
            print(f"  format: {warn}")
        target = _PAIR_OF.get(env, env)
        if target in seen:
            continue
        seen.add(target)
        res = run_test(env, vals)
        if res is not None:
            _say_test(env, res)
            bad += res[0] is False
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Enter/check market-lab API keys (values never printed).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="show status (masked) and exit")
    g.add_argument("--check", action="store_true", help="status + free test call for every set key")
    g.add_argument("--set", metavar="NAME", help="set one key (hidden prompt, or --stdin)")
    g.add_argument("--delete", metavar="NAME", help="delete one key from every store")
    g.add_argument("--import-env", action="store_true", help="copy exported catalog env vars into storage")
    ap.add_argument("--stdin", action="store_true", help="with --set: read one line from stdin (pipe)")
    ap.add_argument("--store", choices=["auto", "keychain", "file"], default=None,
                    help="where to save (default auto: Keychain if reachable, else the 0600 file)")
    ap.add_argument("--test", action="store_true", help="test new values with a free read-only request")
    a = ap.parse_args(argv)
    if a.store:
        os.environ["MARKET_LAB_KEYS_STORE"] = a.store   # reads follow the same choice
    try:
        if a.list:
            print_status(show_catalog=True)
            return 0
        if a.check:
            return check_all()
        if a.set:
            return set_one(a.set, a.store, a.stdin, a.test)
        if a.delete:
            used = K.save({K.check_name(a.delete): None}, a.store)
            print(f"deleted {a.delete} ({used} + any other reachable store)")
            return 0
        if a.import_env:
            return import_env(a.store, a.test)
        if a.stdin:
            ap.error("--stdin needs --set NAME")
        if not sys.stdin.isatty():
            ap.error("interactive mode needs a terminal; use --set NAME --stdin to pipe")
        return interactive(a.store, a.test)
    except K.KeyStoreError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
