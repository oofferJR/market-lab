"""lab.keys + scripts/set_keys.py, fully offline. Uses a temp HOME and the file store;
the real Keychain is never touched (store forced to 'file' and the security binary path
pointed at a nonexistent file).
Run:  python tests/test_keys.py
"""
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOME = tempfile.mkdtemp(prefix="market_lab_keys_")
os.environ["HOME"] = HOME
os.environ["MARKET_LAB_KEYS_STORE"] = "file"
os.environ["MARKET_LAB_KEYCHAIN_SERVICE"] = "market-lab-test-never-used"
os.environ.pop("MARKET_LAB_KEYS_DIR", None)
os.environ.pop("MARKET_LAB_NO_KEYS", None)
sys.path.insert(0, str(ROOT))

from lab import keys as K  # noqa: E402

K._SECURITY = "/nonexistent/security"          # belt and braces: no Keychain calls possible
assert not K.keychain_possible()

FRED = "abcdef0123456789abcdef0123456789"                     # fake, right shape
DB = "db-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4P"                  # fake, 32 chars
for n in ("FRED_API_KEY", "DATABENTO_API_KEY", "EIA_API_KEY", "MARKET_LAB_UA"):
    os.environ.pop(n, None)


def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def cli(*args, stdin=None, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("FRED_API_KEY", "DATABENTO_API_KEY")}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "set_keys.py"), *args],
                          input=stdin, capture_output=True, text=True, env=env, timeout=60)


def main():
    path = pathlib.Path(HOME) / ".config" / "market-lab" / "keys.env"
    assert K.keys_file() == path

    # 1) nothing stored: load is silent and sets nothing
    assert K.load() == {}
    assert not path.exists()

    # 2) masking
    assert K.mask(DB) == "db-****" + DB[-4:], K.mask(DB)
    assert K.mask(FRED) == "****" + FRED[-4:]
    assert K.mask("short") == "****"
    assert K.mask("Jane Doe jane@example.com", "MARKET_LAB_UA") == "Jane Doe jane@example.com"
    assert FRED not in K.redact(f"GET https://x/fred?api_key={FRED}&f=json failed", FRED)
    assert "api_key=****" in K.redact("https://x/?api_key=zzzzzzzzzz")

    # 3) save -> 0600 file in 0700 dir, atomic (no temp files left), shell-quoted
    assert K.save({"FRED_API_KEY": FRED, "DATABENTO_API_KEY": DB,
                   "MARKET_LAB_UA": "Jane Doe jane@example.com"}) == "file"
    assert mode(path) == 0o600, oct(mode(path))
    assert mode(path.parent) == 0o700, oct(mode(path.parent))
    assert [p.name for p in path.parent.iterdir()] == ["keys.env"]
    assert K._file_read()["MARKET_LAB_UA"] == "Jane Doe jane@example.com"
    out = subprocess.run(["sh", "-c", f'set -a; . "{path}"; printf %s "$MARKET_LAB_UA"'],
                         capture_output=True, text=True).stdout
    assert out == "Jane Doe jane@example.com", out                 # file is sourceable

    # 4) format hints
    assert K.check_format("FRED_API_KEY", FRED) is None
    assert K.check_format("DATABENTO_API_KEY", DB) is None
    w = K.check_format("DATABENTO_API_KEY", "xx-123")
    assert w and "xx-123" not in w.replace("6 chars", "")

    # 5) env wins; load fills only missing names
    os.environ["FRED_API_KEY"] = "from-the-environment-000000000000"
    got = K.load()
    assert "FRED_API_KEY" not in got and got.get("DATABENTO_API_KEY") == "file", got
    assert os.environ["FRED_API_KEY"] == "from-the-environment-000000000000"
    assert os.environ["DATABENTO_API_KEY"] == DB
    st = {r[0]: r for r in K.status()}
    assert st["FRED_API_KEY"][1:3] == (True, "env")
    assert st["DATABENTO_API_KEY"] == ("DATABENTO_API_KEY", True, "file", K.mask(DB))
    assert st["EIA_API_KEY"] == ("EIA_API_KEY", False, None, "")
    assert all(DB not in str(r) and FRED not in str(r) for r in K.status())
    del os.environ["FRED_API_KEY"]

    # 6) opt-out
    os.environ["MARKET_LAB_NO_KEYS"] = "1"
    os.environ.pop("DATABENTO_API_KEY")
    assert K.load() == {} and "DATABENTO_API_KEY" not in os.environ
    del os.environ["MARKET_LAB_NO_KEYS"]

    # 7) delete (also clears what load() injected)
    K.load()
    assert os.environ.get("DATABENTO_API_KEY") == DB
    K.save({"DATABENTO_API_KEY": None})
    assert "DATABENTO_API_KEY" not in K._file_read()
    assert "DATABENTO_API_KEY" not in os.environ
    assert mode(path) == 0o600

    # 8) bad input rejected
    for bad in ({"lower_case": "x"}, {"FRED_API_KEY": "a\nb"}):
        try:
            K.save(bad)
            raise AssertionError(f"accepted {bad}")
        except K.KeyStoreError:
            pass

    # 9) loose perms warn
    os.chmod(path, 0o644)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        K._file_read()
    assert any("readable by other users" in str(c.message) for c in caught)
    os.chmod(path, 0o600)

    # 10) Keychain payload encoding (pure; no subprocess): roundtrip and fits `security -i`
    many = {e["env"]: "x" * 48 for e in K.CATALOG}
    enc = K._encode(many)
    assert K._decode(enc) == many and len(enc) < K._LINE_MAX - 120, len(enc)
    assert K._decode('{"A_B": "1"}') == {"A_B": "1"}

    # 11) CLI: --set NAME --stdin (pipe), never echoes the value
    r = cli("--set", "FRED_API_KEY", "--stdin", stdin=FRED + "\n")
    assert r.returncode == 0, r.stderr
    assert FRED not in r.stdout + r.stderr and K.mask(FRED) in r.stdout, r.stdout
    assert K._file_read()["FRED_API_KEY"] == FRED and mode(path) == 0o600
    r = cli("--set", "FRED_API_KEY", "--stdin", stdin="-\n")          # '-' deletes
    assert r.returncode == 0 and "FRED_API_KEY" not in K._file_read(), r.stdout + r.stderr
    r = cli("--set", "DATABENTO_API_KEY", "--stdin", stdin="nope\n")   # bad format, piped: warns, saves
    assert r.returncode == 0 and "warning" in r.stdout and "nope" not in r.stdout

    # 12) CLI: --import-env, --list, --delete, interactive refuses without a TTY
    r = cli("--import-env", env_extra={"FRED_API_KEY": FRED, "DATABENTO_API_KEY": DB})
    assert r.returncode == 0, r.stderr
    assert FRED not in r.stdout and DB not in r.stdout
    assert K._file_read()["FRED_API_KEY"] == FRED and K._file_read()["DATABENTO_API_KEY"] == DB
    r = cli("--list")
    assert r.returncode == 0 and K.mask(DB) in r.stdout and DB not in r.stdout, r.stdout
    assert "[file]" in r.stdout
    r = cli("--delete", "DATABENTO_API_KEY")
    assert r.returncode == 0 and "DATABENTO_API_KEY" not in K._file_read()
    r = cli(stdin="")
    assert r.returncode != 0 and "terminal" in r.stderr

    # 13) the repo holds no key file
    assert not list(ROOT.glob("**/keys.env"))
    print("ok")


if __name__ == "__main__":
    main()
