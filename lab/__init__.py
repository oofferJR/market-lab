"""market-lab. Importing any part of `lab` loads stored API keys (Keychain or
~/.config/market-lab/keys.env) into the environment; real env vars always win.
Set MARKET_LAB_NO_KEYS=1 to skip (the tests do)."""
import os as _os

if _os.environ.get("MARKET_LAB_NO_KEYS") != "1":
    try:
        from lab import keys as _keys
        _keys.load()
    except Exception as _e:              # never let key storage break research code
        print(f"[market-lab] could not load stored keys: {_e}")
