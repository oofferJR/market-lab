# API keys

Every key is optional. Without one, the steps that need it are skipped, not failed. Enter
keys once with `scripts/set_keys.py`; `lab.keys.load()` puts them into the environment of
every run. Anything you `export` yourself always wins.

## The keys

| Env var | Unlocks | Cost | Sign up | Skipped without it |
|---|---|---|---|---|
| `DATABENTO_API_KEY` | CME futures 1-min (index, rates, FX, energy, metals, ags) | $125 free credit for new accounts (expires), then pay per use | databento.com/signup, then portal > API keys (key starts `db-`, 32 chars) | `futures` |
| `MASSIVE_S3_KEY` + `MASSIVE_S3_SECRET` | Massive (formerly Polygon) flat files: stocks/ETF daily + 1-min, options | paid plan with Flat Files (check massive.com/pricing) | massive.com dashboard > Flat Files | `stocks` |
| `MASSIVE_API_KEY` | Massive REST: ticker news, reference data | free Basic tier is limited; depth depends on plan | massive.com/dashboard/keys | `news` |
| `FRED_API_KEY` | release calendar, first-release (ALFRED vintage) values | free | fredaccount.stlouisfed.org/apikeys | `calendar` (+ vintages in `fred`) |
| `EIA_API_KEY` | weekly oil/gas inventories | free | eia.gov/opendata/register.php | EIA part of `macro_extra` |
| `ETHERSCAN_API_KEY` | EVM wallet tracking (Etherscan v2) | free tier | etherscan.io/apis | wallet part of `onchain` |
| `HELIUS_API_KEY` | Solana RPC / wallet history | low-cost or free tier with credits; plans changed in 2026, check | dashboard.helius.dev | Solana wallets (planned) |
| `OPENALEX_API_KEY` | OpenAlex papers/citations (keys required since early 2026) | free key with a daily allowance; heavy use is metered | openalex.org/settings/api | `openalex` |
| `YOUTUBE_API_KEY` | YouTube Data API v3 counts/views | free (default 10k units/day) | Google Cloud console: enable YouTube Data API v3, then Credentials > API key | YouTube part of `attention` |
| `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET` | subreddit posts, ticker mentions | free; new apps need Reddit approval since Nov 2025 | reddit.com/prefs/apps ("script" app) | Reddit part of `attention` |
| `MARKET_LAB_UA` | contact User-Agent, `Name email` (not a secret) | free | none | SEC/OpenAlex may block requests without it (`edgar`, `ownership`, `openalex`) |
| `OPENFDA_API_KEY` | higher openFDA rate limits | free | open.fda.gov/apis/authentication | nothing (`biotech` runs slower) |
| `ALPACA_API_KEY_ID` + `ALPACA_API_SECRET_KEY` | paper trading (placeholder) | free paper account | app.alpaca.markets | nothing yet |

IBKR needs no stored key: it signs in through TWS or the Client Portal gateway. Costs and
policies change. The table was checked on 2026-10-25; anything marked "check" was uncertain then.

## Entering keys

```zsh
.venv312/bin/python scripts/set_keys.py            # every key: hidden input, Enter = keep, "-" = delete
.venv312/bin/python scripts/set_keys.py --test     # also test each new value with a free read-only call
.venv312/bin/python scripts/set_keys.py --list     # status, masked (db-****abcd) with its source
.venv312/bin/python scripts/set_keys.py --check    # status + free test call for every key that is set
.venv312/bin/python scripts/set_keys.py --set FRED_API_KEY
.venv312/bin/python scripts/set_keys.py --delete FRED_API_KEY
.venv312/bin/python scripts/set_keys.py --import-env   # copy keys already exported in this shell
```

Pipe from a password manager. The value goes through stdin and is never echoed:

```zsh
op read "op://Private/FRED/credential" | .venv312/bin/python scripts/set_keys.py --set FRED_API_KEY --stdin
security find-generic-password -s fred -w | .venv312/bin/python scripts/set_keys.py --set FRED_API_KEY --stdin
```

The test calls are free metadata or one-row requests: Databento `metadata.list_datasets`,
FRED `series?series_id=GDP`, EIA `/v2/`, Etherscan zero-address balance, Helius `getHealth`
(1 credit), OpenAlex 1 work, YouTube `videoCategories` (1 unit), openFDA 1 row, Reddit
token request, Massive S3 list of one key, Alpaca paper `/v2/account`. Each times out after
about 8 s. The result shows PASS, FAIL or ???? with an HTTP status, never a key or a response body.

## Over SSH, or on Linux

Run the same command over SSH. The script uses the macOS Keychain when it can reach it.
Over SSH the login keychain is usually locked or refuses interaction, so the script falls
back to `~/.config/market-lab/keys.env`. That file is mode 0600, sits in a 0700 directory,
is written atomically, and lives outside the repo. Linux always uses the file.

- Force a store: `--store file` or `--store keychain` (or `MARKET_LAB_KEYS_STORE=file`).
- One-off injection without storing: `ssh mac 'FRED_API_KEY=... python -m lab.update --only calendar'`. Environment variables beat stored keys. The value is still visible in that remote shell's history and `ps`, so prefer `--set NAME --stdin`.
- The file can be sourced by a shell: `set -a; . ~/.config/market-lab/keys.env; set +a`.

Load order is environment, then file, then Keychain. Saving a key to the Keychain removes
it from the file, so a value saved over SSH (file) and a value saved later at the desk
(Keychain) never leave a stale copy that wins.

## Security notes

- **No secrets in argv.** `security add-generic-password -w VALUE` would put the key in the
  process list. The script instead sends the command to `security -i` (interactive mode)
  on stdin. The payload is zlib+base64 JSON, so it needs no quoting. Reading uses
  `find-generic-password -w`, which returns the value on stdout. `security -i` reads at most
  about 4 KB per line. That fits every catalog key with room to spare. If you go over, the
  script tells you to use `--store file`.
- **Why not `keyring`?** It is not installed, and this repo adds no dependencies. On macOS it
  wraps the same Keychain anyway.
- **Keychain access control.** The item is created by `/usr/bin/security`, so only that tool
  reads it without a prompt. Other apps get the normal Keychain prompt. The item is
  `market-lab` / `keys` in Keychain Access.
- **Nothing is printed.** Status shows `prefix****last4`. Error messages from test calls are
  redacted, because `requests` errors can contain URLs with `api_key=`.
- **Nothing goes in the repo.** Don't commit `.env` files. If the key file's permissions get
  loosened, `load()` warns.
- **Opt out:** set `MARKET_LAB_NO_KEYS=1` (tests do this), and `load()` does nothing.
