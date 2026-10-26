"""Step 1: understand the market before testing anything.
    python scripts/run_atlas.py --sym ES
"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lab import atlas, config, regimes
from lab.data import store

ap = argparse.ArgumentParser(); ap.add_argument("--sym", default="ES"); a = ap.parse_args()
bars = store.load(a.sym)
feats = regimes.build(a.sym, bars)
feats.to_parquet(config.OUT / f"features_{a.sym}.parquet")
print("atlas ->", atlas.build(a.sym, feats, bars))
