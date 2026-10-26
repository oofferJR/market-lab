"""Write fake bars into data/bars so you can try the scripts before buying data.
    python scripts/make_synthetic.py --plant 8     (plant an 8-tick reversal edge)
"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lab.data import synthetic
ap = argparse.ArgumentParser(); ap.add_argument("--sym", default="ES"); ap.add_argument("--plant", type=float, default=0)
a = ap.parse_args()
df = synthetic.write(a.sym, plant_ticks=a.plant)
print(f"wrote {len(df):,} synthetic bars for {a.sym}")
