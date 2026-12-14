"""Check raw score files before analysis.   python check_scores.py [scores_folder] [--expect 620]
Every model file must have 31 items x 4 input variants x 5 images = 620 rows, no duplicates, no NaN/inf, finite scores."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith("--")]
folder = Path(args[0]) if args else Path(__file__).resolve().parent / "scores"
expect = int(sys.argv[sys.argv.index("--expect") + 1]) if "--expect" in sys.argv else 620
ok = True
for p in sorted(folder.glob("*.csv")):
    d = pd.read_csv(p)
    dups = int(d.duplicated(["item_id", "input_variant", "image_idx"]).sum())
    bad = int((~np.isfinite(d.score.astype(float))).sum())
    spread = d.groupby(["item_id", "input_variant"]).score.agg(lambda s: s.max() - s.min())
    flat = int((spread == 0).sum())
    variants = sorted(d.input_variant.unique())
    good = len(d) == expect and dups == 0 and bad == 0 and flat == 0 and variants == ["compound_only", "original", "paraphrase", "sense_flip"]
    ok &= good
    print(f"{p.name}: rows {len(d)} (expect {expect}), duplicates {dups}, non-finite {bad}, "
          f"inputs with identical scores for all 5 images {flat}, items {d.item_id.nunique()}, variants {variants} -> {'OK' if good else 'PROBLEM'}")
sys.exit(0 if ok else 1)
