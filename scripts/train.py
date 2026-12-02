"""Usage: python scripts/train.py --config configs/official_baseline.yaml [key=value ...] [--resume | --overwrite]

Runs save a checkpoint after every epoch. After an interruption (for example a power cut),
run the same command with --resume; the result is identical to an uninterrupted run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xacle.train import load_config, run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="e.g. protocol=logo train.rank_weight=0.5")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from its checkpoint")
    ap.add_argument("--overwrite", action="store_true", help="discard an existing run with the same name")
    args = ap.parse_args()
    run(load_config(args.config, args.overrides), resume=args.resume, overwrite=args.overwrite)
