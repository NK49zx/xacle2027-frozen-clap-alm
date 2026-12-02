"""Write a submission CSV for a split (e.g. 'evaluation' after 19 Nov).

The 2027 submission format is not announced yet. This writes the columns wav,prediction (predictions
clipped to 0-10); adjust once https://xacle.org/2027/submission.html is published.

Usage: python scripts/predict.py --run outputs/baseline_random --fold official --split evaluation
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xacle.data import load_average  # noqa: E402
from xacle.features import FeatureStore  # noqa: E402
from xacle.model import build_head  # noqa: E402
from xacle.train import _tensors, attach_tokens, predict, resolve_device  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory under outputs/")
    ap.add_argument("--fold", default="official")
    ap.add_argument("--split", default="evaluation")
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-root", default=None, help="override the run's data_root (evaluation rehearsal)")
    ap.add_argument("--features-dir", default=None, help="override the run's features_dir (evaluation rehearsal)")
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg["data_root"] = args.data_root or cfg["data_root"]
    cfg["features_dir"] = args.features_dir or cfg["features_dir"]
    device = resolve_device(cfg["device"])
    store = FeatureStore(cfg["features_dir"], cfg["encoder"], (args.split,), tokens=cfg.get("tokens"),
                         pairs=cfg.get("pairs"))
    model = attach_tokens(build_head(cfg["head"], *store.dims).to(device), store, device)
    model.load_state_dict(torch.load(run_dir / f"{args.fold}.pt", map_location=device))

    df = load_average(cfg["data_root"], args.split)
    df["prediction"] = predict(model, *_tensors(store, df, device)).clip(0, 10)
    out = Path(args.out or run_dir / f"submission_{args.split}.csv")
    df[["wav", "prediction"]].to_csv(out, index=False)
    print(f"wrote {len(df)} rows to {out}")
