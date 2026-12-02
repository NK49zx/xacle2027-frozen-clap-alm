"""Write the Qwen2.5-Omni zero-shot score as a pair feature for G5 training: features/pair_<name>/<split>.npz.

Input: a G5 kernel output (columns split, wav, p_yes_1..3, mass_1..3, p_yes_mean; model scores only).
Feature: x = 2 * p_yes_mean - 1, a fixed map to [-1, 1] (the range of the cosine inputs); no statistic is fitted
on any split (audit L2). Every row of the split's metadata must have a score, so a missing pair fails loudly.

Usage:
  .venv/Scripts/python scripts/make_pair_features.py                      # train, validation, test (G5 run 2)
  .venv/Scripts/python scripts/make_pair_features.py --scores outputs/kaggle/g5_eval_out/g5_scores.csv \
      --splits evaluation [--data-root <dir with the evaluation metadata>]   # after 19 Nov
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xacle.checkpoint import atomic_savez  # noqa: E402
from xacle.data import load_average  # noqa: E402

COLUMN = "p_yes_mean"


def to_feature(p):
    return (2.0 * np.asarray(p, dtype=np.float64) - 1.0).astype(np.float32)


def main(scores, splits, data_root, features_dir, name, column=COLUMN):
    q = pd.read_csv(scores)
    if q.duplicated(["split", "wav"]).any() or q[column].isna().any():
        raise ValueError(f"{scores}: duplicated pairs or missing scores")
    for split in splits:
        meta = load_average(data_root, split)
        m = meta[["wav"]].merge(q[q.split == split][["wav", column]], on="wav", how="left")
        if len(m) != len(meta) or m[column].isna().any():
            raise ValueError(f"{split}: {int(m[column].isna().sum())} of {len(meta)} pairs have no score")
        x = to_feature(m[column])[:, None]
        path = Path(features_dir) / f"pair_{name}" / f"{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez(path, wav=m["wav"].to_numpy(str), x=x)
        print(f"{path}: {len(x)} rows, x in [{x.min():.3f}, {x.max():.3f}], mean {x.mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "outputs" / "kaggle" / "g5_out_run2" / "g5_scores.csv"))
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--data-root", default=str(ROOT / "data" / "XACLE_dataset"))
    ap.add_argument("--features-dir", default=str(ROOT / "features"))
    ap.add_argument("--name", default="qwen_g5")
    ap.add_argument("--column", default=COLUMN, help="score column (AuroLA-rerank output: p_yes)")
    a = ap.parse_args()
    main(a.scores, a.splits, a.data_root, a.features_dir, a.name, a.column)
