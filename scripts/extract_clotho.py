"""Cache Clotho embeddings for one encoder (P2.6, step E0): one audio row per clip, five caption rows.

Reads data/clotho/<split>.csv and wav/ from scripts/prepare_clotho.py. Writes
features/clotho_<encoder>/<split>.npz with wav (n,), audio (n, d) and text (n, 5, d).
Resumable in chunks like extract_embeddings.py: re-run the same command after an interruption.

Usage: .venv/Scripts/python -u scripts/extract_clotho.py --encoder m2d_clap [--splits development validation]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xacle.checkpoint import atomic_savez  # noqa: E402
from xacle.encoders import get_encoder  # noqa: E402
from xacle.extract import _log as log  # noqa: E402
from xacle.extract import clear_partial, extract_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TextOnly:
    """Skips audio, so captions 2-5 reuse the resumable chunk loop without re-encoding the clips."""

    def __init__(self, enc):
        self.enc = enc

    def encode_audio(self, paths):
        return np.zeros((len(paths), 0), dtype=np.float32)

    def encode_text(self, texts):
        return self.enc.encode_text(texts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--splits", nargs="+", default=["development", "validation"])
    ap.add_argument("--data-root", default=str(ROOT / "data" / "clotho"))
    ap.add_argument("--features-dir", default=str(ROOT / "features"))
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="first N clips (smoke tests)")
    args = ap.parse_args()

    name = f"clotho_{args.encoder}"
    enc = None
    t0 = time.time()
    for split in args.splits:
        final = Path(args.features_dir) / name / f"{split}.npz"
        if final.exists():
            log(f"{split}: {final} exists, skipped")
            continue
        enc = enc or (get_encoder(args.encoder) if args.encoder == "random" else get_encoder(args.encoder, device="cpu"))
        df = pd.read_csv(Path(args.data_root) / f"{split}.csv")
        if args.limit:
            df = df.head(args.limit)
        names = df["wav"].tolist()
        paths = [Path(args.data_root) / "wav" / split / w for w in names]
        audio, texts = None, []
        for k in range(1, 6):
            partial = final.parent / "_partial" / f"{split}_c{k}"
            a, t = extract_split(enc if k == 1 else TextOnly(enc), names, paths, df[f"caption_{k}"].tolist(),
                                 partial, batch_size=args.batch_size, resume=True, label=f"{split} caption {k}")
            audio = a if k == 1 else audio
            texts.append(t)
        final.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez(final, wav=np.asarray(names, dtype=str), audio=audio.astype(np.float32),
                     text=np.stack(texts, 1).astype(np.float32))
        for k in range(1, 6):
            clear_partial(final.parent / "_partial" / f"{split}_c{k}")
        log(f"{split}: saved {final} audio {audio.shape} text {np.stack(texts, 1).shape}")
    log(f"total {time.time() - t0:.1f} s")
