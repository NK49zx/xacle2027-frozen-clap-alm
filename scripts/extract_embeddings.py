"""Encode every audio-text pair once and cache embeddings.

Progress is saved in chunks. After an interruption, run the same command with --resume;
finished splits are skipped and the current split continues from its last finished chunk.

Usage: python scripts/extract_embeddings.py --encoder m2d_clap [--splits train validation test] [--resume | --overwrite]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xacle import features  # noqa: E402
from xacle.data import SPLITS, load_average, wav_path  # noqa: E402
from xacle.encoders import get_encoder  # noqa: E402
from xacle.extract import _log as log  # noqa: E402
from xacle.extract import clear_partial, extract_split  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--data-root", default="data/XACLE_dataset")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), help="add 'evaluation' after 19 Nov")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--chunk-batches", type=int, default=20, help="batches per saved chunk")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per split (smoke tests)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted extraction")
    ap.add_argument("--overwrite", action="store_true", help="re-extract splits that already exist")
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    enc = None
    t0 = time.time()
    for split in args.splits:
        final = features.cache_path(args.features_dir, args.encoder, split)
        partial = final.parent / "_partial" / split
        if args.overwrite:
            clear_partial(partial)
        elif final.exists():
            log(f"{split}: {final} exists, skipped (use --overwrite to re-extract)")
            continue
        if enc is None:
            enc = get_encoder(args.encoder, device=args.device) if args.encoder != "random" else get_encoder("random")
        df = load_average(args.data_root, split)
        if args.limit:
            df = df.head(args.limit)
        audio, text = extract_split(
            enc, df["wav"].tolist(), [wav_path(args.data_root, split, w) for w in df["wav"]], df["text"].tolist(),
            partial, batch_size=args.batch_size, chunk_batches=args.chunk_batches, resume=args.resume, label=split)
        out = features.save(args.features_dir, args.encoder, split, df["wav"], audio, text)
        clear_partial(partial)
        log(f"{split}: saved {out}")
    log(f"total {time.time() - t0:.1f} s")
