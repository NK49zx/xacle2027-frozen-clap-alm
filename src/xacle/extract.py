"""Resumable embedding extraction.

Each split is encoded in chunks of `chunk_batches` batches. Every finished chunk is written
atomically to features/<encoder>/_partial/<split>/. Chunk boundaries fall on batch boundaries,
so a resumed run feeds the encoder exactly the same batches as an uninterrupted one.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .checkpoint import atomic_savez, atomic_write_text


class SimulatedInterrupt(RuntimeError):
    """Raised by the test hook to imitate a power cut right after a chunk is written."""


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_split(enc, names, paths, texts, partial_dir, batch_size=12, chunk_batches=20,
                  resume=False, stop_after_chunk=None, label="split"):
    """Return (audio, text) embeddings for all rows, reusing finished chunks when resuming."""
    partial_dir = Path(partial_dir)
    meta = {"n": len(names), "batch_size": batch_size, "chunk_batches": chunk_batches,
            "names_head": list(map(str, names[:3])), "names_tail": list(map(str, names[-3:]))}
    meta_path = partial_dir / "meta.json"
    if meta_path.exists():
        if not resume:
            raise RuntimeError(f"{partial_dir} holds a partial extraction. Use --resume or --overwrite.")
        if json.loads(meta_path.read_text()) != meta:
            raise RuntimeError(f"{partial_dir} was made with different settings; refusing to resume.")
    else:
        atomic_write_text(meta_path, json.dumps(meta))

    rows = batch_size * chunk_batches
    n_chunks = -(-len(names) // rows)
    start = time.time()
    computed = 0
    for c in range(n_chunks):
        chunk_path = partial_dir / f"chunk_{c:05d}.npz"
        if chunk_path.exists():
            continue
        lo, hi = c * rows, min((c + 1) * rows, len(names))
        audio, text = [], []
        for i in range(lo, hi, batch_size):
            audio.append(enc.encode_audio(paths[i:min(i + batch_size, hi)]))
            text.append(enc.encode_text(texts[i:min(i + batch_size, hi)]))
        atomic_savez(chunk_path, audio=np.concatenate(audio), text=np.concatenate(text))
        computed += hi - lo
        rate = (time.time() - start) / computed
        _log(f"{label}: {hi}/{len(names)} ({rate:.3f} s/clip, ~{rate * (len(names) - hi) / 60:.1f} min left)")
        if stop_after_chunk == c:
            raise SimulatedInterrupt(f"simulated interrupt after chunk {c}")

    parts = [np.load(partial_dir / f"chunk_{c:05d}.npz") for c in range(n_chunks)]
    return np.concatenate([p["audio"] for p in parts]), np.concatenate([p["text"] for p in parts])


def clear_partial(partial_dir):
    shutil.rmtree(partial_dir, ignore_errors=True)
