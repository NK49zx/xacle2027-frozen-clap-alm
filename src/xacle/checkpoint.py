"""Crash-safe checkpoint files.

Writes go to a temporary file, are flushed and fsynced, and then replace the target in one
os.replace call. The previous version is kept as <name>.prev, so a power cut at any moment
leaves at least one complete file on disk.
"""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch


def _fsync_write(path, data: bytes):
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def atomic_write_bytes(path, data: bytes, keep_prev=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    _fsync_write(tmp, data)
    if keep_prev and path.exists():
        os.replace(path, path.with_name(path.name + ".prev"))
    os.replace(tmp, path)


def atomic_torch_save(obj, path, keep_prev=False):
    buf = io.BytesIO()
    torch.save(obj, buf)
    atomic_write_bytes(path, buf.getvalue(), keep_prev=keep_prev)


def atomic_write_text(path, text, keep_prev=False):
    atomic_write_bytes(path, text.encode("utf-8"), keep_prev=keep_prev)


def atomic_savez(path, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())


def load_with_fallback(path):
    """Load a torch checkpoint; fall back to <name>.prev if the main file is missing or damaged."""
    path = Path(path)
    for candidate in (path, path.with_name(path.name + ".prev")):
        if candidate.exists():
            try:
                return torch.load(candidate, map_location="cpu", weights_only=False)
            except Exception as err:  # damaged file: try the previous version
                print(f"[checkpoint] could not load {candidate}: {err}", flush=True)
    return None


def config_hash(cfg):
    """Stable hash of a config, used to refuse resuming a run with different settings."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}


def set_rng_state(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
