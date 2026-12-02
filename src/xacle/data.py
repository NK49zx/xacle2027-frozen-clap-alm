"""Load XACLE metadata into dataframes with standard column names.

Standard columns: wav, text, score, model_id, model_name (+ listener_id for per-listener files).
The dataset README is inconsistent about column names, so columns are matched by keyword.
"""
from pathlib import Path

import pandas as pd

SPLITS = ("train", "validation", "test")


# validation.csv uses Caption / REL / "listener id" instead of text / score / listener_id
ALIASES = {
    "wav": ("wav",),
    "text": ("text", "caption"),
    "score": ("score", "rel"),
    "listener_id": ("listener",),
    "model_id": ("model_id",),
    "model_name": ("model_name",),
}


def _find_col(df, name, required=True):
    for c in df.columns:
        lc = c.lower()
        # "rel" must match exactly; as a substring it would hit unrelated names
        if any(lc == a or (a != "rel" and a in lc) for a in ALIASES[name]):
            return c
    if required:
        raise KeyError(f"No column for '{name}' in {list(df.columns)}")
    return None


def _standardise(df, per_listener):
    cols = {_find_col(df, "wav"): "wav", _find_col(df, "text"): "text"}
    for key in ("score", "model_id", "model_name"):
        c = _find_col(df, key, required=False)
        if c is not None:
            cols[c] = key
    if per_listener:
        cols[_find_col(df, "listener_id")] = "listener_id"
    out = df.rename(columns=cols)[list(cols.values())]
    if "score" in out:
        out["score"] = out["score"].astype(float)
    return out.reset_index(drop=True)


def load_average(root, split):
    """One row per audio-text pair with the mean listener score."""
    meta = Path(root) / "meta_data"
    path = meta / f"{split}_average.csv"
    if not path.exists():  # evaluation set may ship as a single csv without scores
        path = meta / f"{split}.csv"
    df = _standardise(pd.read_csv(path), per_listener=False)
    df["split"] = split
    return df


def load_ratings(root, split):
    """One row per (pair, listener) rating."""
    df = _standardise(pd.read_csv(Path(root) / "meta_data" / f"{split}.csv"), per_listener=True)
    df["split"] = split
    return df


def wav_path(root, split, wav):
    return Path(root) / "wav" / split / wav
