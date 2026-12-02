"""Embedding cache: features/<encoder>/<split>.npz with arrays wav, audio, text."""
from pathlib import Path

import numpy as np

from .checkpoint import atomic_savez


def cache_path(features_dir, encoder, split):
    return Path(features_dir) / encoder / f"{split}.npz"


def save(features_dir, encoder, split, wav, audio, text):
    path = cache_path(features_dir, encoder, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    # token caches are stored as float16 to fit in memory; pooled caches stay float32
    keep = lambda x: x if x.dtype == np.float16 else x.astype(np.float32)  # noqa: E731
    atomic_savez(path, wav=np.asarray(wav, dtype=str), audio=keep(audio), text=keep(text))
    return path


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class FeatureStore:
    """Looks up cached embeddings for any dataframe row by (split, wav). tokens: optional TokenBank.

    encoder may join several caches with "+", e.g. "m2d_clap+finelap" (P2.7). Each encoder's audio and
    text parts are then L2-normalised separately and concatenated, so every encoder carries equal weight;
    a head with normalize=true then rescales the joined vector to unit length, as for a single encoder.
    A single encoder's cache is returned unchanged.
    """

    def __init__(self, features_dir, encoder, splits, tokens=None, pairs=None):
        self.tokens = TokenBank(features_dir, tokens, splits) if tokens else None
        if tokens and pairs:
            raise ValueError("pair features are supported for pooled-embedding heads only")
        self.pairs = PairBank(features_dir, pairs, splits) if pairs else None
        self.audio, self.text, self.index = {}, {}, {}
        names = encoder.split("+")
        for split in splits:
            zs = [np.load(cache_path(features_dir, name, split)) for name in names]
            wav = zs[0]["wav"].tolist()
            self.index[split] = {w: i for i, w in enumerate(wav)}
            if len(zs) == 1:
                self.audio[split], self.text[split] = zs[0]["audio"], zs[0]["text"]
                continue
            parts_a, parts_t = [], []
            for name, z in zip(names, zs):
                pos = {w: i for i, w in enumerate(z["wav"].tolist())}
                if len(pos) != len(wav) or any(w not in pos for w in wav):
                    raise ValueError(f"{name}/{split}: rows differ from {names[0]}/{split}")
                order = [pos[w] for w in wav]
                parts_a.append(_unit(z["audio"][order].astype(np.float32)))
                parts_t.append(_unit(z["text"][order].astype(np.float32)))
            self.audio[split], self.text[split] = np.concatenate(parts_a, 1), np.concatenate(parts_t, 1)

    @property
    def dims(self):
        split = next(iter(self.audio))
        return self.audio[split].shape[1], self.text[split].shape[1]

    def lookup(self, df):
        a, t = [], []
        for split, wav in zip(df["split"], df["wav"]):
            i = self.index[split][wav]
            a.append(self.audio[split][i])
            t.append(self.text[split][i])
        return np.stack(a), np.stack(t)


class MixBank:
    """X4 (G7) triplets from audio mixing: a caption with its own clip, with that clip mixed with another clip,
    and with the other clip alone.

    Reads the triplet table from scripts/x4_prepare.py (columns orig, mix, unrel: rows of the 'x4' feature split;
    pair_o, pair_m, pair_u: rows of the 'x4' pair-feature split) and builds the inputs in the same joined form as
    FeatureStore. The caption embedding is that of the orig row. With pairs, the pair features (e.g. the Qwen
    score of each of the three caption-audio pairs) are looked up too.
    """

    def __init__(self, features_dir, encoder, triplets, pairs=None):
        import pandas as pd
        tr = pd.read_csv(triplets)
        store = FeatureStore(features_dir, encoder, ("x4",), pairs=pairs)
        rows = lambda col: pd.DataFrame({"split": "x4", "wav": tr[col]})  # noqa: E731
        a_o, self.text = store.lookup(rows("orig"))
        self.audio = (a_o, store.lookup(rows("mix"))[0], store.lookup(rows("unrel"))[0])
        self.pairs = None
        if pairs:
            self.pairs = tuple(store.pairs.lookup(rows(c)) for c in ("pair_o", "pair_m", "pair_u"))

    def __len__(self):
        return len(self.text)


class PairBank:
    """Pair-level scalar inputs (G5), e.g. a large audio-language model's zero-shot match score.

    Reads features/pair_<name>/<split>.npz with arrays wav (n,) and x (n, k) for each name and joins them
    column-wise. The values are stored already transformed by a fixed map (no statistics fitted on any split).
    """

    def __init__(self, features_dir, names, splits):
        self.names, self.x, self.index = list(names), {}, {}
        for split in splits:
            zs = [np.load(Path(features_dir) / f"pair_{n}" / f"{split}.npz") for n in self.names]
            wav = zs[0]["wav"].tolist()
            parts = []
            for n, z in zip(self.names, zs):
                pos = {w: i for i, w in enumerate(z["wav"].tolist())}
                if len(pos) != len(wav) or any(w not in pos for w in wav):
                    raise ValueError(f"pair_{n}/{split}: rows differ from pair_{self.names[0]}/{split}")
                x = z["x"].astype(np.float32).reshape(len(pos), -1)
                if not np.isfinite(x).all():
                    raise ValueError(f"pair_{n}/{split}: non-finite values")
                parts.append(x[[pos[w] for w in wav]])
            self.x[split] = np.concatenate(parts, 1)
            self.index[split] = {w: i for i, w in enumerate(wav)}

    @property
    def dim(self):
        return next(iter(self.x.values())).shape[1]

    def lookup(self, df):
        return np.stack([self.x[s][self.index[s][w]] for s, w in zip(df["split"], df["wav"])])


class TokenBank:
    """Token sequences for the P2.5 heads, from features/<encoder>/<split>.npz (float16).

    audio (n, 1+T, d): pooled CLAP embedding, then T audio frames (M2D patches averaged over frequency).
    text (n, 1+L, d): pooled CLAP embedding, then L caption tokens; padding positions are exactly zero.
    Each caption has three clips, so text sequences are kept once per distinct caption (matched on the
    pooled row). All splits share one bank; ids(df) gives each row's (audio row, caption row).
    """

    def __init__(self, features_dir, encoder, splits):
        files = {s: np.load(cache_path(features_dir, encoder, s)) for s in splits}
        wavs = {s: z["wav"].tolist() for s, z in files.items()}
        n = sum(len(w) for w in wavs.values())
        shape = files[splits[0]]["audio"].shape[1:]
        self.audio = np.empty((n,) + shape, dtype=np.float16)
        texts, keys, self.index = [], {}, {}
        lo = 0
        for s in splits:
            self.audio[lo:lo + len(wavs[s])] = files[s]["audio"]
            tx = files[s]["text"]
            for i, w in enumerate(wavs[s]):
                k = tx[i, 0].tobytes()
                if k not in keys:
                    keys[k] = len(texts)
                    texts.append(tx[i])
                self.index[(s, w)] = (lo + i, keys[k])
            lo += len(wavs[s])
            del tx
        self.text = np.stack(texts)
        self.mask = np.abs(self.text[:, 1:]).astype(np.float32).sum(-1) > 0

    def ids(self, df):
        return np.array([self.index[(s, w)] for s, w in zip(df["split"], df["wav"])], dtype=np.int64)

    def tensors(self, device):
        import torch
        return (torch.from_numpy(self.audio).to(device), torch.from_numpy(self.text).to(device),
                torch.from_numpy(self.mask).to(device))


class ClothoBank:
    """Clotho clip-caption pairs for the P2.6 contrastive loss: one audio row and five caption rows per clip.

    Reads features/clotho_<encoder>/<split>.npz from scripts/extract_clotho.py (audio (n, d), text (n, 5, d)).
    A joined encoder ("a+b") is built as in FeatureStore: each part L2-normalised, then concatenated, so the
    head sees Clotho pairs in the same form as XACLE pairs. A single encoder's cache is used unchanged.
    """

    def __init__(self, features_dir, encoder, splits=("development", "validation")):
        names = encoder.split("+")
        audio, text = [], []
        for split in splits:
            zs = [np.load(Path(features_dir) / f"clotho_{name}" / f"{split}.npz") for name in names]
            wav = zs[0]["wav"].tolist()
            for name, z in zip(names[1:], zs[1:]):
                if z["wav"].tolist() != wav:
                    raise ValueError(f"clotho_{name}/{split}: rows differ from clotho_{names[0]}/{split}")
            if len(zs) == 1:
                audio.append(zs[0]["audio"].astype(np.float32))
                text.append(zs[0]["text"].astype(np.float32))
                continue
            unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)  # noqa: E731
            audio.append(np.concatenate([unit(z["audio"].astype(np.float32)) for z in zs], -1))
            text.append(np.concatenate([unit(z["text"].astype(np.float32)) for z in zs], -1))
        self.audio, self.text = np.concatenate(audio), np.concatenate(text)


class FenseBank:
    """FENSE Clotho-Eval human caption preferences for the X7 loss.

    Reads the pairs csv from scripts/prepare_fense.py and features/fense_<encoder>/clotho_eval.npz from
    scripts/extract_fense.py (wav (n,), audio (n, d), texts (m,), text (m, d)). A joined encoder is built as in
    ClothoBank. Keeps pairs whose vote count n_a - n_b is at least min_votes in absolute value; label is +1
    when caption a was preferred and -1 when caption b was. types limits the pair types (HC, HI, HM, MM).
    """

    def __init__(self, features_dir, encoder, pairs_csv, min_votes=2, types=None):
        import pandas as pd

        names = encoder.split("+")
        zs = [np.load(Path(features_dir) / f"fense_{name}" / "clotho_eval.npz") for name in names]
        wav, texts = zs[0]["wav"].tolist(), zs[0]["texts"].tolist()
        for name, z in zip(names[1:], zs[1:]):
            if z["wav"].tolist() != wav or z["texts"].tolist() != texts:
                raise ValueError(f"fense_{name}: rows differ from fense_{names[0]}")
        if len(zs) == 1:
            self.audio, self.text = zs[0]["audio"].astype(np.float32), zs[0]["text"].astype(np.float32)
        else:
            unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)  # noqa: E731
            self.audio = np.concatenate([unit(z["audio"].astype(np.float32)) for z in zs], -1)
            self.text = np.concatenate([unit(z["text"].astype(np.float32)) for z in zs], -1)
        pairs = pd.read_csv(pairs_csv)
        pairs = pairs[pairs["votes"].abs() >= min_votes]
        if types is not None:
            pairs = pairs[pairs["type"].isin(types)]
        if pairs.empty:
            raise ValueError("no FENSE pairs left after filtering")
        clip, tid = {w: i for i, w in enumerate(wav)}, {t: i for i, t in enumerate(texts)}
        self.clip = pairs["wav"].map(clip).to_numpy(np.int64)
        self.text_a = pairs["caption_a"].map(tid).to_numpy(np.int64)
        self.text_b = pairs["caption_b"].map(tid).to_numpy(np.int64)
        self.label = np.sign(pairs["votes"].to_numpy()).astype(np.float32)
