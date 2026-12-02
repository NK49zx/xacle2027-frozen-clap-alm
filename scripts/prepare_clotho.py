"""Download Clotho v2.1 (pre-approved) and convert it to the XACLE audio format (P2.6, step E0).

Clotho: Zenodo record 4783391 (licence in the record; do not redistribute). The development and validation
parts are the default; the evaluation part is prepared on request for the FENSE Clotho-Eval clips (X7). Each clip is converted to 16 kHz mono and cut to its first 10 s, the length
our encoders use for XACLE clips (signal processing of existing audio: resampling and editing).

Output: data/clotho/wav/<split>/<n>.wav (numbered, since Clotho file names contain spaces and symbols)
and data/clotho/<split>.csv with columns wav, file_name, caption_1 ... caption_5.
Restartable: finished downloads (MD5 checked), extractions and conversions are skipped.

Usage: .venv/Scripts/python -u scripts/prepare_clotho.py [--keep-original]
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "clotho"
RECORD = "https://zenodo.org/records/4783391/files"
SPLITS = {
    "development": ("4.54 GB", {"clotho_audio_development.7z": "c8b05bc7acdb13895bb3c6a29608667e",
                                "clotho_captions_development.csv": "d4090b39ce9f2491908eebf4d5b09bae"}),
    "validation": ("1.26 GB", {"clotho_audio_validation.7z": "7dba730be08bada48bd15dc4e668df59",
                               "clotho_captions_validation.csv": "5879e023032b22a2c930aaa0528bead4"}),
    "evaluation": ("1.25 GB", {"clotho_audio_evaluation.7z": "4569624ccadf96223f19cb59fe4f849f",
                               "clotho_captions_evaluation.csv": "1b16b9e57cf7bdb7f13a13802aeb57e2"}),
}
SEVEN_ZIP = r"C:\Program Files\7-Zip\7z.exe"
SR, MAX_SEC = 16000, 10


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(name, want):
    path = OUT / "raw" / name
    if path.exists() and md5(path) == want:
        log(f"{name}: present, MD5 ok")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    log(f"{name}: downloading")
    start = time.time()
    with urllib.request.urlopen(f"{RECORD}/{name}?download=1", timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    if md5(tmp) != want:
        raise RuntimeError(f"{name}: MD5 mismatch after download")
    tmp.replace(path)
    log(f"{name}: {path.stat().st_size / 1e9:.2f} GB in {(time.time() - start) / 60:.1f} min, MD5 ok")
    return path


def convert(src, dst):
    wav, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = torch.from_numpy(wav.mean(axis=1))
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)
    x = x[:SR * MAX_SEC].clamp(-1.0, 1.0).numpy()
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    sf.write(str(tmp), x, SR, subtype="PCM_16")
    tmp.replace(dst)
    return sr, len(wav) / sr


def prepare(split, keep_original):
    _, files = SPLITS[split]
    paths = {n: download(n, h) for n, h in files.items()}
    caps = pd.read_csv(paths[f"clotho_captions_{split}.csv"])
    wav_dir = OUT / "wav" / split
    wav_dir.mkdir(parents=True, exist_ok=True)
    caps["wav"] = [f"{i:05d}.wav" for i in range(len(caps))]
    todo = [i for i, w in enumerate(caps["wav"]) if not (wav_dir / w).exists()]
    if todo:
        src_dir = OUT / "raw" / split
        if not (src_dir / caps["file_name"].iloc[0]).exists():
            log(f"{split}: extracting audio archive")
            shutil.rmtree(src_dir, ignore_errors=True)
            subprocess.run([SEVEN_ZIP, "x", "-y", f"-o{src_dir}", str(paths[f"clotho_audio_{split}.7z"])],
                           check=True, stdout=subprocess.DEVNULL)
        found = list(src_dir.rglob(caps["file_name"].iloc[0]))
        if len(found) != 1:
            raise RuntimeError(f"{split}: {caps['file_name'].iloc[0]} not found once in {src_dir}")
        src_dir = found[0].parent
        log(f"{split}: converting {len(todo)} clips to 16 kHz mono, first {MAX_SEC} s")
        rates, lengths = set(), []
        for k, i in enumerate(todo):
            sr, sec = convert(src_dir / caps["file_name"].iloc[i], wav_dir / caps["wav"].iloc[i])
            rates.add(sr)
            lengths.append(sec)
            if (k + 1) % 500 == 0:
                log(f"{split}: {k + 1}/{len(todo)}")
        log(f"{split}: source rates {sorted(rates)} Hz, length {np.min(lengths):.1f}-{np.max(lengths):.1f} s")
    cols = ["wav", "file_name"] + [f"caption_{k}" for k in range(1, 6)]
    caps[cols].to_csv(OUT / f"{split}.csv", index=False)
    if not keep_original:
        shutil.rmtree(OUT / "raw" / split, ignore_errors=True)
    log(f"{split}: {len(caps)} clips, {5 * len(caps)} captions -> {OUT / f'{split}.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["development", "validation"])
    ap.add_argument("--keep-original", action="store_true", help="keep the extracted 44.1 kHz files")
    args = ap.parse_args()
    for s in args.splits:
        prepare(s, args.keep_original)
    log("done")
    sys.exit(0)
