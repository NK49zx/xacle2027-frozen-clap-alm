"""G7 / X4: partial-match triplets from audio mixing (Clotho development clips), for the train.mix ordering loss.

For N clips i (Clotho development, seeded sample) with one of their five captions c_i, a partner clip j is drawn from
the same sample among the clips whose captions are least similar to i's (LAION-CLAP text cosine of the mean caption
embedding, lowest quarter of i's row). The mixed clip is x_i + g * x_j with i louder than j by an SNR drawn from
[SNR_LO, SNR_HI] dB (RMS), then rescaled to the RMS of x_i (so loudness does not tell the mix from the
original) and scaled down further only if its peak would exceed 0.99. A partner (and SNR) is redrawn, up to
TRIES times, when that peak limit would lower the level by more than 3 dB (impulsive partners with a low RMS get
a large gain); the draw with the least limiting is kept if none qualifies. Triplet: (c_i, i) > (c_i, mix) > (c_i, j).
Only these orderings are trained; there are no numeric score targets (rules.md, R3c: mixing allowed, X4).

Actions
  mix             write data/x4: meta_data/x4.csv (wav_file_name, text: o_k with c_i, m_k with c_i), wav/x4/{o,m}_k.wav
                  (16 kHz, 10 s), triplets.csv (orig, mix, unrel, pair_o, pair_m, pair_u) and mix_info.csv
  kaggle-prepare  build outputs/kaggle/x4 (private dataset xacle-x4: the 300 G4 validation pairs first as the
                  environment check, then the 3 N caption-audio pairs) and outputs/kaggle/x4_kernel (the G5 kernel with
                  an audio column for shared audio files and a longer time limit); no upload
  kaggle-launch   upload the dataset, push the kernel, poll every 10 min, download to outputs/kaggle/x4_out
  pairs           write features/pair_qwen_g5/x4.npz (x = 2 p_yes_mean - 1, same map as make_pair_features.py)
Encoder features: scripts/extract_embeddings.py --data-root data/x4 --splits x4 for each of the six encoders (queue p43).
Expected: N = 2000 -> 4,000 clips to extract (about 2 h CPU, 8 threads), 6,000 pairs on Kaggle (about 3.4 h GPU).
Clotho audio is uploaded only to a private Kaggle dataset (processing, not redistribution; check R8 after upload).
Usage: .venv/Scripts/python -u scripts/x4_prepare.py mix|kaggle-prepare|kaggle-launch|pairs [--n 2000]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CLOTHO = ROOT / "data" / "clotho"
X4 = ROOT / "data" / "x4"
K = ROOT / "outputs" / "kaggle"
SR, SEC = 16000, 10
SNR_LO, SNR_HI = 0.0, 6.0
SEED = 0
TRIES = 50
MIN_SCALE = 10 ** (-3 / 20)  # at most 3 dB of peak limiting
USER, DATASET, KERNEL = "your-kaggle-username", "xacle-x4", "xacle-x4-extract"
MAX_HOURS = 8.0


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR}")
    x = x.mean(1)[:SR * SEC]
    return np.pad(x, (0, SR * SEC - len(x)))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def mix(n):
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(CLOTHO / "development.csv")
    z = np.load(ROOT / "features" / "clotho_laion_clap" / "development.npz")
    if z["wav"].tolist() != meta.wav.tolist():
        raise ValueError("clotho_laion_clap/development rows differ from development.csv")
    audio = {w: load(CLOTHO / "wav" / "development" / w) for w in meta.wav}
    ok = np.array([rms(audio[w]) > 1e-3 for w in meta.wav])  # skip near-silent clips (no defined SNR)
    pick = np.sort(rng.choice(np.flatnonzero(ok), size=n, replace=False))
    sub = meta.iloc[pick].reset_index(drop=True)
    emb = z["text"][pick].astype(np.float64)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    mean = emb.mean(1)
    mean /= np.linalg.norm(mean, axis=-1, keepdims=True)
    cos = mean @ mean.T
    np.fill_diagonal(cos, np.inf)
    shutil.rmtree(X4, ignore_errors=True)
    (X4 / "wav" / "x4").mkdir(parents=True)
    (X4 / "meta_data").mkdir()
    rows, info = [], []
    for k in range(n):
        cand = np.flatnonzero(cos[k] <= np.quantile(cos[k][np.isfinite(cos[k])], 0.25))
        c = int(rng.integers(5))
        xi, best = audio[sub.wav[k]], None
        for _ in range(TRIES):
            j = int(rng.choice(cand))
            snr = float(rng.uniform(SNR_LO, SNR_HI))
            xj = audio[sub.wav[j]]
            m = xi + xj * rms(xi) / (rms(xj) * 10 ** (snr / 20))
            m *= rms(xi) / rms(m)
            peak = float(np.abs(m).max())
            scale = 0.99 / peak if peak > 0.99 else 1.0
            if best is None or scale > best[3]:
                best = (j, snr, m, scale)
            if scale >= MIN_SCALE:
                break
        j, snr, m, scale = best
        sf.write(X4 / "wav" / "x4" / f"o_{k:05d}.wav", xi, SR, subtype="PCM_16")
        sf.write(X4 / "wav" / "x4" / f"m_{k:05d}.wav", (m * scale).astype(np.float32), SR, subtype="PCM_16")
        cap = sub[f"caption_{c + 1}"][k]
        rows += [(f"o_{k:05d}.wav", cap), (f"m_{k:05d}.wav", cap)]
        info.append({"k": k, "clip_i": sub.wav[k], "clip_j": sub.wav[j], "partner": j, "caption_index": c + 1,
                     "caption": cap, "snr_db": snr, "caption_cos_ij": float(cos[k, j]), "peak_scale": scale})
    pd.DataFrame(rows, columns=["wav_file_name", "text"]).to_csv(X4 / "meta_data" / "x4.csv", index=False)
    inf = pd.DataFrame(info)
    inf.to_csv(X4 / "mix_info.csv", index=False)
    pd.DataFrame({"orig": [f"o_{k:05d}.wav" for k in range(n)], "mix": [f"m_{k:05d}.wav" for k in range(n)],
                  "unrel": [f"o_{j:05d}.wav" for j in inf.partner],
                  "pair_o": [f"o_{k:05d}" for k in range(n)], "pair_m": [f"m_{k:05d}" for k in range(n)],
                  "pair_u": [f"u_{k:05d}" for k in range(n)]}).to_csv(X4 / "triplets.csv", index=False)
    log(f"data/x4: {n} triplets, {2 * n} wav; SNR {inf.snr_db.min():.1f}-{inf.snr_db.max():.1f} dB; partner caption "
        f"cosine median {inf.caption_cos_ij.median():.3f}; {int((inf.peak_scale < 1).sum())} mixes peak-limited "
        f"(median scale {inf.peak_scale[inf.peak_scale < 1].median():.2f}, min {inf.peak_scale.min():.2f})")


def pairs_table():
    """The 3 N caption-audio pairs scored by Qwen: key (wav column), caption, audio file."""
    tr = pd.read_csv(X4 / "triplets.csv")
    cap = pd.read_csv(X4 / "meta_data" / "x4.csv").set_index("wav_file_name")["text"]
    out = []
    for col, aud in (("pair_o", "orig"), ("pair_m", "mix"), ("pair_u", "unrel")):
        out.append(pd.DataFrame({"split": "x4", "wav": tr[col], "caption": cap.loc[tr["orig"]].values,
                                 "audio": "x4/" + tr[aud]}))
    return pd.concat(out, ignore_index=True)


def kaggle(*args, cwd=None):
    import os
    os.makedirs("D:\\tmp", exist_ok=True)
    env = dict(os.environ, TEMP="D:\\tmp", TMP="D:\\tmp")
    r = subprocess.run([str(ROOT / ".venv" / "Scripts" / "kaggle"), *args], cwd=cwd, env=env, capture_output=True,
                       text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def kaggle_prepare():
    from kaggle_l4_prepare import MODEL, sample_pairs
    from xacle.data import wav_path
    g4 = sample_pairs().rename(columns={"text": "caption"}).assign(split="validation")
    g4["audio"] = "validation/" + g4.wav
    df = pd.concat([g4[["split", "wav", "caption", "audio"]], pairs_table()], ignore_index=True)
    assert not df.duplicated(["split", "wav"]).any() and df.caption.notna().all()
    ds = K / "x4"
    shutil.rmtree(ds, ignore_errors=True)
    (ds / "wav" / "validation").mkdir(parents=True)
    (ds / "wav" / "x4").mkdir(parents=True)
    for w in g4.wav:
        shutil.copy2(wav_path(ROOT / "data" / "XACLE_dataset", "validation", w), ds / "wav" / "validation" / w)
    for f in (X4 / "wav" / "x4").glob("*.wav"):
        shutil.copy2(f, ds / "wav" / "x4" / f.name)
    missing = [a for a in df.audio if not (ds / "wav" / a).exists()]
    assert not missing, missing[:5]
    df.to_csv(ds / "pairs_all.csv", index=False)
    shutil.copy2(K / "l4_out" / "l4_val300_scores.csv", ds / "g4_scores.csv")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "unknown"}]}, indent=2))
    # kernel: the G5 script with two changes only (scoring unchanged): audio path from the 'audio' column, so the
    # unrelated pairs reuse the original clips; time limit MAX_HOURS
    src = (ROOT / "scripts" / "kaggle" / "g5_extract.py").read_text(encoding="utf-8")
    for a, b in (("MAX_HOURS = 4.0", f"MAX_HOURS = {MAX_HOURS}"),
                 ('wavs = [load_wav(os.path.join(root, "wav", s, w)) for s, w in zip(chunk.split, chunk.wav)]',
                  'wavs = [load_wav(os.path.join(root, "wav", a)) for a in chunk.audio]')):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    kn = K / "x4_kernel"
    kn.mkdir(parents=True, exist_ok=True)
    (kn / "x4_extract.py").write_text(src, encoding="utf-8")
    (kn / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/{KERNEL}", "title": KERNEL, "code_file": "x4_extract.py", "language": "python",
         "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
         "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{USER}/{DATASET}"], "model_sources": [MODEL],
         "competition_sources": [], "kernel_sources": []}, indent=2))
    size = sum(f.stat().st_size for f in ds.rglob("*") if f.is_file()) / 1e9
    log(f"dataset {ds}: {len(df)} pairs ({len(g4)} G4 check + {len(df) - len(g4)} x4), {size:.2f} GB; kernel {kn}; "
        f"about {len(df) * 1.95 / 3600:.1f} h GPU")


def kaggle_launch():
    rc, out = kaggle("datasets", "files", f"{USER}/{DATASET}")
    if rc == 0 and "pairs_all.csv" in out:  # uploaded by an earlier launch; not uploaded again
        log(f"dataset {USER}/{DATASET} exists; upload skipped")
    else:
        rc, out = kaggle("datasets", "create", "-p", ".", "--dir-mode", "zip", cwd=K / "x4")
        log(f"dataset create: {out.splitlines()[-1] if out else rc}")
        if rc != 0:
            sys.exit("dataset upload failed")
    while True:
        rc, out = kaggle("datasets", "files", f"{USER}/{DATASET}")
        if rc == 0 and "pairs_all.csv" in out:
            log("dataset ready")
            break
        log("dataset not ready")
        time.sleep(60)
    rc, out = kaggle("kernels", "push", "-p", ".", cwd=K / "x4_kernel")
    log(out)
    if rc != 0:
        sys.exit("kernel push failed")
    while True:
        time.sleep(600)
        rc, out = kaggle("kernels", "status", f"{USER}/{KERNEL}")
        log(out.splitlines()[-1] if out else f"status rc {rc}")
        if any(s in out.lower() for s in ("complete", "error", "cancel")):
            break
    dst = K / "x4_out"
    dst.mkdir(exist_ok=True)
    rc, out = kaggle("kernels", "output", f"{USER}/{KERNEL}", "-p", str(dst))
    if rc != 0:
        sys.exit(f"download failed: {out}")
    info = json.loads((dst / "run_info.json").read_text())
    log(f"output in {dst}: {info['pairs_done']} of {info['pairs_total']} pairs, complete {info['complete']}, "
        f"mass_min {info['mass_min']:.3f}")


def pairs(scores, name="qwen_g5", column=None):
    from make_pair_features import COLUMN, to_feature
    from xacle.checkpoint import atomic_savez
    column = column or COLUMN
    q = pd.read_csv(scores)
    q = q[q.split == "x4"]
    want = pairs_table()
    m = want[["wav"]].merge(q[["wav", column]], on="wav", how="left")
    if q.wav.duplicated().any() or m[column].isna().any():
        raise ValueError(f"{int(m[column].isna().sum())} of {len(want)} x4 pairs have no score (or duplicates)")
    x = to_feature(m[column])[:, None]
    path = ROOT / "features" / f"pair_{name}" / "x4.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(path, wav=m.wav.to_numpy(str), x=x)
    tr = pd.read_csv(X4 / "triplets.csv")
    s = dict(zip(m.wav, x[:, 0]))
    so, sm, su = (np.array([s[k] for k in tr[c]]) for c in ("pair_o", "pair_m", "pair_u"))
    log(f"{path}: {len(x)} rows; mean x orig {so.mean():.3f}, mix {sm.mean():.3f}, unrelated {su.mean():.3f}; "
        f"order orig > mix holds for {np.mean(so > sm):.1%}, mix > unrelated for {np.mean(sm > su):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["mix", "kaggle-prepare", "kaggle-launch", "pairs"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--scores", default=str(K / "x4_out" / "g5_scores.csv"))
    a = ap.parse_args()
    {"mix": lambda: mix(a.n), "kaggle-prepare": kaggle_prepare, "kaggle-launch": kaggle_launch,
     "pairs": lambda: pairs(a.scores)}[a.action]()
