"""G5 on Kaggle: Qwen2.5-Omni-7B "Yes" probability for every development pair (train, validation, test).

Same score as the G4 check (scripts/kaggle/l4_zeroshot.py): p(Yes) / (p(Yes) + p(No)) at the answer position, three
question wordings and their mean, thinker only, fp16, model from Kaggle Models (no internet). Changes for speed:
pairs are scored in batches (left padding) and only the last position's logits are computed.

Checks before the full run: the first 300 pairs are the G4 validation pairs; their batched scores must equal the G4
scores (outputs of l4_zeroshot.py, shipped in the dataset as g4_scores.csv) within TOL, otherwise the run stops.
Resumable: pairs already in done.csv (a previous run's output added to the dataset) are skipped. The run stops
cleanly after MAX_HOURS so a partial output is always written.
Output in /kaggle/working: g5_scores.csv (split, wav, p_yes_1..3, mass_1..3, p_yes_mean) and run_info.json.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import transformers
from transformers import Qwen2_5OmniProcessor

BATCH = 4          # pairs per forward pass (x3 wordings)
MAX_HOURS = 4.0    # stop and save before the weekly quota runs out (startup also counts)
TOL = 0.02         # largest allowed |batched - G4| on the check pairs
DROP_VISUAL = True  # since 2026-11-11 (evaluation run); the G5 training-set and X4 runs kept the unused vision tower
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")
PROMPTS = [
    'Does this audio contain the sound events described by the text: "{c}"? Answer yes or no.',
    'Is the following an accurate description of this audio? Description: "{c}". Answer yes or no.',
    'Listen to the audio. Does it match the caption "{c}"? Answer yes or no.',
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(name)
    return hits[0] if hits else None


def model_dir():
    hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
            if "omni" in p.lower()]
    return hits[0] if hits else "Qwen/Qwen2.5-Omni-7B"


def answer_ids(tok, words):
    ids = sorted({e[0] for w in words if len(e := tok.encode(w, add_special_tokens=False)) == 1})
    if not ids:
        raise ValueError(f"no single-token form of {words}")
    return ids


def load_wav(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz, expected 16000")
    return wav


def load_model(path):
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    n = torch.cuda.device_count()
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        path, dtype=torch.float16, device_map="auto", max_memory={i: "14GiB" for i in range(n)})
    places = sorted({str(v) for v in (getattr(model, "hf_device_map", {}) or {}).values()})
    if any(p in ("cpu", "disk") for p in places):
        raise SystemExit(f"model not fully on the GPUs ({places}); stopping")
    log(f"device map {places}")
    dev = next(model.parameters()).device  # taken before the drop, as in the runs that kept the vision tower
    if DROP_VISUAL:
        # The vision tower runs only for image or video inputs (pixel_values / pixel_values_videos); our inputs are
        # audio and text, so it never computes anything. Dropped after loading, so the placement of every other
        # layer is the one used for the G5 training-set scores.
        if not hasattr(model, "visual"):
            raise SystemExit("thinker has no attribute 'visual'; stopping")
        n_vis = sum(p.numel() for p in model.visual.parameters())
        del model.visual
        torch.cuda.empty_cache()
        log(f"vision tower dropped ({n_vis:,} parameters); {sum(p.numel() for p in model.parameters()):,} remain")
    return model.eval(), dev


def score_batch(model, proc, dev, yes, no, wavs, caps):
    texts, audios = [], []
    for w, c in zip(wavs, caps):
        for p in PROMPTS:
            conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "audio", "audio": "clip.wav"},
                                                 {"type": "text", "text": p.format(c=c)}]}]
            texts.append(proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False))
            audios.append(w)
    inputs = proc(text=texts, audio=audios, return_tensors="pt", padding=True).to(dev)
    inputs = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in inputs.items()}
    with torch.no_grad():
        try:
            logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
        except TypeError:
            logits = model(**inputs).logits[:, -1].float()
    p = torch.softmax(logits, -1)
    py, pn = p[:, yes].sum(1), p[:, no].sum(1)
    return (py / (py + pn)).view(-1, 3).cpu().numpy(), (py + pn).view(-1, 3).cpu().numpy()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("no GPU in this session; stopping")
    log(f"transformers {transformers.__version__}, torch {torch.__version__}, "
        f"GPUs {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
    pairs_csv = find("pairs_all.csv")
    root = os.path.dirname(pairs_csv)
    df = pd.read_csv(pairs_csv)                    # split, wav, caption; G4 check pairs first
    g4_csv = find("g4_scores.csv")                # optional: scores of an earlier unbatched run of the first pairs
    g4 = pd.read_csv(g4_csv) if g4_csv else None
    done_csv = find("done.csv")
    done = pd.read_csv(done_csv) if done_csv else pd.DataFrame(columns=["split", "wav"])
    key = set(zip(done.split, done.wav))
    todo = df[[(s, w) not in key for s, w in zip(df.split, df.wav)]].reset_index(drop=True)
    log(f"{len(df)} pairs, {len(done)} already done, {len(todo)} to score; batch {BATCH} pairs")

    path = model_dir()
    proc = Qwen2_5OmniProcessor.from_pretrained(path)
    proc.tokenizer.padding_side = "left"           # last position = answer position for every row
    yes = answer_ids(proc.tokenizer, ["Yes", "yes", "YES"])
    no = answer_ids(proc.tokenizer, ["No", "no", "NO"])
    t0 = time.time()
    model, dev = load_model(path)
    log(f"model loaded in {time.time() - t0:.0f} s; answer ids yes {yes}, no {no}")

    rows, t1, checked = [], time.time(), done_csv is not None or g4 is None
    out_csv = os.path.join(OUT, "g5_scores.csv")

    def save():
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(out_csv, index=False)

    for b in range(0, len(todo), BATCH):
        chunk = todo.iloc[b:b + BATCH]
        if "audio" in chunk.columns:  # x4 pairs: the pair key is not the file name (unrelated pairs reuse clips)
            wavs = [load_wav(os.path.join(root, "wav", a)) for a in chunk.audio]
        else:
            wavs = [load_wav(os.path.join(root, "wav", s, w)) for s, w in zip(chunk.split, chunk.wav)]
        py, mass = score_batch(model, proc, dev, yes, no, wavs, list(chunk.caption))
        if not np.isfinite(py).all():
            raise RuntimeError(f"non-finite score in batch at {b}; stopping")
        for (_, r), s, m in zip(chunk.iterrows(), py, mass):
            rows.append({"split": r.split, "wav": r.wav, **{f"p_yes_{k + 1}": float(s[k]) for k in range(3)},
                         **{f"mass_{k + 1}": float(m[k]) for k in range(3)}, "p_yes_mean": float(s.mean())})
        n = len(rows)
        if not checked and n >= len(g4):
            got = pd.DataFrame(rows).merge(g4, on="wav", suffixes=("", "_g4"))
            diff = max(float((got[f"p_yes_{k}"] - got[f"p_yes_{k}_g4"]).abs().max()) for k in range(1, 4))
            log(f"check against G4 on {len(got)} pairs: max |diff| {diff:.4f} (tolerance {TOL})")
            if len(got) != len(g4) or diff > TOL:
                save()
                raise SystemExit("batched scores differ from G4; stopping")
            checked = True
        el = time.time() - t1
        if b == 0 or n % 200 < BATCH:
            log(f"{n}/{len(todo)}: {el / n:.2f} s/pair, about {el / n * (len(todo) - n) / 60:.0f} min left")
            save()
        if el > MAX_HOURS * 3600:
            log(f"time limit {MAX_HOURS} h reached after {n} pairs; saving and stopping")
            break

    save()
    out = pd.read_csv(out_csv)
    info = {"model": path, "dtype": "float16", "transformers": transformers.__version__, "batch": BATCH,
            "pairs_done": len(out), "pairs_total": len(df), "complete": len(out) == len(df), "prompts": PROMPTS,
            "yes_ids": yes, "no_ids": no, "sec_per_pair": (time.time() - t1) / max(len(rows), 1),
            "mass_min": float(out[[f"mass_{k}" for k in range(1, 4)]].min().min())}
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"done: {info}")
