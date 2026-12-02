"""AuroLA-rerank p(Yes) for audio-caption pairs on Kaggle (candidate A2, docs/literature_probe_2026-11-11.md).

Follows the authors' demo (github.com/Jazzcharles/AuroLA, demo/demo_rerank.py and the Hugging Face model card): the
same message (instruction, "Query:", audio, retrieval instruction, "Candidate:", caption), the model's own chat
template, and softmax over the "Yes" and "No" tokens at the first generated position. The generation config is empty,
so these are the raw last-position logits. Differences from the demo: fp16 instead of bf16 (T4 GPUs), audio passed as
16 kHz arrays (the demo's qwen_omni_utils loads the same files at 16 kHz), pairs in batches with left padding.

The model is downloaded from Hugging Face (internet on); MODEL_ID and LIMIT are set by scripts/kaggle_aurola.py,
LIMIT and REVISION (pinned commit) by scripts/kaggle_aurola_eval.py.
Input: pairs_all.csv (split, wav, caption[, audio]) and wav/<split>/<wav> (or wav/<audio>) of an attached dataset.
Output in /kaggle/working: aurola_scores.csv (split, wav, p_yes, mass) and run_info.json.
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

MODEL_ID = "Jazzcharles/AuroLA-rerank-3B"
REVISION = None    # Hugging Face commit; None = main (development runs). Set by scripts/kaggle_aurola_eval.py
LIMIT = 300        # first LIMIT pairs (the 300 G4 validation check pairs come first); 0 = all
BATCH = 4
MAX_HOURS = 8.0
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
INSTRUCTION = ("I will provide you with a query and a candidate. Please evaluate whether the candidate matches the "
               "query. If it does, respond with 'Yes'; if it doesn't, respond with 'No'.")
RETRIEVAL = "Find a caption describing the sound events in the given audio."


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(name)
    return hits[0] if hits else None


def message(caption):
    return [{"role": "user", "content": [
        {"type": "text", "text": INSTRUCTION},
        {"type": "text", "text": "Query:"},
        {"type": "audio", "audio": "clip.wav"},
        {"type": "text", "text": RETRIEVAL},
        {"type": "text", "text": "Candidate:"},
        {"type": "text", "text": caption},
    ]}]


def load_wav(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz, expected 16000")
    return wav


if __name__ == "__main__":
    from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    if not torch.cuda.is_available():
        raise SystemExit("no GPU in this session; stopping")
    log(f"{MODEL_ID} @ {REVISION or 'main'}; transformers {transformers.__version__}, torch {torch.__version__}, "
        f"GPUs {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
    pairs_csv = find("pairs_all.csv")
    root = os.path.dirname(pairs_csv)
    df = pd.read_csv(pairs_csv)
    todo = df.head(LIMIT).reset_index(drop=True) if LIMIT else df
    log(f"{len(df)} pairs in the dataset, {len(todo)} to score")

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, use_fast=False)
    proc.tokenizer.padding_side = "left"           # last position = answer position for every row
    n = torch.cuda.device_count()
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float16, device_map="auto", max_memory={i: "14GiB" for i in range(n)}).eval()
    places = sorted({str(v) for v in (getattr(model, "hf_device_map", {}) or {}).values()})
    if any(p in ("cpu", "disk") for p in places):
        raise SystemExit(f"model not fully on the GPUs ({places}); stopping")
    dev = next(model.parameters()).device
    yes = proc.tokenizer("Yes", add_special_tokens=False).input_ids[0]
    no = proc.tokenizer("No", add_special_tokens=False).input_ids[0]
    log(f"loaded in {time.time() - t0:.0f} s; device map {places}; yes id {yes}, no id {no}")
    log("prompt example:\n" + proc.apply_chat_template(message(todo.caption[0]), tokenize=False,
                                                       add_generation_prompt=True))

    rows, t1 = [], time.time()
    out_csv = os.path.join(OUT, "aurola_scores.csv")
    for b in range(0, len(todo), BATCH):
        chunk = todo.iloc[b:b + BATCH]
        texts = [proc.apply_chat_template(message(c), tokenize=False, add_generation_prompt=True)
                 for c in chunk.caption]
        if "audio" in chunk.columns:  # X4 dataset: the pair key is not the file name (unrelated pairs reuse clips)
            audios = [load_wav(os.path.join(root, "wav", a)) for a in chunk.audio]
        else:
            audios = [load_wav(os.path.join(root, "wav", s, w)) for s, w in zip(chunk.split, chunk.wav)]
        inputs = proc(text=texts, audio=audios, return_tensors="pt", padding=True).to(dev)
        inputs = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            try:
                logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
            except TypeError:
                logits = model(**inputs).logits[:, -1].float()
        p2 = torch.softmax(logits[:, [yes, no]], -1)[:, 0].cpu().numpy()
        mass = torch.softmax(logits, -1)[:, [yes, no]].sum(1).cpu().numpy()
        if not np.isfinite(p2).all():
            raise RuntimeError(f"non-finite score in batch at {b}; stopping")
        rows += [{"split": s, "wav": w, "p_yes": float(p), "mass": float(m)}
                 for s, w, p, m in zip(chunk.split, chunk.wav, p2, mass)]
        el = time.time() - t1
        if b == 0 or len(rows) % 200 < BATCH:
            log(f"{len(rows)}/{len(todo)}: {el / len(rows):.2f} s/pair")
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        if el > MAX_HOURS * 3600:
            log(f"time limit reached after {len(rows)} pairs")
            break
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    info = {"model": MODEL_ID, "revision": REVISION, "dtype": "float16", "transformers": transformers.__version__, "batch": BATCH,
            "pairs_done": len(rows), "pairs_total": len(todo), "complete": len(rows) == len(todo),
            "sec_per_pair": (time.time() - t1) / max(len(rows), 1), "yes_id": yes, "no_id": no,
            "mass_min": float(min(r["mass"] for r in rows))}
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"done: {info}")
