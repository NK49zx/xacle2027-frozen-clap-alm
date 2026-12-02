"""Frozen audio/text encoders. Embeddings are cached to disk once, then heads train on the cache.

Only use encoders that are on the organisers' pre-approved list, or that you requested
by email before 14 Oct 2026 and got approved (see docs/rules.md).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

BASELINE_DIR = Path(__file__).resolve().parents[2] / "external" / "XACLE_2027_baselinemodel"
M2D_CHECKPOINT = (BASELINE_DIR / "models" / "m2d" / "checkpoints"
                  / "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth")


def load_wav_fixed(path, sr=16000, max_sec=10):
    """Same preprocessing as the official baseline: float32, channel mean, zero-pad or trim to max_sec."""
    import soundfile as sf

    wav, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if source_sr != sr:
        raise ValueError(f"{path}: expected {sr} Hz, got {source_sr} Hz")
    wav = wav.mean(axis=1)
    n = int(max_sec * sr)
    if len(wav) < n:
        return np.pad(wav, (0, n - len(wav)))
    return wav[:n]


class Encoder:
    name = "base"

    def encode_audio(self, paths):
        raise NotImplementedError

    def encode_text(self, texts):
        raise NotImplementedError


class RandomEncoder(Encoder):
    """Deterministic pseudo-random embeddings keyed on the input. For pipeline tests only."""

    name = "random"

    def __init__(self, dim=64):
        self.dim = dim

    def _embed(self, keys):
        out = np.empty((len(keys), self.dim), dtype=np.float32)
        for i, k in enumerate(keys):
            seed = int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16)
            out[i] = np.random.default_rng(seed).standard_normal(self.dim)
        return out

    def encode_audio(self, paths):
        return self._embed([p.name if hasattr(p, "name") else p for p in paths])

    def encode_text(self, texts):
        return self._embed(texts)


class M2DClapEncoder(Encoder):
    """M2D-CLAP 2025 (pre-approved), through the official baseline's wrapper in external/.

    Returns the raw 768-d embeddings; heads apply L2 normalisation themselves, as the baseline does.
    """

    name = "m2d_clap"

    def __init__(self, device="cpu", checkpoint=M2D_CHECKPOINT, max_sec=10, sr=16000):
        import torch

        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"M2D-CLAP checkpoint not found: {checkpoint} (see docs/plan.md, Phase 0)")
        if str(BASELINE_DIR) not in sys.path:
            sys.path.insert(0, str(BASELINE_DIR))
        from models.m2d import M2DCLAPEncoder

        self.torch, self.device, self.max_sec, self.sr = torch, device, max_sec, sr
        self.model = M2DCLAPEncoder(str(checkpoint), freeze=True, cache_dir=str(BASELINE_DIR / "hf_cache")).to(device)

    def encode_audio(self, paths):
        wavs = np.stack([load_wav_fixed(p, self.sr, self.max_sec) for p in paths])
        out = self.model.encode_audio(self.torch.from_numpy(wavs).to(self.device))
        return out.float().cpu().numpy()

    def encode_text(self, texts):
        return self.model.encode_text(list(texts)).float().cpu().numpy()


class M2DClapTokenEncoder(M2DClapEncoder):
    """Token sequences from the same M2D-CLAP model, for the P2.5 heads (float16, see features.TokenBank).

    Audio: the pooled CLAP embedding (identical to M2DClapEncoder), then the 62 time frames of the ViT
    patch sequence averaged over the 5 frequency bands. Text: the CLS embedding (the pooled CLAP text
    embedding; this model has no text projection), then the BERT token outputs padded to text_len with
    exact zeros. Captions longer than text_len tokens are cut (6 of 13,500 rows at 48).
    """

    name = "m2d_clap_tok"

    def __init__(self, text_len=48, **kwargs):
        super().__init__(**kwargs)
        self.text_len = text_len

    def encode_audio(self, paths):
        pm = self.model.encoder
        wavs = self.torch.from_numpy(np.stack([load_wav_fixed(p, self.sr, self.max_sec) for p in paths])).to(self.device)
        with self.torch.no_grad():
            x = pm.encode(wavs)  # (B, f*t, d), patches ordered (f t) as in PortableM2D.encode_lms
            pooled = pm.backbone.audio_proj(x)
            fb = int(pm.backbone.grid_size()[0])
            frames = x.reshape(x.shape[0], fb, -1, x.shape[-1]).mean(1)
        return self.torch.cat([pooled[:, None], frames], 1).half().cpu().numpy()

    def encode_text(self, texts):
        te = self.model.encoder.text_encoder
        tok = te.tokenizer(list(texts), padding="max_length", truncation=True, max_length=self.text_len,
                           return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = te.text_encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask)[0]
        out = out * tok.attention_mask[..., None]
        return self.torch.cat([out[:, :1], out], 1).half().cpu().numpy()


def load_wav_raw(path, sr=16000, max_sec=10):
    """Like load_wav_fixed but without zero-padding, so encoders can apply their own padding rule."""
    import soundfile as sf

    wav, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if source_sr != sr:
        raise ValueError(f"{path}: expected {sr} Hz, got {source_sr} Hz")
    return wav.mean(axis=1)[:int(max_sec * sr)]


class LaionClapEncoder(Encoder):
    """LAION-CLAP (pre-approved) through transformers' ClapModel. Audio is resampled 16 -> 48 kHz and cut
    to 10 s first, so the processor's random truncation never applies; short clips are repeat-padded by
    the processor, as in LAION-CLAP training. Returns the projected (unnormalised) 512-d embeddings."""

    name = "laion_clap"
    repo = "laion/clap-htsat-unfused"

    def __init__(self, device="cpu", max_sec=10, sr=16000, repo=None):
        import torch
        import torchaudio.functional as F
        from transformers import ClapModel, ClapProcessor

        self.torch, self.F, self.device, self.max_sec, self.sr = torch, F, device, max_sec, sr
        self.repo = repo or self.repo
        self.model = ClapModel.from_pretrained(self.repo).eval().to(device)
        self.processor = ClapProcessor.from_pretrained(self.repo)

    def encode_audio(self, paths):
        wavs = [self.F.resample(self.torch.from_numpy(load_wav_raw(p, self.sr, self.max_sec)), self.sr, 48000)
                .numpy()[:48000 * self.max_sec] for p in paths]
        inp = self.processor(audio=wavs, sampling_rate=48000, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            return self.model.get_audio_features(**inp).float().cpu().numpy()

    def encode_text(self, texts):
        inp = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True).to(self.device)
        with self.torch.no_grad():
            return self.model.get_text_features(**inp).float().cpu().numpy()


class LaionClapGeneralEncoder(LaionClapEncoder):
    """The larger LAION-CLAP checkpoint trained on general audio."""

    name = "laion_clap_general"
    repo = "laion/larger_clap_general"


HUMAN_CLAP_DIR = Path(__file__).resolve().parents[2] / "models" / "human_clap"


class HumanClapEncoder(LaionClapEncoder):
    """Human-CLAP (approved 14 Oct 2026; Takano et al., APSIPA 2025, arXiv 2506.23553): fused LAION-CLAP fine-tuned on
    RELATE human relevance scores (variant wsce-mae). Hugging Face sarulab-speech/human-clap-wsce-mae, pinned snapshot
    in models/human_clap (REVISION.txt; config and safetensors only, no code). The repository has no processor files,
    so the processor of the fused base model laion/clap-htsat-fused is used (models/human_clap/processor, pinned).
    Audio handling as LaionClapEncoder (16 -> 48 kHz, 10 s); clips of 10 s or less are not 'longer' for the fusion
    branch, so the processor's random crop never applies. Returns the projected (unnormalised) 512-d embeddings.
    Its training data includes human scores of four XACLE generators (AudioLDM, AudioLDM 2, Tango, Tango 2) and 40 %
    of the XACLE training captions, so LOGO is read on the other folds only (docs/literature_probe_2026-11-11.md)."""

    name = "human_clap"

    def __init__(self, device="cpu", model_dir=HUMAN_CLAP_DIR, max_sec=10, sr=16000):
        import torch
        import torchaudio.functional as F
        from transformers import ClapModel, ClapProcessor

        if not (Path(model_dir) / "model.safetensors").is_file():
            raise FileNotFoundError(f"Human-CLAP snapshot not found: {model_dir}")
        self.torch, self.F, self.device, self.max_sec, self.sr = torch, F, device, max_sec, sr
        self.model = ClapModel.from_pretrained(str(model_dir), use_safetensors=True).eval().to(device)
        self.processor = ClapProcessor.from_pretrained(str(Path(model_dir) / "processor"))

    def encode_audio(self, paths):
        """As LaionClapEncoder, with is_longer fixed to False for every clip. For a batch without clips longer than
        10 s, transformers' fused feature extractor marks one random clip as longer (so the fusion branch runs in
        training), which makes embeddings depend on the batch and the random state (up to 0.08 here). All False is
        the short-clip path; on the 300 G4 validation pairs all False and all True give zero-shot SRCC 0.574 and
        0.572 (chosen on validation), both batch-invariant to 1e-7."""
        wavs = [self.F.resample(self.torch.from_numpy(load_wav_raw(p, self.sr, self.max_sec)), self.sr, 48000)
                .numpy()[:48000 * self.max_sec] for p in paths]
        inp = self.processor(audio=wavs, sampling_rate=48000, return_tensors="pt")
        inp["is_longer"] = self.torch.zeros_like(inp["is_longer"])
        with self.torch.no_grad():
            return self.model.get_audio_features(**inp.to(self.device)).float().cpu().numpy()


class MSClapEncoder(Encoder):
    """Microsoft CLAP 2023 (pre-approved; HTSAT audio encoder, GPT-2 text encoder) via the msclap package.

    The model takes 7 s at 44.1 kHz. msclap crops longer clips at a random offset; here the embedding is
    the mean of the first and the last 7 s window instead (deterministic, covers the whole 10 s clip).
    Shorter clips are repeat-padded as in msclap. Returns the projected 1024-d embeddings.
    """

    name = "ms_clap"

    def __init__(self, device="cpu", max_sec=10, sr=16000, win_sec=7, model_sr=44100):
        import torch
        import torchaudio.functional as F
        from msclap import CLAP

        self.torch, self.F, self.device = torch, F, device
        self.max_sec, self.sr, self.win, self.model_sr = max_sec, sr, win_sec * model_sr, model_sr
        self.wrapper = CLAP(version="2023", use_cuda=False)
        self.model = self.wrapper.clap.eval().to(device)

    def _windows(self, path):
        x = self.F.resample(self.torch.from_numpy(load_wav_raw(path, self.sr, self.max_sec)), self.sr, self.model_sr)
        if len(x) <= self.win:
            return [x.repeat(int(np.ceil(self.win / len(x))))[:self.win]] * 2
        return [x[:self.win], x[-self.win:]]

    def encode_audio(self, paths):
        x = self.torch.stack([w for p in paths for w in self._windows(p)]).to(self.device)
        with self.torch.no_grad():
            emb = self.model.audio_encoder(x)[0]
        return emb.reshape(len(paths), 2, -1).mean(1).float().cpu().numpy()

    def encode_text(self, texts):
        with self.torch.no_grad():
            return self.wrapper.get_text_embeddings(list(texts)).float().cpu().numpy()


class FineLAPEncoder(Encoder):
    """FineLAP (pre-approved, added 6 Oct 2026; EAT audio encoder + RoBERTa) from Hugging Face.

    Uses the model's own code (trust_remote_code; read before use: no network or file access beyond
    loading roberta-base). Its preprocessing is kept exactly: raw 16 kHz audio, Kaldi fbank, zero-padded
    or cut to 1024 frames. Only torchaudio.load is replaced, inside the model's module, by soundfile
    (torchaudio >= 2.9 needs torchcodec for loading). Returns the global (L2-normalised) 1024-d embeddings.
    """

    name = "finelap"
    repo = "AndreasXi/FineLAP"

    def __init__(self, device="cpu", sr=16000):
        import types

        import torch
        import torchaudio
        from transformers import AutoModel

        def sf_load(path):
            import soundfile as sf

            wav, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
            if source_sr != sr:
                raise ValueError(f"{path}: expected {sr} Hz, got {source_sr} Hz")
            return torch.from_numpy(wav.T.copy()), source_sr

        self.torch = torch
        self.model = AutoModel.from_pretrained(self.repo, trust_remote_code=True).eval().to(device)
        module = sys.modules[type(self.model).__module__]
        module.torchaudio = types.SimpleNamespace(load=sf_load, functional=torchaudio.functional,
                                                  compliance=torchaudio.compliance)

    def encode_audio(self, paths):
        with self.torch.no_grad():
            return self.model.get_global_audio_embeds([str(p) for p in paths]).float().cpu().numpy()

    def encode_text(self, texts):
        with self.torch.no_grad():
            return self.model.get_global_text_embeds(list(texts)).float().cpu().numpy()


GLAP_CHECKPOINT = BASELINE_DIR.parent / "glap" / "glap_checkpoint.pt"
DASHENG_CHECKPOINT = BASELINE_DIR.parent / "glap" / "dasheng_base.pt"


class GLAPEncoder(Encoder):
    """GLAP (pre-approved; Dasheng audio encoder + SONAR text encoder) via the glap_model package.

    Loads the Zenodo checkpoint (3.4 GB, record 15493136, MD5 d75971b4...) from external/glap/ with mmap,
    so the weights are not held in RAM twice. Building the model always loads a Dasheng base checkpoint
    (the dasheng package ignores pretrained=False) and would download it from Zenodo (record 11511780,
    342 MB) into the torch hub cache, so a local copy in external/glap/ is passed instead. Those weights
    are then replaced by the GLAP checkpoint's, so they do not change the embeddings. The audio wrapper ignores input lengths, so each clip is
    encoded on its own at its true length (zero padding would change the embedding). Returns the
    projected (L2-normalised) 1024-d embeddings.
    """

    name = "glap"

    def __init__(self, device="cpu", checkpoint=GLAP_CHECKPOINT, dasheng=DASHENG_CHECKPOINT, max_sec=10, sr=16000):
        import torch
        from glap_model.config import GlapTrainConfig
        from glap_model.models import glap

        for f in (checkpoint, dasheng):
            if not Path(f).is_file():
                raise FileNotFoundError(f"GLAP checkpoint not found: {f}")
        import pathlib

        posix = pathlib.PosixPath  # the checkpoint was pickled on Linux and holds PosixPath config values
        pathlib.PosixPath = pathlib.WindowsPath if sys.platform == "win32" else posix
        try:
            dmp = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
        finally:
            pathlib.PosixPath = posix
        cfg = GlapTrainConfig(**dmp["config"])
        args = dict(cfg.model_args)
        args["audio_encoder_args"] = {**args.get("audio_encoder_args", {}), "path": str(dasheng)}
        model = getattr(glap, cfg.model)(**args)
        model.load_state_dict(dmp["model"], strict=True, assign=True)
        self.torch, self.device, self.max_sec, self.sr = torch, device, max_sec, sr
        self.model = model.eval().to(device)

    def encode_audio(self, paths):
        out = []
        with self.torch.no_grad():
            for p in paths:
                x = self.torch.from_numpy(load_wav_raw(p, self.sr, self.max_sec))[None].to(self.device)
                out.append(self.model.encode_audio(x).float().cpu().numpy())
        return np.concatenate(out)

    def encode_text(self, texts):
        with self.torch.no_grad():
            return self.model.encode_text(list(texts), device=self.device).float().cpu().numpy()


MGA_CLAP_DIR = BASELINE_DIR.parent / "MGA-CLAP"  # github.com/Ming-er/MGA-CLAP, commit 48ca5a5
MGA_CLAP_CHECKPOINT = BASELINE_DIR.parents[1] / "models" / "mga_clap" / "model_weights.pt"


class MGAClapEncoder(Encoder):
    """MGA-CLAP (pre-approved; ACM MM 2024; HTSAT audio encoder + BERT-base text encoder), official code.

    Checkpoint: the authors' Google Drive model.pt (epoch 6; trained on WavCaps, Clotho train and AudioCaps
    train per its stored config). model_weights.pt holds only its 'model' and 'config' entries, so it loads
    with weights_only=True. The repository's training-only modules (tools.utils, tools.losses: wandb,
    sentence_transformers) are replaced by empty stand-ins; its Sparsemax creates tensors on 'cuda' by
    default, which is changed to the model device. Audio: 16 kHz clips zero-padded or cut to 10 s (as the
    official baseline and as MGA-CLAP's training batches), resampled to 32 kHz. Embeddings: frame and word
    features aggregated by the shared codebook (the model's clip- and sentence-level output), L2-normalised.
    Text batches are padding-invariant: padded words are masked to 0 before the max over words, and the
    [SEP] row is always 0 too.
    """

    name = "mga_clap"

    def __init__(self, device="cpu", checkpoint=MGA_CLAP_CHECKPOINT, code_dir=MGA_CLAP_DIR, max_sec=10, sr=16000):
        import types

        import torch
        import torch.nn.functional as F
        import torchaudio.functional as AF

        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"MGA-CLAP checkpoint not found: {checkpoint}")
        stub = types.ModuleType("tools")
        stub.__path__ = []
        sys.modules.setdefault("tools", stub)
        sys.modules.setdefault("tools.utils", types.ModuleType("tools.utils"))
        losses = types.ModuleType("tools.losses")
        losses.AudioTextContrastiveLoss_HN = lambda *a, **k: None
        sys.modules.setdefault("tools.losses", losses)
        sys.path.insert(0, str(code_dir))
        try:
            from models import ase_model
        finally:
            sys.path.remove(str(code_dir))
        ase_model.Sparsemax.forward.__defaults__ = (device,)

        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        cfg = {**ck["config"], "device": device}
        cfg["audio_encoder_args"] = {**cfg["audio_encoder_args"], "pretrained": False}
        model = ase_model.ASE(cfg)
        # a fixed arange buffer that transformers >= 4.31 no longer registers; checked equal to arange
        pos = ck["model"].pop("text_encoder.text_encoder.embeddings.position_ids")
        if not torch.equal(pos.flatten(), torch.arange(pos.numel())):
            raise ValueError("MGA-CLAP checkpoint: unexpected BERT position_ids")
        model.load_state_dict(ck["model"], strict=True)
        self.torch, self.F, self.AF, self.device = torch, F, AF, device
        self.max_sec, self.sr, self.model_sr = max_sec, sr, cfg["audio_args"]["sr"]
        self.model = model.eval().to(device)

    def encode_audio(self, paths):
        x = self.torch.from_numpy(np.stack([load_wav_fixed(p, self.sr, self.max_sec) for p in paths]))
        x = self.AF.resample(x, self.sr, self.model_sr).to(self.device)
        with self.torch.no_grad():
            _, frames = self.model.encode_audio(x)
            emb = self.model.msc(frames, self.model.codebook)
        return self.F.normalize(emb, dim=-1).float().cpu().numpy()

    def encode_text(self, texts):
        with self.torch.no_grad():
            _, words, mask = self.model.encode_text(list(texts))
            emb = self.model.msc(words, self.model.codebook, mask)
        return self.F.normalize(emb, dim=-1).float().cpu().numpy()


CLAP_AUDIOVERSE_DIR = Path(__file__).resolve().parents[2] / "models" / "clap_audioverse"


class ClapAudioverseEncoder(Encoder):
    """clap-audioverse (approved 14 Oct 2026; AuroLA paper, arXiv 2602.18010): WavCaps-style CLAP (HTSAT + BERT-base,
    1024-d) trained on AudioVerse. Hugging Face Jazzcharles/clap-audioverse, pinned snapshot in models/clap_audioverse
    (REVISION.txt); its remote code was read before use (docs/literature_probe_2026-11-11.md, section 2.2).

    Audio: 16 kHz clips zero-padded or cut to 10 s (as the official baseline and our other encoders; the model card
    centre-crops clips longer than 10 s, a difference of at most 0.24 s here), resampled to the model's 32 kHz.
    Text: the model card's preprocessing (lower case, punctuation removed); the tokenizer pads to 40 tokens, so text
    embeddings do not depend on the batch. Embeddings are L2-normalised by the model.
    """

    name = "clap_audioverse"

    def __init__(self, device="cpu", model_dir=CLAP_AUDIOVERSE_DIR, max_sec=10, sr=16000):
        import torch
        import torchaudio.functional as AF
        from transformers import AutoModel

        if not (Path(model_dir) / "model.safetensors").is_file():
            raise FileNotFoundError(f"clap-audioverse snapshot not found: {model_dir}")
        self.torch, self.AF, self.device, self.max_sec, self.sr = torch, AF, device, max_sec, sr
        # the remote modelling file imports its sibling files by bare name; transformers checks those imports first
        sys.path.insert(0, str(model_dir))
        try:
            self.model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).eval().to(device)
        finally:
            sys.path.remove(str(model_dir))
        self.model_sr = int(self.model.config.sr)

    @staticmethod
    def preprocess(sentence):
        import re

        sentence = sentence.lower()
        sentence = re.sub(r'\s([,.!?;:"](?:\s|$))', r"\1", sentence).replace("  ", " ")
        return re.sub(r'[(,.!?;:|*\")]', " ", sentence).replace("  ", " ")

    def encode_audio(self, paths):
        x = self.torch.from_numpy(np.stack([load_wav_fixed(p, self.sr, self.max_sec) for p in paths]))
        x = self.AF.resample(x, self.sr, self.model_sr).to(self.device)
        with self.torch.no_grad():
            return self.model.encode_audio(x).float().cpu().numpy()

    def encode_text(self, texts):
        with self.torch.no_grad():
            return self.model.encode_text([self.preprocess(t) for t in texts]).float().cpu().numpy()


REGISTRY = {"random": RandomEncoder, "m2d_clap": M2DClapEncoder, "m2d_clap_tok": M2DClapTokenEncoder,
            "laion_clap": LaionClapEncoder, "laion_clap_general": LaionClapGeneralEncoder,
            "ms_clap": MSClapEncoder, "finelap": FineLAPEncoder, "glap": GLAPEncoder,
            "mga_clap": MGAClapEncoder, "clap_audioverse": ClapAudioverseEncoder,
            "human_clap": HumanClapEncoder}


def get_encoder(name, **kwargs):
    return REGISTRY[name](**kwargs)
