"""Train a score head on cached embeddings under a chosen protocol (official or logo).

Targets are trained on the normalised scale (score - 5) / 5, as in the official baseline;
reported metrics are always on the original 0-10 scale.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .checkpoint import (atomic_torch_save, atomic_write_text, config_hash, load_with_fallback, rng_state,
                         set_rng_state)
from .data import load_ratings
from .features import ClothoBank, FeatureStore, FenseBank, MixBank
from .metrics import compute_metrics, format_metrics
from .model import (bin_counts, build_head, caption_pair_loss, clotho_infonce, contrastive, fense_margin_loss,
                    from_norm, mix_margin_loss, official_loss, ot_tightness_loss, pairwise_rank_loss, score_triplet_loss,
                    soft_label_loss, soft_spearman_loss, to_norm)
from .splits import PROTOCOLS

REAL_AUDIO_ID = 0  # natural recordings; not a generator, so excluded from LOGO aggregates


class SimulatedInterrupt(RuntimeError):
    """Raised by the test hook to imitate a power cut right after a checkpoint is written."""


class RunCheckpoint:
    """Run state on disk: finished folds, and the latest epoch of the fold in progress.

    Saved after every epoch with an atomic write (see checkpoint.py). Resuming restores model,
    optimiser, scheduler and RNG states, so a resumed run gives the same numbers as an
    uninterrupted one.
    """

    def __init__(self, out_dir, cfg, resume=False, stop_after=None):
        self.path = Path(out_dir) / "ckpt" / "state.pt"
        self.stop_after = stop_after
        self.state = {"config_hash": config_hash(cfg), "threads": torch.get_num_threads(),
                      "folds": {}, "current": None, "done": False}
        self.resumed = False
        existing = load_with_fallback(self.path)
        if existing is None:
            return
        if not resume:
            raise RuntimeError(f"{self.path.parent} holds a checkpoint. Use --resume to continue it "
                               f"or --overwrite to start again.")
        if existing["config_hash"] != self.state["config_hash"]:
            raise RuntimeError("Config differs from the checkpointed run; refusing to resume.")
        if existing["threads"] != torch.get_num_threads():
            log(f"setting torch threads to {existing['threads']} to match the checkpointed run")
            torch.set_num_threads(existing["threads"])
        self.state, self.resumed = existing, True

    def save(self):
        atomic_torch_save(self.state, self.path, keep_prev=True)

    def after_epoch(self, fold, epoch):
        if self.stop_after == (fold, epoch):
            raise SimulatedInterrupt(f"simulated interrupt after {fold} epoch {epoch}")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _tensors(store, df, device):
    """Model inputs for df: pooled audio and text embeddings, plus token-bank ids when the store has tokens,
    or pair features when it has pairs (G5)."""
    a, t = store.lookup(df)
    xs = [torch.from_numpy(a).to(device), torch.from_numpy(t).to(device)]
    if store.tokens is not None:
        xs.append(torch.from_numpy(store.tokens.ids(df)).to(device))
    if getattr(store, "pairs", None) is not None:
        xs.append(torch.from_numpy(store.pairs.lookup(df)).to(device))
    return tuple(xs)


def _rows(xs, idx):
    return [x[idx] for x in xs]


def attach_tokens(model, store, device):
    """Give a token head its bank (not saved with the weights)."""
    if hasattr(model, "set_bank"):
        if store.tokens is None:
            raise ValueError(f"{type(model).__name__} needs token features: set 'tokens' in the config")
        model.set_bank(*store.tokens.tensors(device))
    return model


@torch.no_grad()
def predict(model, *xs, batch_size=1024):
    """Predictions on the 0-10 scale, unrounded. xs: the inputs from _tensors."""
    model.eval()
    z = torch.cat([model(*[x[i:i + batch_size] for x in xs]) for i in range(0, len(xs[0]), batch_size)])
    return from_norm(z).cpu().numpy()


class Objective:
    """Loss on normalised targets. 'official' reproduces the baseline; 'mse' is plain MSE."""

    def __init__(self, tc):
        self.kind = tc.get("loss", "mse")
        self.loss_cfg = tc.get("official_loss")
        self.rank_weight = tc.get("rank_weight", 0.0)
        # L2 (G6): with train.soft = {sigma}, the clipped-MSE term is replaced by the soft-label cross-entropy
        # (same weight, loss_weights[0]); the contrastive term stays, on the expected score
        self.soft = tc.get("soft")
        if self.soft is not None and self.kind != "official":
            raise ValueError("train.soft needs train.loss official")

    def model_loss(self, model, xs, y, num_class):
        """Loss of model on inputs xs; uses the bin logits when train.soft is set."""
        if self.soft is None:
            return self(model(*xs), y, num_class)
        pred, logits = model.forward_soft(*xs)
        w0, w1 = self.loss_cfg["loss_weights"]
        loss = (w0 * soft_label_loss(logits, y, self.soft["sigma"])
                + w1 * contrastive(pred, y, num_class, **self.loss_cfg["contrastive"]))
        if self.rank_weight > 0:
            loss = loss + self.rank_weight * pairwise_rank_loss(pred, y)
        return loss

    def __call__(self, pred, y, num_class):
        if self.kind == "official":
            loss = official_loss(pred, y, num_class, self.loss_cfg)
        else:
            loss = F.mse_loss(pred, y)
        if self.rank_weight > 0:
            loss = loss + self.rank_weight * pairwise_rank_loss(pred, y)
        return loss


def _batched_loss(model, objective, xs, y, nc, batch_size):
    """Mean of per-batch losses, as the baseline computes its validation loss."""
    model.eval()
    with torch.no_grad():
        losses = [objective.model_loss(model, [x[i:i + batch_size] for x in xs], y[i:i + batch_size],
                                       nc[i:i + batch_size]).item() for i in range(0, len(y), batch_size)]
    return float(np.mean(losses))


def _listener_targets(cfg, train_df, device):
    """Single ratings of the training clips as (clip, slot) tensors: listener index, target, mask.

    Listener indices cover every listener in the training split, so the embedding size is the same
    in every LOGO fold. Only the training split is read (task rule 1).
    """
    ratings = load_ratings(cfg["data_root"], "train")
    ratings["listener_id"] = ratings["listener_id"].astype(str)
    vocab = {name: i for i, name in enumerate(sorted(ratings["listener_id"].unique()))}
    pos = {w: i for i, w in enumerate(train_df["wav"])}
    r = ratings[ratings["wav"].isin(pos)].copy()
    rows = r["wav"].map(pos).to_numpy()
    slots = r.groupby("wav").cumcount().to_numpy()
    width = int(slots.max()) + 1
    lid = np.zeros((len(train_df), width), dtype=np.int64)
    score = np.zeros((len(train_df), width), dtype=np.float32)
    mask = np.zeros((len(train_df), width), dtype=bool)
    lid[rows, slots] = r["listener_id"].map(vocab).to_numpy()
    score[rows, slots] = to_norm(r["score"].to_numpy())
    mask[rows, slots] = True
    as_t = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
    return len(vocab), as_t(lid), as_t(score), as_t(mask)


def standardised_targets(cfg, train_df, tg):
    """Pair targets from listener-standardised ratings (SPO-CLAPScore; literature candidate L1).

    Each training rating becomes a z-score with its listener's mean and standard deviation. The statistics
    use only the ratings of train_df, so a LOGO fold never sees the held-out generator (task rule 1 and
    the protocol). Listeners with fewer than min_ratings ratings, or no spread, use the pooled statistics.
    screen (optional {delta, ratio}): a rating is isolated when no other rating of the same clip lies within
    delta points; listeners with more than ratio of their ratings isolated are dropped (a clip keeps all its
    ratings if every one would be dropped). The mean z-score per pair is mapped back to 0-10 by a least-squares
    line against the raw mean scores of train_df, so the loss and its score bins work as before.
    Returns the new scores, in train_df order, and a dict of facts for the log.
    """
    r = load_ratings(cfg["data_root"], "train")
    r = r[r["wav"].isin(set(train_df["wav"]))].copy()
    r["listener_id"] = r["listener_id"].astype(str)
    info = {"ratings": len(r), "listeners": int(r["listener_id"].nunique())}
    sc = tg.get("screen")
    if sc:
        s, w = r["score"].to_numpy(), r["wav"].to_numpy()
        iso = np.ones(len(r), dtype=bool)
        for idx in r.groupby("wav").indices.values():
            d = np.abs(s[idx][:, None] - s[idx][None, :])
            np.fill_diagonal(d, np.inf)
            iso[idx] = ~(d <= sc["delta"]).any(1)
        frac = pd.Series(iso).groupby(r["listener_id"].to_numpy()).mean()
        drop = set(frac[frac > sc["ratio"]].index)
        keep = ~r["listener_id"].isin(drop).to_numpy()
        kept_wavs = set(w[keep])
        keep |= ~pd.Series(w).isin(kept_wavs).to_numpy()  # clips that would lose every rating keep them all
        info.update(screened_listeners=len(drop), dropped_ratings=int((~keep).sum()))
        r = r[keep]
    mu0, sd0 = r["score"].mean(), r["score"].std()
    st = r.groupby("listener_id")["score"].agg(["mean", "std", "count"])
    few = (st["count"] < tg.get("min_ratings", 3)) | ~(st["std"] > 1e-6)
    st.loc[few, "mean"], st.loc[few, "std"] = mu0, sd0
    info["pooled_stat_listeners"] = int(few.sum())
    z = (r["score"].to_numpy() - st["mean"].reindex(r["listener_id"]).to_numpy()) /         st["std"].reindex(r["listener_id"]).to_numpy()
    zmean = pd.Series(z).groupby(r["wav"].to_numpy()).mean().reindex(train_df["wav"]).to_numpy()
    if np.isnan(zmean).any():
        raise ValueError(f"{int(np.isnan(zmean).sum())} training pairs have no ratings in train.csv")
    raw = train_df["score"].to_numpy(dtype=float)
    slope, icpt = np.polyfit(zmean, raw, 1)
    info.update(slope=float(slope), intercept=float(icpt), corr_raw=float(np.corrcoef(zmean, raw)[0, 1]))
    return np.clip(icpt + slope * zmean, 0.0, 10.0), info


def downsample_rows(cfg, store, train_df):
    """M8 (SynDR-IQA DRCDown, released DRCDown.py): drop redundant training rows. Two rows are linked when their
    scores differ by less than dy points and their features have cosine similarity above cos; in each connected
    group larger than keep, only max(keep, size / 2) rows (random, seeded) are kept. Features: the joined audio
    embedding (on: audio) or audio and text joined (on: pair). Training rows only, so a LOGO fold never sees the
    held-out generator. Returns the kept positions (sorted) and a dict of facts for the log."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ds = cfg["train"]["downsample"]
    a, t = (np.asarray(x, dtype=np.float32) for x in store.lookup(train_df))
    f = a if ds.get("on", "audio") == "audio" else np.concatenate([a, t], 1)
    f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(min=1e-12)
    y = train_df["score"].to_numpy(dtype=float)
    rows, cols = [], []
    for i in range(0, len(f), 1024):  # blockwise, so the n x n similarity matrix is never held at once
        sim = f[i:i + 1024] @ f.T
        link = (sim > ds.get("cos", 0.9)) & (np.abs(y[i:i + 1024, None] - y[None, :]) < ds.get("dy", 2.5))
        r, c = np.nonzero(link)
        keep_off = r + i != c
        rows.append(r[keep_off] + i); cols.append(c[keep_off])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = len(f)
    _, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    rng = np.random.default_rng(cfg["seed"])
    keep_n, kept, big = int(ds.get("keep", 20)), [], 0
    for g in np.unique(lab):
        idx = np.flatnonzero(lab == g)
        if len(idx) > keep_n:
            big += 1
            idx = rng.choice(idx, max(keep_n, len(idx) // 2), replace=False)
        kept.append(idx)
    kept = np.sort(np.concatenate(kept))
    return kept, {"rows": n, "kept": int(len(kept)), "linked_pairs": int(len(rows) // 2), "groups_cut": big}


def fit_fold(cfg, store, train_df, early_df, device, fold="fold", ckpt=None):
    tc = cfg["train"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    head_cfg = cfg["head"]
    lis = tc.get("listener")
    if lis is not None and lis["weight"] > 0 and head_cfg.get("listener"):
        if tc.get("adv") is not None:
            raise ValueError("train.listener and train.adv cannot be combined")
        n_listeners, lis_id, lis_y, lis_mask = _listener_targets(cfg, train_df, device)
        head_cfg = {**head_cfg, "n_listeners": n_listeners}
    else:
        lis = None
    model = attach_tokens(build_head(head_cfg, *store.dims).to(device), store, device)
    if (lis is not None or tc.get("adv") is not None) and store.tokens is not None:
        raise ValueError("train.listener and train.adv support the pooled-embedding heads only")
    n_pair = store.pairs.dim if getattr(store, "pairs", None) is not None else 0
    if int(head_cfg.get("pair_features") or 0) != n_pair:
        raise ValueError(f"head.pair_features {head_cfg.get('pair_features')} does not match the {n_pair} "
                         "pair features from config 'pairs'")
    if n_pair and any(tc.get(k) is not None for k in ("listener", "adv", "clotho", "fense")):
        raise ValueError("pair features cannot be combined with train.listener, adv, clotho or fense")
    if bool(head_cfg.get("soft_bins")) != (tc.get("soft") is not None):
        raise ValueError("head.soft_bins and train.soft must be set together")
    if tc.get("soft") is not None and (lis is not None or tc.get("adv") is not None or tc.get("clotho") is not None):
        raise ValueError("train.soft cannot be combined with train.listener, adv or clotho")
    params = [p for p in model.parameters() if p.requires_grad]
    adv = tc.get("adv") if hasattr(model, "adversary") else None
    if adv is not None:
        # the source classifier gets its own learning rate; at the head's 2e-5 it would barely learn
        adv_ids = {id(p) for p in model.adversary.parameters()}
        params = [{"params": [p for p in params if id(p) not in adv_ids]},
                  {"params": list(model.adversary.parameters()), "lr": adv["lr"]}]
    scale = tc.get("block_lr_scale")
    if scale is not None and hasattr(model, "block_parameters"):
        # P2.5: the new token block learns at lr * scale; the baseline MLP keeps the reference lr
        block = {id(p) for p in model.block_parameters()}
        params = [{"params": [p for p in params if id(p) not in block]},
                  {"params": [p for p in params if id(p) in block], "lr": tc["lr"] * scale}]
    if tc.get("optimizer", "adamw") == "adam":
        opt = torch.optim.Adam(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    else:
        opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = None
    if tc.get("scheduler") == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    objective = Objective(tc)

    vib = tc.get("vib")
    if bool(getattr(model, "vib_latent", 0)) != (vib is not None):
        raise ValueError("head.vib and train.vib must be set together")
    if vib is not None and (lis is not None or adv is not None or store.tokens is not None):
        raise ValueError("train.vib supports the official head on pooled embeddings without listener or adv")

    if tc.get("downsample") is not None:
        if lis is not None:
            raise ValueError("train.downsample cannot be combined with train.listener")
        kept, info = downsample_rows(cfg, store, train_df)
        log(f"  downsample: {info}")
        train_df = train_df.iloc[kept].reset_index(drop=True)

    xs = _tensors(store, train_df, device)
    tg = tc.get("targets")
    if tg and tg.get("kind", "mean") == "listener_z":
        train_score, info = standardised_targets(cfg, train_df, tg)
        log(f"  listener_z targets: {info}")
    else:
        train_score = train_df["score"].to_numpy()
    y = torch.tensor(to_norm(train_score), dtype=torch.float32, device=device)
    nc = torch.tensor(bin_counts(train_score), device=device)
    exs = _tensors(store, early_df, device)
    ey_raw = early_df["score"].to_numpy()
    ey = torch.tensor(to_norm(ey_raw), dtype=torch.float32, device=device)
    enc = torch.tensor(bin_counts(ey_raw), device=device)
    if adv is not None:
        src = torch.tensor(train_df["model_id"].to_numpy(), dtype=torch.long, device=device)
        # "generators": hide which generator made a clip, keep natural vs generated (humans rate them differently)
        src_mask = src != REAL_AUDIO_ID if adv.get("sources", "generators") == "generators" else torch.ones_like(src, dtype=torch.bool)

    cap = tc.get("caption_pairs")
    if cap is not None and cap["weight"] > 0:
        # caption groups with at least two clips; drawn separately so the ordinary batches stay unchanged
        codes, _ = pd.factorize(train_df["text"])
        cap_group = torch.tensor(codes, device=device)
        keep = [g for g in pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array) if len(g) > 1]
        if not cap.get("include_natural", True):
            nat = (train_df["model_id"] == REAL_AUDIO_ID).to_numpy()
            keep = [g[~nat[g]] for g in keep if (~nat[g]).sum() > 1]
        cap_groups = keep
    else:
        cap = None

    clo = tc.get("clotho")
    if clo is not None and clo["weight"] > 0:
        # P2.6: contrastive loss on Clotho clip-caption pairs (external, pre-approved), same encoders as the run
        if not hasattr(model, "score_matrix") or store.tokens is not None:
            raise ValueError("train.clotho supports the official head on pooled embeddings only")
        bank = ClothoBank(cfg["features_dir"], cfg["encoder"], tuple(clo.get("splits", ("development", "validation"))))
        clo_a, clo_t = torch.from_numpy(bank.audio).to(device), torch.from_numpy(bank.text).to(device)
        clo_bs = clo.get("batch", 32)
        if clo_bs > len(clo_a):
            raise ValueError(f"train.clotho batch {clo_bs} exceeds the {len(clo_a)} Clotho clips")
    else:
        clo = None

    fen = tc.get("fense")
    if fen is not None and fen["weight"] > 0:
        # X7: margin loss on FENSE Clotho-Eval human caption preferences (existing public judgments, docs/rules.md)
        if store.tokens is not None:
            raise ValueError("train.fense supports pooled-embedding heads only")
        fb = FenseBank(cfg["features_dir"], cfg["encoder"], fen.get("pairs", "data/fense/clotho_eval_pairs.csv"),
                       fen.get("min_votes", 2), fen.get("types"))
        fen_a, fen_t = torch.from_numpy(fb.audio).to(device), torch.from_numpy(fb.text).to(device)
        fen_clip, fen_ia, fen_ib = (torch.from_numpy(x).to(device) for x in (fb.clip, fb.text_a, fb.text_b))
        fen_y, fen_bs = torch.from_numpy(fb.label).to(device), fen.get("batch", 8)
    else:
        fen = None

    mix = tc.get("mix")
    if mix is not None and mix["weight"] > 0:
        # X4 (G7): ordering loss on caption / clip / mixed clip / other clip triplets (scripts/x4_prepare.py)
        if store.tokens is not None:
            raise ValueError("train.mix supports pooled-embedding heads only")
        mb = MixBank(cfg["features_dir"], cfg["encoder"], mix.get("triplets", "data/x4/triplets.csv"),
                     pairs=cfg.get("pairs"))
        as_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)  # noqa: E731
        mix_a = [as_t(x) for x in mb.audio]
        mix_t = as_t(mb.text)
        mix_s = [as_t(x) for x in mb.pairs] if mb.pairs is not None else [None] * 3
        mix_bs = mix.get("batch", 8)
    else:
        mix = None

    tight = tc.get("tight")
    if tight is not None and tight["weight"] > 0:
        # M9 (literature_probe_2026-11-07): OT tightness regulariser on the hidden states of a random sample
        if not hasattr(model, "hidden") or store.tokens is not None or lis is not None or adv is not None:
            raise ValueError("train.tight supports the official head on pooled embeddings without listener or adv")
    else:
        tight = None

    tri = tc.get("triplet")
    if tri is not None and tri["weight"] > 0:
        # M2 (literature_probe_2026-11-07): SCOREQ batch-all triplet loss on the head's hidden layer
        if (not hasattr(model, "hidden") or store.tokens is not None or lis is not None or adv is not None
                or tc.get("soft") is not None):
            raise ValueError("train.triplet supports the official head on pooled embeddings without listener, "
                             "adv or soft")
    else:
        tri = None

    bal = tc.get("balance")
    if bal is not None and bal.get("power", 0) > 0:
        # M1 (literature_probe_2026-11-07): rows drawn with probability proportional to count(source) ** -power
        # (power 1: every source, natural audio included, equally often; 0.5: square-root balancing). Weights come
        # from the rows of train_df only, so a LOGO fold never counts the held-out generator.
        src_np = train_df["model_id"].to_numpy()
        counts = pd.Series(src_np).value_counts()
        w = counts.reindex(src_np).to_numpy(dtype=float) ** (-float(bal["power"]))
        bal_w = torch.tensor(w / w.sum(), dtype=torch.float64)
        share = pd.Series(w / w.sum()).groupby(src_np).sum().round(3).to_dict()
        log(f"  balance power {bal['power']}: expected share per source {share}")
    else:
        bal = None

    sp = tc.get("spearman")
    if sp is not None and sp["weight"] > 0:
        # M3 (literature_probe_2026-11-07): soft-rank Spearman loss on each batch's predictions
        if lis is not None or adv is not None or tc.get("soft") is not None:
            raise ValueError("train.spearman supports the official head without listener, adv or soft")
    else:
        sp = None

    dro = tc.get("dro")
    if dro is not None and dro.get("eta", 0) > 0:
        # M4 (literature_probe_2026-11-07): GroupDRO (Sagawa et al., ICLR 2020) in its sampling form, with the
        # sources of the training rows (natural audio and each generator) as groups. After every epoch the group
        # weights are updated, q_g <- q_g * exp(eta * (L_g / mean_g L_g - 1)), from each group's training loss
        # (same objective, eval mode, batches of batch_size); rows are drawn with probability proportional to
        # base weight (M1's count ** -power, or 1) times q of their group. The loss ratio makes eta independent
        # of the loss scale (deviation from the paper, which uses the raw loss). Training rows only.
        if lis is not None or adv is not None:
            raise ValueError("train.dro cannot be combined with train.listener or adv")
        dro_src = train_df["model_id"].to_numpy()
        dro_groups = np.unique(dro_src)
        dro_rows = {g: np.flatnonzero(dro_src == g) for g in dro_groups}
        dro_base = (bal_w.numpy() if bal is not None else np.full(len(dro_src), 1.0 / len(dro_src)))
        dro_q = {int(g): 1.0 for g in dro_groups}
    else:
        dro = None

    wa = tc.get("wa")
    if wa is not None and wa.get("decay", 0) > 0:
        # L5: exponential average of the weights over epochs (effective window about 1 / (1 - decay) epochs).
        # Training is unchanged (the scheduler still follows the trained weights); the averaged weights are
        # what is validated, selected and saved, so the submitted model is still one set of weights.
        avg_model, ema = copy.deepcopy(model), None
    else:
        wa = None

    bs = tc["batch_size"]
    n_batches = len(y) // bs if tc.get("drop_last", False) else -(-len(y) // bs)
    best, best_state, bad, start_epoch = -np.inf, None, 0, 1
    cur = ckpt.state["current"] if ckpt is not None else None
    if cur is not None and cur["fold"] == fold:
        model.load_state_dict(cur["model"])
        opt.load_state_dict(cur["opt"])
        if sched is not None:
            sched.load_state_dict(cur["sched"])
        best, best_state, bad = cur["best"], cur["best_state"], cur["bad"]
        if wa is not None:
            ema = cur["ema"]
        if dro is not None:
            dro_q = {int(k): float(v) for k, v in cur["dro_q"].items()}
        set_rng_state(cur["rng"])
        start_epoch = tc["epochs"] + 1 if cur["stopped"] else cur["epoch"] + 1
        log(f"  resumed {fold} after epoch {cur['epoch']} (best SRCC {best:.4f})")
    for epoch in range(start_epoch, tc["epochs"] + 1):
        start = time.time()
        model.train()
        if dro is not None:
            w = dro_base * np.array([dro_q[int(g)] for g in dro_src])
            gb = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 6 * 10 ** 6)
            perm = torch.multinomial(torch.tensor(w / w.sum(), dtype=torch.float64), len(y), replacement=True,
                                     generator=gb).to(device)
        elif bal is None:
            perm = torch.randperm(len(y), device=device)
        else:
            # seeded by (seed, epoch) so a resumed run draws the same rows without extra saved state
            gb = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 4 * 10 ** 6)
            perm = torch.multinomial(bal_w, len(y), replacement=True, generator=gb).to(device)
        total = 0.0
        tri_total, sp_total = 0.0, 0.0
        tight_total, kl_total = 0.0, 0.0
        if tight is not None:
            gt = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 5 * 10 ** 6)
        adv_hit, adv_n = 0, 0
        if cap is not None:
            # seeded by (seed, epoch) so a resumed run draws the same groups without extra saved state
            g = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
            order = torch.randperm(len(cap_groups), generator=g).tolist()
            k = cap.get("groups_per_step", 4)
        clo_total = 0.0
        if clo is not None:
            # seeded by (seed, epoch) like the caption pairs; consecutive positions wrap around the clip order,
            # so the clips in one batch are always distinct (no false negatives from repeated clips)
            gc = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 10 ** 6)
            clo_order = torch.randperm(len(clo_a), generator=gc).to(device)
            clo_cap = torch.randint(0, clo_t.shape[1], (n_batches * clo_bs,), generator=gc).to(device)
        mix_total = 0.0
        if mix is not None:
            gm = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 3 * 10 ** 6)
            mix_order = torch.randperm(len(mix_t), generator=gm).to(device)
        fen_total = 0.0
        if fen is not None:
            gf = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch + 2 * 10 ** 6)
            fen_order = torch.randperm(len(fen_y), generator=gf).to(device)
        for b in range(n_batches):
            idx = perm[b * bs:(b + 1) * bs]
            if lis is not None:
                # mean head: the usual objective on the average score; listener branch: MSE on single ratings
                m = lis_mask[idx]
                pred, lpred = model.forward_listener(*_rows(xs, idx), lis_id[idx], m)
                # mean_weight 0: single ratings only (P2.4 variant); the mean head learns through the listener sum
                loss = lis.get("mean_weight", 1.0) * objective(pred, y[idx], nc[idx])                     + lis["weight"] * F.mse_loss(lpred, lis_y[idx][m])
            elif adv is None:
                loss = objective.model_loss(model, _rows(xs, idx), y[idx], nc[idx])
            else:
                pred, logits = model.forward_adv(*_rows(xs, idx), adv["lam"])
                loss = objective(pred, y[idx], nc[idx])
                m = src_mask[idx]
                if m.any():
                    loss = loss + F.cross_entropy(logits[m], src[idx][m])
                    adv_hit += (logits[m].argmax(-1) == src[idx][m]).sum().item()
                    adv_n += int(m.sum())
            if vib is not None:
                # read right after the main forward; later forwards (mix, captions) overwrite last_kl
                loss = loss + vib["beta"] * model.last_kl
                kl_total += model.last_kl.item()
            if tight is not None:
                ti = torch.randperm(len(y), generator=gt)[:tight.get("sample", 64)].to(device)
                o_loss = ot_tightness_loss(model.hidden(*_rows(xs, ti)), y[ti], tight.get("eps", 0.1),
                                           tight.get("n_iter", 30))
                loss = loss + tight["weight"] * o_loss
                tight_total += o_loss.item()
            if tri is not None:
                t_loss = score_triplet_loss(model.hidden(*_rows(xs, idx)), y[idx], tri.get("margin", 0.1))
                loss = loss + tri["weight"] * t_loss
                tri_total += t_loss.item()
            if sp is not None:
                s_loss = soft_spearman_loss(model(*_rows(xs, idx)), y[idx], sp.get("tau", 0.1))
                loss = loss + sp["weight"] * s_loss
                sp_total += s_loss.item()
            if cap is not None:
                pick = [order[(b * k + r) % len(order)] for r in range(k)]
                gidx = torch.as_tensor(np.concatenate([cap_groups[q] for q in pick]), device=device)
                loss = loss + cap["weight"] * caption_pair_loss(
                    model(*_rows(xs, gidx)), y[gidx], cap_group[gidx],
                    kind=cap.get("kind", "diff"), margin=cap.get("margin", 0.1))
            if clo is not None:
                pos = torch.arange(b * clo_bs, (b + 1) * clo_bs, device=device)
                ci = clo_order[pos % len(clo_order)]
                c_loss = clotho_infonce(model.score_matrix(clo_a[ci], clo_t[ci, clo_cap[pos]]),
                                        clo.get("temperature", 0.1))
                loss = loss + clo["weight"] * c_loss
                clo_total += c_loss.item()
            if fen is not None:
                p = fen_order[torch.arange(b * fen_bs, (b + 1) * fen_bs, device=device) % len(fen_order)]
                a = fen_a[fen_clip[p]]
                f_loss = fense_margin_loss(model(a, fen_t[fen_ia[p]]), model(a, fen_t[fen_ib[p]]), fen_y[p],
                                           fen.get("margin", 0.1))
                loss = loss + fen["weight"] * f_loss
                fen_total += f_loss.item()
            if mix is not None:
                p = mix_order[torch.arange(b * mix_bs, (b + 1) * mix_bs, device=device) % len(mix_order)]
                sc = [model(mix_a[k][p], mix_t[p], *([] if mix_s[k] is None else [mix_s[k][p]])) for k in range(3)]
                m_loss = mix_margin_loss(*sc, margin=mix.get("margin", 0.1))
                loss = loss + mix["weight"] * m_loss
                mix_total += m_loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if dro is not None:
            gl = {int(g): _batched_loss(model, objective, [x[torch.as_tensor(r, device=device)] for x in xs],
                                        y[torch.as_tensor(r, device=device)], nc[torch.as_tensor(r, device=device)],
                                        bs) for g, r in dro_rows.items()}
            mean_l = float(np.mean(list(gl.values())))
            dro_q = {g: dro_q[g] * float(np.exp(dro["eta"] * (gl[g] / max(mean_l, 1e-12) - 1.0))) for g in dro_q}
            z = sum(dro_q.values()) / len(dro_q)
            dro_q = {g: v / z for g, v in dro_q.items()}
        if wa is None:
            sel_model = model
        else:
            cur_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema = cur_w if ema is None else {k: wa["decay"] * ema[k] + (1 - wa["decay"]) * v for k, v in cur_w.items()}
            avg_model.load_state_dict(ema)
            sel_model = attach_tokens(avg_model, store, device)
        srcc = compute_metrics(ey_raw, predict(sel_model, *exs))["SRCC"]
        if sched is not None:
            sched.step(_batched_loss(model, objective, exs, ey, enc, bs))
        if np.isfinite(srcc) and srcc > best:
            best, best_state, bad = srcc, copy.deepcopy(sel_model.state_dict()), 0
        else:
            bad += 1
        if epoch % tc["log_every"] == 0 or bad == 0:
            adv_txt = f" adv_acc={adv_hit / max(adv_n, 1):.3f}" if adv is not None else ""
            adv_txt += f" clotho={clo_total / n_batches:.4f}" if clo is not None else ""
            adv_txt += f" fense={fen_total / n_batches:.4f}" if fen is not None else ""
            adv_txt += f" mix={mix_total / n_batches:.4f}" if mix is not None else ""
            adv_txt += f" triplet={tri_total / n_batches:.4f}" if tri is not None else ""
            adv_txt += f" spearman={sp_total / n_batches:.4f}" if sp is not None else ""
            adv_txt += (" q=" + ",".join(f"{g}:{v:.2f}" for g, v in sorted(dro_q.items()))) if dro is not None else ""
            adv_txt += f" kl={kl_total / n_batches:.4f}" if vib is not None else ""
            adv_txt += f" tight={tight_total / n_batches:.4f}" if tight is not None else ""
            log(f"  epoch {epoch:3d} loss={total / n_batches:.4f} early_SRCC={srcc:.4f} best={best:.4f}{adv_txt} "
                f"({time.time() - start:.1f}s)")
        stop = bad >= tc["patience"]
        if ckpt is not None:
            ckpt.state["current"] = {
                "fold": fold, "epoch": epoch, "stopped": stop, "model": model.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict() if sched is not None else None,
                "best": best, "best_state": best_state, "bad": bad, "rng": rng_state(),
                **({"ema": ema} if wa is not None else {}), **({"dro_q": dro_q} if dro is not None else {})}
            ckpt.save()
            ckpt.after_epoch(fold, epoch)
        if stop:
            log(f"  early stop at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    return model


def run(cfg, resume=False, overwrite=False, stop_after=None):
    """Train under cfg['protocol']. resume continues a checkpointed run; overwrite starts again."""
    device = resolve_device(cfg["device"])
    out_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    ckpt_dir = out_dir / "ckpt"
    if overwrite and ckpt_dir.exists():
        for f in ckpt_dir.iterdir():
            f.unlink()
    if (out_dir / "metrics.json").exists() and not ckpt_dir.exists() and not overwrite:
        raise RuntimeError(f"{out_dir} already holds results; use another run_name or --overwrite.")
    ckpt = RunCheckpoint(out_dir, cfg, resume=resume, stop_after=stop_after)
    if ckpt.state["done"]:
        log(f"{out_dir} is already complete; nothing to resume.")
        return json.loads((out_dir / "metrics.json").read_text())
    if not ckpt.resumed:
        atomic_write_text(out_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))
    store = FeatureStore(cfg["features_dir"], cfg["encoder"], ("train", "validation", "test"), tokens=cfg.get("tokens"),
                         pairs=cfg.get("pairs"))
    log(f"run={cfg['run_name']} protocol={cfg['protocol']} encoder={cfg['encoder']} device={device}"
        f"{' (resumed)' if ckpt.resumed else ''}")

    results, pooled = {}, {"y": [], "p": []}
    for fold, train_df, early_df, evals in PROTOCOLS[cfg["protocol"]](cfg["data_root"]):
        if fold in ckpt.state["folds"]:
            done = ckpt.state["folds"][fold]
            results.update(done["results"])
            pooled["y"].extend(done["pooled_y"])
            pooled["p"].extend(done["pooled_p"])
            log(f"fold {fold}: already finished, loaded from checkpoint")
            continue
        log(f"fold {fold}: train={len(train_df)} early_stop={len(early_df)}")
        model = fit_fold(cfg, store, train_df, early_df, device, fold=fold, ckpt=ckpt)
        # the listener branch is training-only; the saved model is the mean-score head
        atomic_torch_save({k: v for k, v in model.state_dict().items() if not k.startswith("listener.")},
                          out_dir / f"{fold}.pt")
        fold_results, fold_y, fold_p = {}, [], []
        for name, df in evals.items():
            p = predict(model, *_tensors(store, df, device))
            fold_results[name] = compute_metrics(df["score"], p)
            log(f"  {name}: {format_metrics(fold_results[name])}")
            if cfg["protocol"] == "logo" and name != f"heldout_{REAL_AUDIO_ID}":
                fold_y.extend(df["score"].astype(float).tolist())
                fold_p.extend(p.astype(float).tolist())
        results.update(fold_results)
        pooled["y"].extend(fold_y)
        pooled["p"].extend(fold_p)
        ckpt.state["folds"][fold] = {"results": fold_results, "pooled_y": fold_y, "pooled_p": fold_p}
        ckpt.state["current"] = None
        ckpt.save()

    if cfg["protocol"] == "logo" and pooled["y"]:
        # mean of per-generator SRCC shows within-generator ranking; pooled SRCC is closer to the leaderboard
        gen = [m["SRCC"] for k, m in results.items() if k != f"heldout_{REAL_AUDIO_ID}"]
        results["logo_mean_SRCC"] = float(np.mean(gen))
        results["logo_pooled"] = compute_metrics(pooled["y"], pooled["p"])
        log(f"LOGO (generators only) mean SRCC={results['logo_mean_SRCC']:.4f} "
            f"pooled: {format_metrics(results['logo_pooled'])}")

    atomic_write_text(out_dir / "metrics.json", json.dumps(results, indent=2))
    ckpt.state["done"] = True
    ckpt.save()
    log(f"saved to {out_dir}")
    return results


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:  # e.g. train.lr=3e-4
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)
    return cfg
