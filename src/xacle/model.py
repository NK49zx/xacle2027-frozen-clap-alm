"""Score heads on top of frozen embeddings, plus losses.

All heads predict on the baseline's normalised scale z = (score - 5) / 5.
Use to_norm / from_norm to convert targets and predictions.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCORE_MID, SCORE_SCALE = 5.0, 5.0


def to_norm(score):
    return (score - SCORE_MID) / SCORE_SCALE


def from_norm(z):
    return z * SCORE_SCALE + SCORE_MID


N_SOURCES = 9  # model_id 0 (natural audio) and generators 1-8


class GradReverse(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by -lam in the backward pass."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class SourceAdversary(nn.Module):
    """Predicts the audio source (model_id) from the head's hidden layer, for adversarial training.

    The output size is fixed at N_SOURCES, so the state dict does not depend on the LOGO fold;
    sources absent from a fold's training rows simply never appear as targets.
    """

    def __init__(self, d_in, hidden=256, dropout=0.0):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, N_SOURCES))
        else:
            self.net = nn.Linear(d_in, N_SOURCES)

    def forward(self, h, lam):
        return self.net(GradReverse.apply(h, lam))


class ListenerBranch(nn.Module):
    """Predicts one listener's deviation from the mean score (MBNet / LDNet style, Phase 2, P2.4).

    Input: the head's hidden layer and a learned listener embedding. Used in training only; the
    submitted model predicts the mean score, which is what an average (unseen) listener gives.
    The last layer starts at zero, so at the start every listener's prediction equals the mean.
    """

    def __init__(self, d_in, n_listeners, dim=32, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_listeners, dim)
        self.net = nn.Sequential(nn.Linear(d_in + dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, lid):
        return self.net(torch.cat([h, self.emb(lid)], dim=-1)).squeeze(-1)


class OfficialHead(nn.Module):
    """Exact copy of the XACLE 2027 baseline head (projector + score predictor).

    Submodule names match the official checkpoint, so released weights load with strict=True.
    adversary (dict or None): adds a SourceAdversary on the hidden layer (Phase 2, P2.1). Without it
    the module is unchanged from the baseline.
    listener (dict or None) with n_listeners: adds a ListenerBranch for training on single ratings
    (P2.4). The branch needs the training listener count, so it is built only when n_listeners is
    given (by train.fit_fold); saved fold weights leave it out, and scripts load them without it.
    cosine (list of ints or None): sizes of the encoder parts of a joined input (P2.10), e.g. [768, 512, 1024]
    for m2d_clap+laion_clap+finelap. Each part's audio-text cosine similarity (the encoder's zero-shot
    match score) is appended to the projector input. Each part must have the same audio and text size.
    match (dict or None, needs cosine; literature candidate L3): more matching inputs per encoder part, computed
    on the part's unit vectors. l1: true appends the L1 distance divided by sqrt(part size). prod_dim: n > 0
    appends a learned n-d projection of the element-wise product scaled by the part size (its mean over a
    part is the cosine), a diagonal bilinear term. Without it the module is unchanged.
    pair_features (int, G5): number of pair-level scalar inputs (FeatureStore pairs, e.g. the Qwen2.5-Omni
    zero-shot score), appended to the projector input after the cosines; forward then takes them as a third
    argument. With 0 the module is unchanged.
    soft_bins (int, literature candidate L2, G6): score as a distribution over soft_bins equally spaced score
    values from 0 to 10; the prediction is its expected value (so it stays in 0-10). A new linear layer gives
    the bin logits; score_predictor is kept (unused) so the other weights start as without it. With 0 the
    module is unchanged.
    vib (dict or None, literature candidate M7, InfoRM): {latent: n}. The score comes from a variational
    information bottleneck on the hidden layer, as in InfoRM's released code (model_inform.py): a linear map
    (no bias) gives mu and log-variance of an n-d latent, training decodes mu + std * eps, evaluation decodes
    mu, and a linear decoder (no bias) gives the score. last_kl holds the KL term of the latest forward call
    (InfoRM's form: KL of the per-row means of mu and log-variance against N(0, 1)). With None the module is
    unchanged.
    """

    def __init__(self, d_audio, d_text, hidden_dim=1024, output_dim=256, dropout=0.3, normalize=True,
                 adversary=None, listener=None, n_listeners=None, cosine=None, match=None, pair_features=0,
                 soft_bins=0, vib=None, **_):
        super().__init__()
        self.normalize = normalize
        self.pair_features = int(pair_features or 0)
        self.cosine = list(cosine) if cosine else None
        if self.cosine and not (sum(self.cosine) == d_audio == d_text):
            raise ValueError(f"cosine parts {self.cosine} do not match audio / text sizes {d_audio} / {d_text}")
        match = match or {}
        if match and not self.cosine:
            raise ValueError("head.match needs head.cosine (the encoder part sizes)")
        self.match_l1, prod_dim = bool(match.get("l1", False)), int(match.get("prod_dim", 0))
        n_extra = len(self.cosine or []) * (2 if self.match_l1 else 1) + prod_dim + self.pair_features
        self.projector = nn.Module()
        self.projector.net = nn.Sequential(
            nn.Linear(d_audio + d_text + n_extra, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.ReLU(),
        )
        self.score_predictor = nn.Module()
        self.score_predictor.linear = nn.Linear(output_dim, 1)
        if adversary:
            self.adversary = SourceAdversary(output_dim, **adversary)
        if listener and n_listeners:
            self.listener = ListenerBranch(output_dim, n_listeners, **listener)
        # built last, so the other modules get the same initial weights for a seed as without it
        if prod_dim:
            self.match_prod = nn.Linear(d_audio, prod_dim)
        self.soft_bins = int(soft_bins or 0)
        if self.soft_bins:
            if self.soft_bins < 2:
                raise ValueError("head.soft_bins must be at least 2")
            self.soft = nn.Linear(output_dim, self.soft_bins)
            self.register_buffer("soft_centers", torch.linspace(-1.0, 1.0, self.soft_bins), persistent=False)
        self.vib_latent = int((vib or {}).get("latent", 0))
        if self.vib_latent:
            if self.soft_bins:
                raise ValueError("head.vib cannot be combined with head.soft_bins")
            self.vib_enc = nn.Linear(output_dim, 2 * self.vib_latent, bias=False)
            self.vib_dec = nn.Linear(self.vib_latent, 1, bias=False)
        self.last_kl = None

    def _match_inputs(self, a, t):
        """L1 distances (one per part) and the projected scaled product, on each part's unit vectors."""
        pa = [F.normalize(x, dim=-1) for x in a.split(self.cosine, -1)]
        pt = [F.normalize(x, dim=-1) for x in t.split(self.cosine, -1)]
        out = []
        if self.match_l1:
            out.append(torch.stack([(x - y).abs().sum(-1) / d ** 0.5 for x, y, d in zip(pa, pt, self.cosine)], -1))
        if hasattr(self, "match_prod"):
            out.append(self.match_prod(torch.cat([x * y * d for x, y, d in zip(pa, pt, self.cosine)], -1)))
        return out

    def hidden(self, a, t, s=None):
        a, t = a.float(), t.float()
        extra = []
        if self.cosine:
            extra = [torch.stack([F.cosine_similarity(pa, pt, dim=-1) for pa, pt in
                                  zip(a.split(self.cosine, -1), t.split(self.cosine, -1))], dim=-1)]
            if self.match_l1 or hasattr(self, "match_prod"):
                extra += self._match_inputs(a, t)
        if self.pair_features:
            if s is None or s.shape[-1] != self.pair_features:
                raise ValueError(f"the head needs {self.pair_features} pair features (config 'pairs')")
            extra.append(s.float())
        elif s is not None:
            raise ValueError("pair features given to a head built without head.pair_features")
        if self.normalize:
            a, t = F.normalize(a, dim=-1), F.normalize(t, dim=-1)
        return self.projector.net(torch.cat([a, t, *extra], dim=-1))

    def forward(self, a, t, s=None):
        if self.soft_bins:
            return self.forward_soft(a, t, s)[0]
        if self.vib_latent:
            return self._vib(self.hidden(a, t, s))
        return self.score_predictor.linear(self.hidden(a, t, s)).squeeze(-1)

    def _vib(self, h):
        """M7: score through the bottleneck; sets last_kl (InfoRM's kl_divergence on per-row means)."""
        enc = self.vib_enc(h)
        mu, logvar = enc[:, :self.vib_latent], enc[:, self.vib_latent:]
        z = mu + logvar.div(2).exp() * torch.randn_like(mu) if self.training else mu
        m, lv = mu.mean(-1), logvar.mean(-1)
        self.last_kl = (-0.5 * (1 + lv - m.pow(2) - lv.exp())).mean()
        return self.vib_dec(z).squeeze(-1)

    def forward_soft(self, a, t, s=None):
        """Expected score (normalised scale) and the bin logits (L2)."""
        logits = self.soft(self.hidden(a, t, s))
        return torch.softmax(logits, -1) @ self.soft_centers, logits

    def score_matrix(self, a, t):
        """Scores of every (audio i, text j) combination, shape (len(a), len(t)) (P2.6).

        Equals forward() on all pairs. The first projector layer is linear, so it is applied to each audio
        row and each text row once; only the cosine inputs and the later layers run on all pairs.
        """
        if self.match_l1 or hasattr(self, "match_prod"):
            raise ValueError("score_matrix does not support head.match")
        if self.pair_features:
            raise ValueError("score_matrix does not support pair features (they exist for the given pairs only)")
        if self.soft_bins:
            raise ValueError("score_matrix does not support head.soft_bins")
        if self.vib_latent:
            raise ValueError("score_matrix does not support head.vib")
        a, t = a.float(), t.float()
        lin, da, dt = self.projector.net[0], a.shape[-1], t.shape[-1]
        if self.cosine:
            cos = torch.stack([F.normalize(pa, dim=-1) @ F.normalize(pt, dim=-1).T for pa, pt in
                               zip(a.split(self.cosine, -1), t.split(self.cosine, -1))], dim=-1)
        if self.normalize:
            a, t = F.normalize(a, dim=-1), F.normalize(t, dim=-1)
        w = lin.weight
        x = (a @ w[:, :da].T)[:, None] + (t @ w[:, da:da + dt].T)[None] + lin.bias
        if self.cosine:
            x = x + cos @ w[:, da + dt:].T
        return self.score_predictor.linear(self.projector.net[1:](x)).squeeze(-1)

    def forward_adv(self, a, t, lam):
        """Score and source logits; the source gradient reaches the projector reversed and scaled by lam."""
        h = self.hidden(a, t)
        return self.score_predictor.linear(h).squeeze(-1), self.adversary(h, lam)

    def forward_listener(self, a, t, lid, mask):
        """Mean score per clip, and each listener's score for the (clip, listener) slots in mask.

        lid, mask: (batch, max ratings per clip); padded slots have mask False.
        """
        h = self.hidden(a, t)
        pred = self.score_predictor.linear(h).squeeze(-1)
        rows = mask.nonzero(as_tuple=True)[0]
        return pred, pred[rows] + self.listener(h[rows], lid[mask])


class TokenXAttnHead(nn.Module):
    """Cross-attention between audio frames and caption tokens, added to the baseline head (Phase 2, P2.5).

    Inputs: pooled CLAP embeddings a, t (as in OfficialHead) and ids (batch, 2), the row of each clip in
    the token bank (audio frame sequence, caption token sequence). Caption tokens attend to audio frames
    and audio frames attend to caption tokens; both are mean-pooled into cross features.
    fusion 'concat' (first P2.5 run): cross features are joined to [a, t] before the baseline MLP.
    fusion 'gated': the baseline MLP is built first, exactly as in OfficialHead, and the cross features are
    added to its first layer through their own linear map times a learned scalar gate (start gate_init).
    With gate_init 0 the head starts as the same function as OfficialHead with the same seed.
    x_dropout: dropout on the cross features. The bank is set with set_bank and is not saved with the weights.
    """

    def __init__(self, d_audio, d_text, d_tok=768, d_model=128, heads=4, hidden_dim=1024, output_dim=256,
                 dropout=0.3, attn_dropout=0.1, normalize=True, fusion="concat", gate_init=0.0, x_dropout=0.0, **_):
        super().__init__()
        self.normalize, self.fusion = normalize, fusion
        if fusion not in ("concat", "gated"):
            raise ValueError(f"unknown fusion {fusion!r}")
        # construction order fixes the initial weights for a seed: 'gated' builds the baseline MLP first, as
        # OfficialHead does; 'concat' keeps the order of the first P2.5 run so that run stays reproducible
        if fusion == "gated":
            self._build_mlp(d_audio + d_text, hidden_dim, output_dim, dropout)
        self.a_in = nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d_model))
        self.t_in = nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d_model))
        self.t2a = nn.MultiheadAttention(d_model, heads, dropout=attn_dropout, batch_first=True)
        self.a2t = nn.MultiheadAttention(d_model, heads, dropout=attn_dropout, batch_first=True)
        self.x_norm = nn.LayerNorm(2 * d_model)
        self.x_drop = nn.Dropout(x_dropout)
        if fusion == "gated":
            self.x_proj = nn.Linear(2 * d_model, hidden_dim, bias=False)
            self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        else:
            self._build_mlp(d_audio + d_text + 2 * d_model, hidden_dim, output_dim, dropout)
        for name in ("bank_audio", "bank_text", "bank_mask"):
            self.register_buffer(name, torch.empty(0), persistent=False)

    def _build_mlp(self, d_in, hidden_dim, output_dim, dropout):
        self.projector = nn.Module()
        self.projector.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.ReLU(),
        )
        self.score_predictor = nn.Module()
        self.score_predictor.linear = nn.Linear(output_dim, 1)

    def block_parameters(self):
        """Parameters of the new token block (everything except the baseline MLP), for a separate learning rate."""
        base = {id(p) for m in (self.projector, self.score_predictor) for p in m.parameters()}
        return [p for p in self.parameters() if id(p) not in base]

    def set_bank(self, audio, text, mask):
        """audio (n_clips, 1+T, d_tok), text (n_captions, 1+L, d_tok): row 0 is the pooled embedding, unused here."""
        self.bank_audio, self.bank_text, self.bank_mask = audio, text, mask

    def cross(self, ids):
        if self.bank_audio.numel() == 0:
            raise RuntimeError("TokenXAttnHead needs set_bank() before use")
        au = self.a_in(self.bank_audio[ids[:, 0], 1:].float())
        tx = self.t_in(self.bank_text[ids[:, 1], 1:].float())
        m = self.bank_mask[ids[:, 1]]
        x1, _ = self.t2a(tx, au, au, need_weights=False)
        x1 = (x1 * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        x2, _ = self.a2t(au, tx, tx, key_padding_mask=~m, need_weights=False)
        return self.x_drop(self.x_norm(torch.cat([x1, x2.mean(1)], dim=-1)))

    def hidden(self, a, t, ids):
        if self.normalize:
            a, t = F.normalize(a.float(), dim=-1), F.normalize(t.float(), dim=-1)
        net = self.projector.net
        if self.fusion == "concat":
            return net(torch.cat([a, t, self.cross(ids)], dim=-1))
        return net[1:](net[0](torch.cat([a, t], dim=-1)) + self.gate * self.x_proj(self.cross(ids)))

    def forward(self, a, t, ids):
        return self.score_predictor.linear(self.hidden(a, t, ids)).squeeze(-1)


class ConcatHead(nn.Module):
    """Simple variant: concatenate audio and text embeddings, two FC layers."""

    def __init__(self, d_audio, d_text, hidden=256, dropout=0.1, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_audio + d_text, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, a, t):
        return self.net(torch.cat([a, t], dim=-1)).squeeze(-1)


class InteractionHead(nn.Module):
    """Project both modalities to a shared size, then use [a, t, a*t, |a-t|] features."""

    def __init__(self, d_audio, d_text, d_proj=256, hidden=256, dropout=0.1, **_):
        super().__init__()
        self.pa = nn.Linear(d_audio, d_proj)
        self.pt = nn.Linear(d_text, d_proj)
        self.net = nn.Sequential(
            nn.Linear(4 * d_proj, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, a, t):
        a, t = F.normalize(self.pa(a), dim=-1), F.normalize(self.pt(t), dim=-1)
        return self.net(torch.cat([a, t, a * t, (a - t).abs()], dim=-1)).squeeze(-1)


HEADS = {"official": OfficialHead, "concat": ConcatHead, "interaction": InteractionHead,
         "token_xattn": TokenXAttnHead}


def build_head(cfg, d_audio, d_text):
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    return HEADS[cfg["type"]](d_audio, d_text, **kwargs)


def load_official_checkpoint(head, path):
    """Load the baseline's head-only checkpoint (format_version 1) into an OfficialHead."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format_version") != 1:
        raise ValueError(f"Unsupported checkpoint format: {ckpt.get('format_version')}")
    head.projector.load_state_dict(ckpt["projector"], strict=True)
    head.score_predictor.load_state_dict(ckpt["score_predictor"], strict=True)
    return head


# ---------------------------------------------------------------- losses

# Score bins used by the baseline for class-balanced weights: (-1,1], (1,2], ..., (9,10]
CBL_BINS = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def bin_counts(scores):
    """Per-sample count of samples in the same score bin (the baseline's num_class)."""
    idx = np.digitize(scores, CBL_BINS[1:-1], right=True)
    counts = np.bincount(idx, minlength=len(CBL_BINS) - 1)
    return counts[idx]


def _cbl_weights(num_class, beta):
    w = (1 - beta) / (1 - torch.pow(torch.as_tensor(beta, dtype=torch.float32), num_class.float()))
    return w / w.sum()


def clipped_mse(pred, y, num_class, tau=0.25, beta=0.99, cbl=True, mode="utt"):
    """Port of the baseline ClippedMSELoss (mode='utt'): squared errors below tau are ignored.

    Faithful to a quirk in the official code: the class-balanced weights have shape (B, 1) and the
    losses (B,), so they broadcast to (B, B). Because the weights sum to 1, the result equals the
    unweighted clipped MSE divided by the batch size; no per-class balancing happens in this term.
    """
    loss = (pred - y) ** 2
    keep = (pred - y).abs() > tau
    if cbl:
        loss = loss * _cbl_weights(num_class, beta).unsqueeze(1)
    return (keep * loss).mean()


def contrastive(pred, y, num_class, margin=0.1, beta=0.99, cbl=True):
    """Port of the baseline ContrastiveLoss: pairwise score differences should match, up to a margin."""
    gt_diff = y[:, None] - y[None, :]
    pred_diff = pred[:, None] - pred[None, :]
    loss = torch.clamp((pred_diff - gt_diff).abs() - margin, min=0.0)
    if cbl:
        w = _cbl_weights(num_class, beta)
        loss = loss * torch.outer(w, w).sqrt()
    return loss.mean() / 2


def official_loss(pred, y, num_class, cfg):
    """Baseline objective: w0 * clipped MSE + w1 * contrastive, both class-balanced."""
    w0, w1 = cfg["loss_weights"]
    return (w0 * clipped_mse(pred, y, num_class, **cfg["clipped_mse"])
            + w1 * contrastive(pred, y, num_class, **cfg["contrastive"]))


def soft_label_targets(y, n_bins, sigma):
    """Gaussian-smoothed score distribution over n_bins values from 0 to 10 (L2).

    y: normalised scores; sigma in score points. Each row sums to 1 and peaks at the bin nearest the score.
    """
    centers = torch.linspace(0.0, 10.0, n_bins, device=y.device)
    d = from_norm(y)[:, None] - centers[None, :]
    return torch.softmax(-d ** 2 / (2 * sigma ** 2), -1)


def soft_label_loss(logits, y, sigma):
    """Cross-entropy between the predicted bin distribution and the smoothed target (L2)."""
    target = soft_label_targets(y, logits.shape[-1], sigma)
    return -(target * F.log_softmax(logits, -1)).sum(-1).mean()


def mix_margin_loss(s_orig, s_mix, s_unrel, margin=0.1):
    """X4 ordering loss: caption with its own clip > with the mixed clip > with the other clip alone.

    Hinge on both orderings, margin in normalised units (0.1 = 0.5 points). No numeric score target.
    """
    return (torch.clamp(margin - (s_orig - s_mix), min=0.0) + torch.clamp(margin - (s_mix - s_unrel), min=0.0)).mean()


def score_triplet_loss(h, y, margin=0.1):
    """M2 (SCOREQ, Ragano et al., NeurIPS 2024): batch-all triplet loss for regression on hidden states.

    Every distinct (anchor i, positive j, negative k) with |y_i - y_j| < |y_i - y_k| is a valid triplet; the hinge
    max(0, d(i, j) - d(i, k) + margin) on Euclidean distances of the L2-normalised hidden states is averaged over
    the valid triplets that are not already satisfied (SCOREQ removes the easy ones). Uses the batch's human
    scores only; no new targets.
    """
    z = F.normalize(h.float(), dim=-1)
    d = torch.cdist(z, z)
    dy = (y[:, None] - y[None, :]).abs()
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool, device=y.device)
    distinct = ~eye[:, :, None] & ~eye[:, None, :] & ~eye[None, :, :]
    valid = (dy[:, :, None] < dy[:, None, :]) & distinct
    hinge = torch.clamp(d[:, :, None] - d[:, None, :] + margin, min=0.0)
    active = valid & (hinge > 0)
    if not active.any():
        return h.sum() * 0.0
    return hinge[active].mean()


def _sinkhorn(cost, eps=0.1, n_iter=100):
    """Entropic OT plan between uniform marginals (log-domain Sinkhorn, as POT's ot.sinkhorn with reg eps)."""
    n = cost.shape[0]
    log_mu = torch.full((n,), -float(np.log(n)), dtype=cost.dtype, device=cost.device)
    k = -cost / eps
    f = torch.zeros_like(log_mu)
    g = torch.zeros_like(log_mu)
    for _ in range(n_iter):
        f = eps * (log_mu - torch.logsumexp(k + g[None, :] / eps, dim=1))
        g = eps * (log_mu - torch.logsumexp(k + f[:, None] / eps, dim=0))
    return torch.exp(k + f[:, None] / eps + g[None, :] / eps)


def ot_tightness_loss(h, y, eps=0.1, n_iter=30):
    """M9 (Zhang, Yan, Yao, ICLR 2025; released ICLR25_OT.py TOT): |<C_z, T_y> - <C_z, T_z>|.

    C_z: Euclidean distances of the hidden states, scaled by their mean norm; C_y: target distances divided by
    their maximum; both get +999 on the diagonal (no self-transport); T: entropic OT plans (Sinkhorn, reg eps)
    between uniform marginals. Deviation from the released code (where POT's torch backend also differentiates
    T_z's Sinkhorn iterations): T_z is treated as a constant (envelope approximation: the gradient of the OT cost
    with respect to C_z at the optimum is T_z), which keeps training about as fast as without the term
    (2.3x slower with the full gradient in a 2-epoch smoke run). The gradient flows through C_z. Uses the rows'
    human scores only.
    """
    z = h.float() / h.float().norm(dim=-1).mean().clamp(min=1e-8)
    c_z = torch.cdist(z, z)
    diag = torch.eye(len(y), device=y.device, dtype=c_z.dtype) * 999.0
    c_y = (y[:, None] - y[None, :]).abs().to(c_z.dtype)
    c_y = c_y / c_y.max().clamp(min=1e-8) + diag
    c_z = c_z + diag
    with torch.no_grad():
        t_y, t_z = _sinkhorn(c_y, eps, n_iter), _sinkhorn(c_z, eps, n_iter)
    return (c_z * t_y).sum().sub((c_z * t_z).sum()).abs()


def soft_spearman_loss(pred, y, tau=0.1):
    """M3 (literature_probe_2026-11-07; after Blondel et al., ICML 2020): 1 - Pearson correlation between soft ranks
    of the predictions and the ranks of the human scores within the batch.

    Soft rank r_i = sum_j sigmoid((pred_i - pred_j) / tau) (pairwise sigmoid relaxation; Blondel et al. use a
    projection onto the permutahedron instead, which needs a compiled package; both tend to the hard rank as
    tau -> 0). tau is in normalised units (0.1 = 0.5 points). Target ranks are average ranks (ties share a rank).
    Uses the batch's human scores only; no new targets.
    """
    p = pred.float()
    r_p = torch.sigmoid((p[:, None] - p[None, :]) / tau).sum(1)
    yy = y.float()
    r_y = (yy[:, None] > yy[None, :]).float().sum(1) + 0.5 * (yy[:, None] == yy[None, :]).float().sum(1)
    a, b = r_p - r_p.mean(), r_y - r_y.mean()
    if b.norm() < 1e-8:
        return pred.sum() * 0.0
    return 1.0 - (a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-8)


def pairwise_rank_loss(pred, y):
    """Logistic loss on all ordered pairs in the batch; targets SRCC more directly than MSE."""
    dp = pred[:, None] - pred[None, :]
    dy = y[:, None] - y[None, :]
    mask = dy.abs() > 1e-6
    if not mask.any():
        return pred.sum() * 0.0
    return F.softplus(-torch.sign(dy) * dp)[mask].mean()


def caption_pair_loss(pred, y, group, kind="diff", margin=0.1):
    """Pairwise loss over clips that share a caption (Phase 2, P2.2).

    Clips with the same caption differ only in the audio, so these pairs reward judging the match.
    kind 'diff': the baseline contrastive form, |pred diff - true diff| beyond a margin, unweighted.
    kind 'rank': logistic loss on the order of each pair; tied pairs are skipped.
    """
    i, j = torch.triu_indices(len(pred), len(pred), offset=1, device=pred.device)
    same = group[i] == group[j]
    i, j = i[same], j[same]
    dp, dy = pred[i] - pred[j], y[i] - y[j]
    if kind == "diff":
        loss = torch.clamp((dp - dy).abs() - margin, min=0.0)
    else:
        keep = dy.abs() > 1e-6
        loss = F.softplus(-torch.sign(dy[keep]) * dp[keep])
    if loss.numel() == 0:
        return pred.sum() * 0.0
    return loss.mean()


def fense_margin_loss(score_a, score_b, label, margin=0.1):
    """Hinge loss on human caption preferences (X7): the preferred caption must score at least margin higher.

    label +1: caption a was preferred, -1: caption b. margin is in normalised score units (0.1 = 0.5 points).
    Pairs already ordered by the margin give no gradient; there is no numeric score target.
    """
    return torch.clamp(margin - label * (score_a - score_b), min=0.0).mean()


def clotho_infonce(scores, temperature=0.1):
    """Symmetric InfoNCE on a square score matrix whose diagonal holds the matching pairs (P2.6).

    Each clip's own caption must score above the other captions in the batch, and each caption's own clip
    above the other clips. Only the order of scores is trained; there is no numeric score target.
    """
    logits = scores / temperature
    target = torch.arange(len(scores), device=scores.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
