"""Training-side pieces of the scale token (config.ScaleTokenCfg): the readout
loss and the depth dropout that gives the token something to carry.

Kept out of sparse.py: the benchmark imports that module, and its results
record every file they import (eval.provenance.loaded_code).
"""

from __future__ import annotations

import math

import torch

from .config import DepthDropout, ScaleTarget

# quantile histogram over log depth: 1 mm .. 1 km in 0.005 log steps
_LOG_LO, _LOG_HI, _LOG_STEP = math.log(1e-3), math.log(1e3), 0.005
_NBINS = int(round((_LOG_HI - _LOG_LO) / _LOG_STEP))
# target -> (quantile of the log depth, over frames 0..t rather than frame t)
_QUANTILE = {
    ScaleTarget.MEDIAN_LOG: (0.5, True),
    ScaleTarget.FRAME_MEDIAN_LOG: (0.5, False),
    ScaleTarget.P90_LOG: (0.9, True),
}


def _gt_depth(view: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """([B, H, W] GT depth, [B, H, W] bool validity) of one view, the rule
    sparse.simulate_sparse_depth uses (depth > 0 and the view's valid_mask)."""
    depth = view["depthmap"]
    if depth.dim() == 4:  # [B, H, W, 1]
        depth = depth[..., 0]
    valid = depth > 0
    if "valid_mask" in view:
        valid = valid & view["valid_mask"].to(dtype=torch.bool, device=depth.device)
    return depth, valid


def oracle_log_scale(shape: torch.Tensor, view: dict) -> torch.Tensor:
    """[B] the log scale a frame's `shape` ([B, H, W, 1] or [B, H, W]) needs:
    the mean of log(GT / shape) over its GT-valid pixels, the s that leaves
    exp(s) x shape with no mean log error. NaN for a frame with no valid GT.
    No gradient: it is a target and a constant, never a way to move the shape."""
    with torch.no_grad():
        if shape.dim() == 4:
            shape = shape[..., 0]
        depth, valid = _gt_depth(view)
        depth, valid = depth.to(shape.device), valid.to(shape.device)
        ratio = torch.log(depth.float().clamp_min(1e-8)) - torch.log(
            shape.float().clamp_min(1e-8)
        )
        count = valid.flatten(1).sum(1)
        total = torch.where(valid, ratio, torch.zeros_like(ratio)).flatten(1).sum(1)
        mean = total / count.clamp(min=1)
        return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))


def scale_by_oracle(preds: list[dict], views: list[dict]) -> None:
    """ScaleTarget.ORACLE, in training: every prediction's "depth" becomes its
    shape at the oracle's scale, exp(sg(s*)) x shape, and "scale_target" its
    s* ([B], NaN without valid GT; such a frame keeps the readout's scale,
    detached, and has no pixel a depth loss could score). In place.

    The depth losses that follow then train the shape alone -- a wrong
    readout neither reaches them nor is reachable from them -- and the
    readout loss (scale_readout_loss) the scale alone. The model's real
    output, exp(readout) x shape, is what it returns in eval mode."""
    for pred, view in zip(preds, views, strict=True):
        shape = pred["depth_shape"]
        target = oracle_log_scale(shape, view)
        scale = torch.where(
            torch.isfinite(target), target, pred["scale_log"].detach().float()
        )
        pred["scale_target"] = target
        pred["depth"] = shape * torch.exp(scale)[:, None, None, None].to(shape.dtype)


def running_log_scale(
    views: list[dict], target: ScaleTarget = ScaleTarget.MEDIAN_LOG
) -> torch.Tensor:
    """[B, S] a log-scale statistic of the valid GT depth over frames 0..t:
    the scale of the scene the stream has shown so far (causal: frame t's
    target never reads a later frame). It settles as the clip goes on, the
    time-invariant part as opposed to the per-frame structure. NaN until a
    clip's first valid pixel. `target` picks the statistic (ScaleTarget): a
    quantile of the log depth (a histogram, exact to 0.005 in log space) over
    all valid pixels so far -- or, for FRAME_MEDIAN_LOG, of frame t alone --
    or the log of the mean depth."""
    target = ScaleTarget(target)
    if target is ScaleTarget.ORACLE:
        raise ValueError(
            "the oracle target is a property of a prediction, not of the views "
            "(oracle_log_scale)"
        )
    if target in _QUANTILE:
        return _log_quantile(views, *_QUANTILE[target])
    total, count, out = 0.0, 0, []
    for view in views:
        depth, valid = _gt_depth(view)
        total = (
            total
            + torch.where(valid, depth, torch.zeros_like(depth))
            .flatten(1)
            .sum(1)
            .double()
        )
        count = count + valid.flatten(1).sum(1)
        mean = total / count.clamp(min=1)
        out.append(
            torch.where(count > 0, mean.log(), torch.full_like(mean, float("nan")))
        )
    return torch.stack(out, dim=1)


def _log_quantile(views: list[dict], q: float, running: bool) -> torch.Tensor:
    """[B, S] the q-quantile of log GT depth over every valid pixel of frames
    0..t (`running`) or of frame t alone, from a per-clip histogram (exact to
    the bin width; a depth outside 1 mm .. 1 km lands in the end bins)."""
    hist, out = None, []
    for view in views:
        depth, valid = _gt_depth(view)
        B = depth.shape[0]
        if hist is None or not running:
            hist = torch.zeros(B, _NBINS, dtype=torch.float64, device=depth.device)
        logd = torch.log(depth.float().clamp(min=1e-6))
        idx = ((logd - _LOG_LO) / _LOG_STEP).floor().long().clamp(0, _NBINS - 1)
        for b in range(B):
            hist[b] += torch.bincount(idx[b][valid[b]], minlength=_NBINS).double()
        count = hist.sum(1)
        # first bin whose cumulative count reaches q of the total
        reached = hist.cumsum(1) >= (count * q).unsqueeze(1)
        q_bin = torch.where(
            reached, torch.arange(_NBINS, device=depth.device), _NBINS
        ).amin(1)
        # + 0.5: the bin's centre (q_bin is an index, unrelated to q)
        value = _LOG_LO + (q_bin.float() + 0.5) * _LOG_STEP
        out.append(torch.where(count > 0, value, torch.full_like(value, float("nan"))))
    return torch.stack(out, dim=1)


_HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def _readout_and_target(
    preds: list[dict], views: list[dict], target: ScaleTarget, first_frame: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """([B, len(preds)] readouts, their targets -- NaN where a frame has
    none) of one chunk of a clip; see scale_readout_loss."""
    s = torch.stack([p["scale_log"] for p in preds], dim=1)
    last = first_frame + len(preds)
    if ScaleTarget(target) is ScaleTarget.ORACLE:
        # each frame's own (scale_by_oracle wrote it); no earlier frame enters
        target = torch.stack([p["scale_target"] for p in preds], dim=1)
    else:
        target = running_log_scale(views[:last], target)[:, first_frame:]
    return s, target.to(device=s.device, dtype=s.dtype)


def two_hot(target: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """[N] targets -> [N, K] weights over the evenly spaced bin `centers`:
    each target's mass on its two nearest centres, split linearly, so the
    weighted mean of the centres is the target itself (a target outside the
    centres goes to the nearest end)."""
    K = centers.numel()
    width = (centers[-1] - centers[0]) / (K - 1)
    pos = ((target - centers[0]) / width).clamp(0, K - 1)
    low = pos.floor().clamp(max=K - 2).long()
    high_w = pos - low
    out = torch.zeros(target.numel(), K, dtype=target.dtype, device=target.device)
    out.scatter_(1, low[:, None], (1 - high_w)[:, None])
    out.scatter_add_(1, low[:, None] + 1, high_w[:, None])
    return out


def scale_readout_loss(
    preds: list[dict],
    views: list[dict],
    target: ScaleTarget = ScaleTarget.MEDIAN_LOG,
    first_frame: int = 0,
    nll: bool = False,
    centers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean |readout_t - target_t| over the frames and clips with a target
    (zero loss if none has one). `nll` (ScaleTokenCfg.sigma): the mean
    negative log likelihood of the target under the readout's Gaussian belief
    N(scale_log, exp(scale_log_sigma)^2) instead -- a proper score, least
    when the belief is the distribution of the target given what the model
    saw; it can be negative.

    `centers` (ScaleTokenCfg.bins; the head's [K] bin centres): the readout
    is a histogram, and the loss the cross entropy between the target's
    two_hot weights and the histogram (preds' scale_log_probs). It is least
    when the histogram is the distribution of the target given what the model
    saw, each target spread over its two nearest centres -- and that
    histogram's mean is the mean of the target exactly, so the point readout
    is not rounded to a bin. At least 0; 0.69 for a target halfway between
    two centres that the histogram has exactly.

    `views` is always the whole clip, from its frame 0. `preds` may cover only
    part of it (one chunk, train.bptt_chunk): the frames first_frame,
    first_frame + 1, ... The whole clip is needed either way, because frame
    t's target is a statistic of the GT depth of frames 0..t, so a chunk's
    targets depend on the frames before the chunk."""
    s, target = _readout_and_target(preds, views, target, first_frame)
    keep = torch.isfinite(target)
    if centers is not None:
        logp = torch.stack([p["scale_log_probs"] for p in preds], dim=1)
        if not keep.any():
            return logp.sum() * 0.0
        weights = two_hot(target[keep].float(), centers.to(logp))
        return -(weights * logp[keep]).sum(-1).mean()
    if not nll:
        if not keep.any():
            return s.sum() * 0.0
        return (s[keep] - target[keep]).abs().mean()
    log_sigma = torch.stack([p["scale_log_sigma"] for p in preds], dim=1)
    if not keep.any():
        return (s.sum() + log_sigma.sum()) * 0.0
    z = (target[keep] - s[keep]) * torch.exp(-log_sigma[keep])
    return (0.5 * z.square() + log_sigma[keep] + _HALF_LOG_2PI).mean()


def scale_temporal_loss(
    preds: list[dict],
    views: list[dict],
    target: ScaleTarget = ScaleTarget.MEDIAN_LOG,
    first_frame: int = 0,
    before: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """(loss, state for the next chunk). The loss is the mean over
    consecutive frames of |(s_t - s_{t-1}) - (target_t - target_{t-1})|: the
    readout must CHANGE from one frame to the next as its target does. The
    per-frame loss (scale_readout_loss) leaves a readout free to flicker
    around a steady target; with the oracle target no depth loss sees the
    readout either, so nothing else holds its frame-to-frame change.

    preds / views / first_frame as scale_readout_loss. `before`: what the
    previous chunk of the same clip returned, for the pair that straddles the
    two chunks (its readout is detached: the gradient of that pair goes to
    this chunk's frame only). A pair counts when both its frames have a
    target; zero loss if none does."""
    s, target = _readout_and_target(preds, views, target, first_frame)
    state = (s[:, -1].detach(), target[:, -1])
    if before is not None:
        s = torch.cat([before[0][:, None].to(s), s], dim=1)
        target = torch.cat([before[1][:, None].to(target), target], dim=1)
    diff = (s[:, 1:] - s[:, :-1]) - (target[:, 1:] - target[:, :-1])
    keep = torch.isfinite(diff)
    if not keep.any():
        return s.sum() * 0.0, state
    return diff[keep].abs().mean(), state


def withhold_depth_tail(
    views: list[dict], p: float, last_start: int | None = None
) -> int:
    """With probability `p` per clip, remove its sparse depth from a frame
    drawn uniformly in [1, min(last_start, S-1)] on (last_start None: [1, S-1]):
    zero depth and a zero validity mask, the
    model's "no measurement" (as scale_drift.py's dropout). Frame 0 always
    keeps its depth, so the scale has something to start from. In place;
    returns the number of clips cut. Uses the global torch RNG, like the
    sparse simulation."""
    S = len(views)
    if p <= 0 or S < 2 or "sparse_depth" not in views[0]:
        return 0
    B = views[0]["sparse_depth"].shape[0]
    device = views[0]["sparse_depth"].device
    cut = torch.rand(B, device=device) < p
    last = S - 1 if last_start is None else min(last_start, S - 1)
    start = torch.randint(1, last + 1, (B,), device=device)
    for t in range(1, S):
        drop = cut & (start <= t)  # [B]
        if not drop.any():
            continue
        view = views[t]
        keep = ~drop[:, None, None]
        view["sparse_depth"] = view["sparse_depth"] * keep
        view["sparse_depth_mask"] = view["sparse_depth_mask"] & keep
    return int(cut.sum())


def _fed_frames(
    kind: DepthDropout, S: int, last_start: int | None, device
) -> torch.Tensor:
    """[S] bool, the frames one cut clip keeps its sparse depth on. The draws
    scale with the clip length S; every kind feeds at least one frame and
    withholds at least one."""

    def draw(lo: int, hi: int) -> int:  # uniform in [lo, hi]
        return int(torch.randint(lo, hi + 1, (1,), device=device))

    t = torch.arange(S, device=device)
    if kind is DepthDropout.TAIL:
        return t < draw(1, S - 1 if last_start is None else min(last_start, S - 1))
    if kind is DepthDropout.LATE:  # at least half the clip follows the first depth
        return t >= draw(1, S // 2)
    if kind is DepthDropout.GAP:
        a = draw(1, max(1, S // 4))
        b = draw(a + S // 2, S - 1)
        return (t < a) | (t >= b)
    period = draw(min(4, S - 1), max(4, S // 2))
    offset = draw(0, min(period, S) - 1)
    return (t >= offset) & ((t - offset) % period < draw(1, max(1, period // 4)))


def withhold_depth(
    views: list[dict],
    p: float,
    kinds: list[DepthDropout],
    last_start: int | None = None,
    weights: list[float] | None = None,
) -> int:
    """With probability `p` per clip, remove its sparse depth on the frames a
    dropout shape drawn from `kinds` leaves unfed (zero depth and a zero mask,
    as withhold_depth_tail, which a TAIL-only list still is, draw for draw).
    `weights`: each kind's relative frequency (None: uniform). In place;
    returns the number of clips cut."""
    kinds = [DepthDropout(k) for k in kinds]
    if kinds == [DepthDropout.TAIL]:
        return withhold_depth_tail(views, p, last_start)
    S = len(views)
    if p <= 0 or "sparse_depth" not in views[0]:
        return 0
    if S < 4:
        raise ValueError(
            f"depth dropout kinds {kinds} need clips of >= 4 frames, got {S}"
        )
    B = views[0]["sparse_depth"].shape[0]
    device = views[0]["sparse_depth"].device
    cut = torch.rand(B, device=device) < p
    fed = torch.ones(B, S, dtype=torch.bool, device=device)
    freq = torch.tensor(
        weights or [1.0] * len(kinds), dtype=torch.float32, device=device
    )
    for b in cut.nonzero().flatten().tolist():
        kind = kinds[int(torch.multinomial(freq, 1))]
        fed[b] = _fed_frames(kind, S, last_start, device)
    for t, view in enumerate(views):
        keep = fed[:, t, None, None]
        if keep.all():
            continue
        view["sparse_depth"] = view["sparse_depth"] * keep
        view["sparse_depth_mask"] = view["sparse_depth_mask"] & keep
    return int(cut.sum())
