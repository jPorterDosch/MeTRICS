"""Per-frame causal streaming with an optional sliding KV cache, depth head
only: the loop the ONNX export wrapper (streamvggt/export/wrapper.py) bakes
in, shared by the KV-window validation (tests/kv_cache_window_validation.py)
and the depth-dropout experiment (src/scale_drift.py).

Matches MetricStreamVGGT.inference as the benchmark runs it: the
conditioning and the aggregator under bf16 autocast (dust3r's
loss_of_one_batch wraps the whole inference in it), the depth head in fp32.
"""

from __future__ import annotations

import numpy as np
import torch


def truncate_cache(past_kv: list, window: int) -> list:
    """Keep the last `window` frame slices of every block's (K, V)
    ([B, heads, n_frames, P, head_dim]; dim 2 is the frame axis), the slice
    the export wrapper applies to its cache outputs.

    Frame 0's K/V leave the cache once the stream exceeds `window`; VGGT-family
    camera and point heads anchor to frame 0, depth is per-frame and the most
    robust to that eviction (tests/kv_cache_window_validation.py measures it).
    StreamVGGT.inference(window=...) applies the same cut.
    """
    from streamvggt.models.streamvggt import truncate_kv

    return truncate_kv(past_kv, window)


@torch.no_grad()
def stream_depth(
    model,
    views: list[dict],
    window: int | None,
    amp: bool = True,
    scale_out: dict | None = None,
    anchor: int | None = None,
    probe: dict | None = None,
) -> np.ndarray:
    """[S, h, w] float32 depth, one frame at a time through the model's own
    aggregator and depth head, the cache cut to the last `window` frames after
    every step (None: unbounded, as StreamVGGT.inference). `model` is a
    StreamVGGT or a MetricStreamVGGT; each view's "img" is [1, 3, h, w] in
    [0, 1], and a MetricStreamVGGT reads its sparse depth from the view.
    A scale token is carried and applied as StreamVGGT.inference does: a
    recurrent one passes its state to the next frame, a factorised readout
    multiplies the depth.

    `scale_out`, when given, is filled with what the scale token held on every
    frame, [S] float64 each (NaN where the model has none): "readout_log",
    the readout head's log scale (the token's own estimate of the scene's
    scale, StreamVGGT.scale_log), "readout_log_sigma", the log sigma of a
    Gaussian readout or the standard deviation of a histogram one
    (StreamVGGT.scale_log_sigma), and "token_norm", the L2 norm of the newest
    frame's last-layer scale token. A histogram readout also gives
    "readout_probs", [S, K] float32, its bin probabilities on every frame
    (over the head's `centers`); None for any other model.

    `probe`: the sigma intervention, for a model that carries a belief
    with a spread (StreamVGGT.scale_belief_head: today a Gaussian, state
    [1, 2] of log scale and log sigma). {"frames": frames to probe,
    "deltas": what to add to the carried log sigma, "blank": the views with
    their depth withheld}. On each such frame, BESIDES the stream's own step
    and without touching its cache or state, the frame is run once per delta
    with its depth and once without: the carried mean, the cache and the
    image are the same in all of them. probe["rows"] gets (frame, delta,
    fed 1/0, readout log scale, carried log scale, carried log sigma before
    the delta, the log sigma of the state the frame was given: carried +
    delta for a Gaussian, what ScaleReadoutHead.widen reached for a
    histogram). What the measurement moves the readout by, against delta, is
    the gain the model gives a measurement as a function of its own sigma
    (scale_filters_eval.sigma_gain).

    `anchor`: index of a frame the window never evicts (it then holds that
    frame and the last `window - 1`, truncate_kv_anchored); None = plain."""
    from streamvggt.depth_cond import MetricStreamVGGT
    from streamvggt.models.streamvggt import truncate_kv_anchored

    metric = isinstance(model, MetricStreamVGGT)
    inner = model.model if metric else model
    past_kv = [None] * inner.aggregator.depth
    scale_prev = None
    anchor_at = None  # the anchor frame's index on the cache's frame axis
    out = []
    idx = inner.aggregator.scale_token_idx
    readouts = np.full(len(views), np.nan)
    sigmas = np.full(len(views), np.nan)
    norms = np.full(len(views), np.nan)
    probs = []  # a histogram readout's [K] bin probabilities, per frame

    def step(i, view, kv, state):
        """Frame i through the conditioning and the aggregator, on the cache
        `kv` (the aggregator writes its new slices into that list)."""
        images = view["img"][:, None]  # [1, 1, 3, h, w]
        token_feats, residuals = None, None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if metric and model.conditioner is not None:
                cond = model._route_conditioning([view], images)
                token_feats = cond["depth_token_feats"]
                if cond["depth_head_residuals"] is not None:
                    residuals = cond["depth_head_residuals"]["depth"]
            tokens, patch_start_idx, kv = inner.aggregator(
                images,
                past_key_values=kv,
                use_cache=True,
                past_frame_idx=i,
                injected_patch_feats=token_feats,
                scale_prev=state,
            )
        return images, tokens, patch_start_idx, kv, residuals

    if probe is not None:
        probe["rows"] = []
    for i, view in enumerate(views):
        if probe is not None and i in probe["frames"] and scale_prev is not None:
            head = getattr(inner, "scale_belief_head", lambda: None)()
            if head is None:
                raise ValueError("probe: the model carries no belief with a spread")
            for fed, shown in ((1, view), (0, probe["blank"][i])):
                for delta in probe["deltas"]:
                    state = head.widen(scale_prev, delta)
                    # a copy of the list: the stream's own cache stays as it is
                    tokens = step(i, shown, list(past_kv), state)[1]
                    probe["rows"].append(
                        (
                            i,
                            float(delta),
                            fed,
                            float(inner.scale_log(tokens)[0, -1]),
                            float(head.mean(scale_prev)[0]),
                            float(head.log_sigma(scale_prev)[0]),
                            float(head.log_sigma(state)[0]),
                        )
                    )
        images, tokens, patch_start_idx, past_kv, depth_residuals = step(
            i, view, past_kv, scale_prev
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            scale_prev = inner.scale_state(tokens)
        if depth_residuals is not None:
            depth_residuals = [r.float() for r in depth_residuals]
        depth, _ = inner.depth_head(
            [t.float() for t in tokens],
            images=images,
            patch_start_idx=patch_start_idx,
            depth_residuals=depth_residuals,
        )
        scale_log = inner.scale_log(tokens)
        depth = inner.apply_scale(depth, scale_log)
        if scale_log is not None:
            readouts[i] = float(scale_log[0, -1])
        log_sigma = inner.scale_log_sigma(tokens)
        if log_sigma is not None:
            sigmas[i] = float(log_sigma[0, -1])
        log_probs = inner.scale_log_probs(tokens) if scale_out is not None else None
        if log_probs is not None:
            probs.append(log_probs[0, -1].exp().float().cpu().numpy())
        if idx is not None:
            norms[i] = float(tokens[-1][0, -1, idx].float().norm())
        out.append(depth[0, 0, :, :, 0].float().cpu().numpy())
        if window is not None:
            if i == anchor:  # just appended: the newest slice
                anchor_at = next(kv[0].shape[2] for kv in past_kv if kv is not None) - 1
            past_kv, anchor_at = truncate_kv_anchored(past_kv, window, anchor_at)
    if scale_out is not None:
        scale_out["readout_log"] = readouts
        scale_out["readout_log_sigma"] = sigmas
        scale_out["token_norm"] = norms
        scale_out["readout_probs"] = np.stack(probs) if probs else None
    return np.stack(out)
