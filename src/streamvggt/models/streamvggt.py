import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from streamvggt.models.aggregator import Aggregator
from streamvggt.heads.camera_head import CameraHead
from streamvggt.heads.dpt_head import DPTHead
from streamvggt.heads.track_head import TrackHead
from transformers.file_utils import ModelOutput
from typing import Optional, List
from dataclasses import dataclass

@dataclass
class StreamVGGTOutput(ModelOutput):
    ress: Optional[List[dict]] = None
    views: Optional[torch.Tensor] = None

class StreamCarry:
    """The state a stream hands from one chunk to the next
    (StreamVGGT.inference's `carry`): the KV cache and the scale state, both
    detached. A plain object, not a dict: DistributedDataParallel rebuilds a
    dict argument on its way to forward(), and the state written into the
    copy would be lost."""

    def __init__(self):
        self.past_kv = None  # None: the stream has not started
        self.scale_prev = None


class ScaleReadoutHead(nn.Module):
    """[..., 2C] last-layer scale token -> [...] log scale. The last layer is
    zero-init, so the readout starts at 0: a factorised output starts as the
    depth head's own (of the model WITH the token, which the extra token has
    already moved slightly off the pretrained one).

    `sigma`: a second output, the log of the standard deviation of a Gaussian
    belief over the log scale whose mean is the first (belief). It starts at
    0 too: sigma = 1, a belief as wide as the scales of a room and a street
    are apart. forward() stays the log scale alone.

    `bins`: K > 0 makes the belief a histogram over the log scale instead: K
    outputs, the logits of K fixed bins whose centres are evenly spaced over
    `scale_range`. The belief is their softmax, the log scale its mean.
    Zero-init gives the uniform histogram, whose mean is the middle of
    `scale_range`: 0 for the default, as the other heads start. Unlike a Gaussian it can hold two scales at once
    (a room and the street outside its window) or a skewed belief.

    `sigma_range`: log sigma is kept in a range a loss cannot run away in.
    The bounds are soft: a hard clamp has no gradient outside its range, so a
    sigma driven past a bound would stay there. Both ranges are the run's
    (ScaleTokenCfg.log_sigma_range / log_scale_range)."""

    def __init__(
        self,
        dim_in: int,
        hidden: int = 256,
        sigma: bool = False,
        bins: int = 0,
        scale_range: tuple[float, float] = (-4.0, 4.0),
        sigma_range: tuple[float, float] = (-9.2, 5.0),
    ):
        super().__init__()
        self.scale_range = tuple(scale_range)
        self.sigma_range = tuple(sigma_range)
        if sigma and bins:
            raise ValueError("a readout is a Gaussian (sigma) or a histogram (bins), not both")
        if bins == 1 or bins < 0:
            raise ValueError(f"a histogram needs at least 2 bins, got {bins}")
        self.bins = bins
        self.outputs = bins or (2 if sigma else 1)
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden), nn.GELU(), nn.Linear(hidden, self.outputs)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if bins:
            # not in the state dict: fixed by `bins` and `scale_range`
            self.register_buffer("centers", torch.linspace(*self.scale_range, bins), persistent=False)

    @property
    def bin_width(self) -> float:
        lo, hi = self.scale_range
        return (hi - lo) / (self.bins - 1)

    def log_probs(self, token: torch.Tensor) -> torch.Tensor:
        """[..., K] log of the histogram's bin probabilities (histogram head
        only): what its loss reads (scale_token.scale_readout_loss)."""
        # in fp32 whatever the caller's autocast: bf16 logits would move the
        # mean of a sharp histogram by a visible share of a bin
        with torch.autocast(token.device.type, enabled=False):
            return F.log_softmax(self.net(token.float()), dim=-1)

    def belief(self, token: torch.Tensor) -> torch.Tensor:
        """[..., outputs], the state a carried readout hands to the next
        frame: the log scale; with `sigma`, then log sigma; with `bins`, the K
        bin probabilities instead."""
        if self.bins:
            return self.log_probs(token).exp()
        out = self.net(token.float())
        if self.outputs == 1:
            return out
        lo, hi = self.sigma_range
        log_sigma = lo + F.softplus(out[..., 1:] - lo)
        log_sigma = hi - F.softplus(hi - log_sigma)
        return torch.cat([out[..., :1], log_sigma], dim=-1)

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        if self.bins:
            return self.mean(self.belief(token))
        return self.net(token.float())[..., 0]

    def mean(self, state: torch.Tensor) -> torch.Tensor:
        """[...] the log scale a belief() `state` says: the point readout."""
        if self.bins:
            return (state * self.centers).sum(-1)
        return state[..., 0]

    def log_sigma(self, state: torch.Tensor) -> Optional[torch.Tensor]:
        """[...] log of the standard deviation of a belief() `state`; None
        for a head whose state is the log scale alone. The one place that
        knows where the spread of the belief sits in the state: callers ask,
        they do not index.

        A histogram's is that of its density: a bin's mass is spread as a
        triangle reaching the two neighbouring centres (what the two-hot loss
        trains it as), variance bin_width^2 / 6, so all the mass in one bin
        is a sigma of 0.41 bins, not 0."""
        if self.bins:
            mean = self.mean(state).unsqueeze(-1)
            var = (state * (self.centers - mean).square()).sum(-1)
            return 0.5 * torch.log(var + self.bin_width**2 / 6.0)
        return state[..., 1] if self.outputs == 2 else None

    def widen(self, state: torch.Tensor, delta: float) -> Optional[torch.Tensor]:
        """A copy of a belief() `state` less or more sure of the same scale;
        None for a head whose state has no spread to change. A Gaussian's log
        sigma gets `delta` added (sigma times e^delta).

        A histogram is BLURRED to widen it (delta > 0): every bin's mass is
        spread over its neighbours by a bell of the variance that brings the
        histogram's own (log_sigma) to sigma^2 e^(2 delta). Mass only moves
        sideways, so the mean stays and the far bins stay as empty as they
        were. (Raising the probabilities to a power below 1 instead lifts
        every near-empty bin: a sharp histogram becomes a nearly flat one
        with its mean at the middle of the range.) To narrow it (delta < 0)
        the probabilities are raised to the power e^(-2 delta) > 1, which
        cannot go under the one-bin floor of log_sigma. Neither is exact for
        every shape: log_sigma of the result says what was reached."""
        if self.bins and delta > 0:
            width = self.bin_width
            # the variance to add, [..., 1, 1]
            add = (torch.exp(2.0 * self.log_sigma(state)) * math.expm1(2.0 * delta))[..., None, None]
            index = torch.arange(self.bins, device=state.device)
            apart = (index[:, None] - index[None, :]).abs().to(state.dtype)  # [K, K] bins
            bell = torch.exp(-0.5 * (apart * width).square() / add)
            # far under one bin the sampled bell is a spike that adds nothing:
            # there, the three-bin kernel of exactly that variance. Only
            # while it leaves half the mass in the bin (above that it puts
            # more on the two neighbours than on the bin, and a sharp peak
            # comes out as two); from there the bell is within 0.2%
            side = (add / (2.0 * width**2)).clamp(max=0.25)
            three = torch.where(apart == 0, 1.0 - 2.0 * side, torch.where(apart == 1, side, 0.0 * side))
            kernel = torch.where(add < 0.5 * width**2, three, bell)  # [..., to, from]
            # each bin's mass is kept (at an end of the range it stays inside)
            kernel = kernel / kernel.sum(-2, keepdim=True)
            return (kernel @ state[..., None])[..., 0]
        if self.bins:
            logp = torch.log(state.clamp_min(1e-30)) * math.exp(-2.0 * delta)
            return F.softmax(logp, dim=-1)
        if self.outputs != 2:
            return None
        out = state.clone()
        out[..., 1] += delta
        return out


class RayDirectionHead(nn.Module):
    """[..., P, 2C] last-layer patch tokens -> [..., P, 3] unit ray direction
    of every patch, in the frame's own camera coordinates (depth_cond.rays).
    The last layer is zero-init with a +z bias: every ray starts pointing
    straight ahead, a valid direction for the cosine loss."""

    def __init__(self, dim_in: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden), nn.GELU(), nn.Linear(hidden, 3)
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(tokens.float()), dim=-1)


class StreamVGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        scale_token=False,
        scale_recurrent=False,
        scale_readout=False,
        scale_factorised=False,
        scale_normalised=False,
        scale_carry_readout=False,
        scale_sigma=False,
        scale_bins=0,
        scale_range=(-4.0, 4.0),
        scale_sigma_range=(-9.2, 5.0),
        ray_head=False,
    ):
        """scale_*: the optional scale token (depth_cond ScaleTokenCfg). Off:
        the pretrained architecture. scale_readout builds the log-scale MLP
        on the token; scale_factorised multiplies the depth by exp(readout);
        scale_normalised first divides the depth head's map by its geometric
        mean (normalise_shape), so the readout alone sets the scale;
        scale_carry_readout carries the readout to the next frame in place of
        the token (scale_state); scale_sigma gives the readout a second
        output, the log sigma of a Gaussian belief (ScaleReadoutHead), which
        a carried readout then includes; scale_bins = K > 0 makes the readout
        a K-bin histogram over the log scale instead, a carried readout its K
        probabilities; scale_range is the log scale its bins span,
        scale_sigma_range the bounds of a Gaussian's log sigma.
        ray_head: the per-patch ray direction head (depth_cond RayHeadCfg)."""
        super().__init__()
        if scale_factorised and not scale_readout:
            raise ValueError("scale_factorised needs scale_readout")
        if scale_readout and not scale_token:
            raise ValueError("scale_readout needs scale_token")
        if scale_normalised and not scale_factorised:
            raise ValueError("scale_normalised needs scale_factorised")
        if scale_carry_readout and not (scale_readout and scale_recurrent):
            raise ValueError("scale_carry_readout needs scale_readout and scale_recurrent")
        if (scale_sigma or scale_bins) and not scale_readout:
            raise ValueError("scale_sigma / scale_bins need scale_readout")

        self.aggregator = Aggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            scale_token=scale_token,
            scale_recurrent=scale_recurrent,
            scale_carry_dim=(scale_bins or (2 if scale_sigma else 1)) if scale_carry_readout else None,
        )
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
        self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size)
        self.scale_head = (
            ScaleReadoutHead(
                2 * embed_dim,
                sigma=scale_sigma,
                bins=scale_bins,
                scale_range=scale_range,
                sigma_range=scale_sigma_range,
            )
            if scale_readout else None
        )
        self.scale_factorised = scale_factorised
        self.scale_normalised = scale_normalised
        self.scale_carry_readout = scale_carry_readout
        self.ray_head = RayDirectionHead(2 * embed_dim) if ray_head else None

    def ray_dirs(self, aggregated_tokens_list, patch_start_idx) -> Optional[torch.Tensor]:
        """[B, S, P, 3] unit ray directions from the last layer's patch tokens,
        or None without the head (getattr: a model assembled without __init__,
        as the test doubles are, has no such attribute)."""
        head = getattr(self, "ray_head", None)
        if head is None:
            return None
        return head(aggregated_tokens_list[-1][:, :, patch_start_idx:])

    def scale_log(self, aggregated_tokens_list) -> Optional[torch.Tensor]:
        """[B, S] log-scale readout of the last layer's scale token, or None
        without a readout."""
        if self.scale_head is None:
            return None
        return self.scale_head(aggregated_tokens_list[-1][:, :, self.aggregator.scale_token_idx])

    def scale_log_sigma(self, aggregated_tokens_list) -> Optional[torch.Tensor]:
        """[B, S] log sigma of the readout's belief over the log scale (a
        Gaussian's own, the standard deviation of a histogram), or None for a
        readout without one."""
        if self.scale_head is None or self.scale_head.outputs == 1:
            return None
        token = aggregated_tokens_list[-1][:, :, self.aggregator.scale_token_idx]
        return self.scale_head.log_sigma(self.scale_head.belief(token))

    def scale_log_probs(self, aggregated_tokens_list) -> Optional[torch.Tensor]:
        """[B, S, K] log bin probabilities of a histogram readout, or None
        for any other."""
        if self.scale_head is None or not self.scale_head.bins:
            return None
        token = aggregated_tokens_list[-1][:, :, self.aggregator.scale_token_idx]
        return self.scale_head.log_probs(token)

    def scale_state(self, aggregated_tokens_list) -> Optional[torch.Tensor]:
        """The next frame's `scale_prev` for a recurrent token (None
        otherwise): the newest frame's last-layer scale token, [B, 2C], or,
        with scale_carry_readout, only what its readout says, [B, 1] (the log
        scale), [B, 2] (with its log sigma) or [B, K] (a histogram) -- the bottleneck: nothing else
        of the token reaches the next frame through this path (the cached
        keys and values of the window still do)."""
        if self.aggregator.scale_carry is None:
            return None
        token = aggregated_tokens_list[-1][:, -1, self.aggregator.scale_token_idx]
        if getattr(self, "scale_carry_readout", False):
            # in fp32 whatever the caller's autocast: the state is one or two
            # numbers, and bf16 would round a log scale of 2..4 to steps of
            # 1/64 (1.6% of the scale) -- not the value that multiplies the
            # output
            with torch.autocast(token.device.type, enabled=False):
                return self.scale_head.belief(token.float())
        return token

    def scale_belief_head(self) -> Optional["ScaleReadoutHead"]:
        """The readout head, if what it says is the state carried to the next
        frame AND that state is a belief with a spread (scale_carry_readout
        with a sigma); None otherwise. Its log_sigma(state) / widen(state,
        delta) read and change the carried belief."""
        head = getattr(self, "scale_head", None)
        if head is None or not getattr(self, "scale_carry_readout", False):
            return None
        return head if head.outputs > 1 else None

    def normalise_shape(self, depth: torch.Tensor) -> torch.Tensor:
        """depth [B, S, H, W, 1] over its geometric mean per frame: a shape
        whose mean log depth is 0, over every pixel (the head's exp output is
        positive everywhere). Unchanged without scale_normalised (getattr: a
        model assembled without __init__ has no such attribute)."""
        if not getattr(self, "scale_normalised", False):
            return depth
        log = torch.log(depth.float().clamp_min(1e-8))
        return torch.exp(log - log.mean(dim=(2, 3, 4), keepdim=True))

    def apply_scale(self, depth: torch.Tensor, scale_log: Optional[torch.Tensor]) -> torch.Tensor:
        """depth [B, S, H, W, 1] (normalised, normalise_shape) times
        exp(readout) when factorised."""
        if not self.scale_factorised:
            return depth
        return self.normalise_shape(depth) * torch.exp(scale_log)[:, :, None, None, None]



    def forward(
        self,
        views,
        query_points: torch.Tensor = None,
        history_info: Optional[dict] = None,
        past_key_values=None,
        use_cache=False,
        past_frame_idx=0,
        patch_tokens=None,
        depth_token_feats=None,
        depth_head_residuals=None,
    ):
        """Optional depth-conditioning inputs (all default None -> pretrained behavior):
            patch_tokens: precomputed aggregator.embed_patches output (encoder cache).
            depth_token_feats: [B,S,P_patch,C] added residually to the RGB patch
                tokens before the attention blocks (token injection, pre-KV-cache).
            depth_head_residuals: dict with an entry for EVERY head name
                ("depth", "point"): per-scale residual list, or None for a head
                that receives no conditioning. Missing keys are a plumbing bug
                and raise KeyError (head injection, post-cache).
        """
        images = torch.stack(
            [view["img"] for view in views], dim=0
        ).permute(1, 0, 2, 3, 4)    # B S C H W

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        if history_info is None:
            history_info = {"token": None}

        if depth_head_residuals is None:
            depth_head_residuals = {"depth": None, "point": None}
        if self.aggregator.scale_carry is not None:
            # every frame of the parallel forward is built before any output
            # exists: a recurrent token can only run through inference()
            raise ValueError("a recurrent scale token needs the one-frame-at-a-time forward")
        aggregated_tokens_list, patch_start_idx = self.aggregator(
            images, patch_tokens=patch_tokens, injected_patch_feats=depth_token_feats
        )
        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            scale_log = self.scale_log(aggregated_tokens_list)  # [B, S] or None
            scale_sigma = self.scale_log_sigma(aggregated_tokens_list)  # [B, S] or None
            scale_probs = self.scale_log_probs(aggregated_tokens_list)  # [B, S, K] or None
            ray_dirs = self.ray_dirs(aggregated_tokens_list, patch_start_idx)
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx,
                    depth_residuals=depth_head_residuals["depth"],
                )
                predictions["depth_shape"] = self.normalise_shape(depth)
                predictions["depth"] = self.apply_scale(depth, scale_log)
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx,
                    depth_residuals=depth_head_residuals["point"],
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.track_head is not None and query_points is not None:
                track_list, vis, conf = self.track_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                )
                predictions["track"] = track_list[-1]  # track of the last iteration
                predictions["vis"] = vis
                predictions["conf"] = conf
            predictions["images"] = images

            B, S = images.shape[:2]
            ress = []
            for s in range(S):
                res = {
                    'pts3d_in_other_view': predictions['world_points'][:, s],  # [B, H, W, 3]
                    'conf': predictions['world_points_conf'][:, s],  # [B, H, W]

                    'depth': predictions['depth'][:, s],  # [B, H, W, 1]
                    'depth_conf': predictions['depth_conf'][:, s],  # [B, H, W]
                    'camera_pose': predictions['pose_enc'][:, s, :],  # [B, 9]

                    **({'valid_mask': views[s]["valid_mask"]}
                    if 'valid_mask' in views[s] else {}),  # [B, H, W]

                    **({'track': predictions['track'][:, s],  # [B, N, 2]
                        'vis': predictions['vis'][:, s],  # [B, N]
                        'track_conf': predictions['conf'][:, s]}
                    if 'track' in predictions else {}),
                    **({'scale_log': scale_log[:, s],  # [B]
                        'depth_shape': predictions['depth_shape'][:, s]}  # [B, H, W, 1]
                    if scale_log is not None else {}),
                    **({'scale_log_sigma': scale_sigma[:, s]}  # [B]
                    if scale_sigma is not None else {}),
                    **({'scale_log_probs': scale_probs[:, s]}  # [B, K]
                    if scale_probs is not None else {}),
                    **({'ray_dirs': ray_dirs[:, s]}  # [B, P, 3]
                    if ray_dirs is not None else {}),
                }
                ress.append(res)
            return StreamVGGTOutput(ress=ress, views=views)  # [S] [B, C, H, W]
        
    def inference(self, frames, query_points: torch.Tensor = None, past_key_values=None,
                  depth_token_feats_list=None, depth_head_residuals_list=None,
                  frame_times_ms=None, window=None, patch_tokens_list=None,
                  depth_only=False, carry=None):
        """Streaming inference with the causal KV cache.

        depth_token_feats_list / depth_head_residuals_list: optional per-frame
        depth-conditioning inputs (same semantics as in forward(), one entry per
        frame, entries may be None). Token feats enter BEFORE the KV cache.

        frame_times_ms: optional list; when given, one wall-clock millisecond
        entry per frame is APPENDED (aggregator + heads only -- the conditioning
        encoder runs in a separate upstream loop, see
        DepthConditionedStreamVGGT.inference, which adds its own per-frame cost
        into the same list). Attention is over a cache that grows with the frame
        index, so these are expected to ramp; frame 0 is the empty-cache case and
        also absorbs lazy CUDA init, so read it separately from the rest.

        window: keep only the last `window` frames' K/V after every step (the
        deployment's sliding cache, eval.streaming_window); None: unbounded.
        patch_tokens_list: optional per-frame precomputed embed_patches output
        ([B, P_patch, C], the encoder cache). Not under no_grad: the
        one-frame-at-a-time training forward (depth_cond train.window) runs
        through here with gradients.
        depth_only: run the depth head alone (and the scale readout): no
        camera, point or track head, and no such keys in the results. For the
        windowed training forward, whose losses and validation read depth only.
        carry: a StreamCarry that makes this call one chunk of a longer stream
        (truncated backpropagation through time, depth_cond train.bptt_chunk).
        Non-empty: the stream resumes from the KV cache and scale state a
        previous call left in it. On return it holds this call's,
        DETACHED: the next chunk sees the same values as an unbroken pass, and
        its gradient stops at the boundary. depth_only streams only (the
        camera head's own cache is not carried).
        """
        if carry is not None and not depth_only:
            raise ValueError("carry needs depth_only: the camera cache is not carried")
        if depth_token_feats_list is not None and len(depth_token_feats_list) != len(frames):
            raise ValueError(
                f"depth_token_feats_list has {len(depth_token_feats_list)} entries "
                f"for {len(frames)} frames; must match (use None entries for "
                "unconditioned frames)"
            )
        if depth_head_residuals_list is not None and len(depth_head_residuals_list) != len(frames):
            raise ValueError(
                f"depth_head_residuals_list has {len(depth_head_residuals_list)} entries "
                f"for {len(frames)} frames; must match (use None entries for "
                "unconditioned frames)"
            )

        past_key_values = [None] * self.aggregator.depth
        past_key_values_camera = [None] * self.camera_head.trunk_depth

        all_ress = []
        processed_frames = []
        scale_prev = None
        if carry is not None and carry.past_kv is not None:
            past_key_values, scale_prev = carry.past_kv, carry.scale_prev

        # CUDA events rather than a per-frame synchronize(): they are enqueued on
        # the stream like kernels, so the CPU keeps running ahead and the loop we
        # measure stays the loop that normally runs. A single sync after the clip
        # resolves them all. On CPU there is nothing to overlap, so perf_counter
        # is already exact.
        timing = frame_times_ms is not None
        timing_device = frames[0]["img"].device
        cuda_timing = timing and timing_device.type == "cuda"
        timing_stream = torch.cuda.current_stream(timing_device) if cuda_timing else None
        events, host_times = [], []

        for i, frame in enumerate(frames):
            if cuda_timing:
                events.append(
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                )
                events[-1][0].record(timing_stream)
            elif timing:
                t0 = time.perf_counter()
            # [B, 1, 3, H, W]: one frame of each of the B clips (unsqueeze(0)
            # read a training batch's [B, 3, H, W] as B frames of one clip)
            img = frame["img"]
            images = img[:, None] if img.dim() == 4 else img[None, None]
            token_feats = depth_token_feats_list[i] if depth_token_feats_list is not None else None
            head_residuals = depth_head_residuals_list[i] if depth_head_residuals_list is not None else None
            if head_residuals is None:
                head_residuals = {"depth": None, "point": None}
            aggregator_output = self.aggregator(
                images,
                past_key_values=past_key_values,
                use_cache=True,
                past_frame_idx=i,
                patch_tokens=patch_tokens_list[i] if patch_tokens_list is not None else None,
                injected_patch_feats=token_feats,
                scale_prev=scale_prev,
            )

            if isinstance(aggregator_output, tuple) and len(aggregator_output) == 3:
                aggregated_tokens, patch_start_idx, past_key_values = aggregator_output
            else:
                aggregated_tokens, patch_start_idx = aggregator_output
            scale_prev = self.scale_state(aggregated_tokens)
            if window is not None:
                past_key_values = truncate_kv(past_key_values, window)

            with torch.cuda.amp.autocast(enabled=False):
                if self.camera_head is not None and not depth_only:
                    pose_enc, past_key_values_camera = self.camera_head(aggregated_tokens, past_key_values_camera=past_key_values_camera, use_cache=True)
                    pose_enc = pose_enc[-1]
                    camera_pose = pose_enc[:, 0, :]

                scale_log = self.scale_log(aggregated_tokens)
                scale_sigma = self.scale_log_sigma(aggregated_tokens)
                scale_probs = self.scale_log_probs(aggregated_tokens)
                ray_dirs = self.ray_dirs(aggregated_tokens, patch_start_idx)
                if self.depth_head is not None:
                    depth, depth_conf = self.depth_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx,
                        depth_residuals=head_residuals["depth"],
                    )
                    depth_shape = self.normalise_shape(depth)[:, 0]
                    depth = self.apply_scale(depth, scale_log)[:, 0]
                    depth_conf = depth_conf[:, 0]

                if self.point_head is not None and not depth_only:
                    pts3d, pts3d_conf = self.point_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx,
                        depth_residuals=head_residuals["point"],
                    )
                    pts3d = pts3d[:, 0]
                    pts3d_conf = pts3d_conf[:, 0]

                if self.track_head is not None and query_points is not None and not depth_only:
                    track_list, vis, conf = self.track_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                )
                    track = track_list[-1][:, 0]  
                    query_points = track
                    vis = vis[:, 0]
                    track_conf = conf[:, 0]

            all_ress.append({
                **({'pts3d_in_other_view': pts3d,
                    'conf': pts3d_conf,
                    'camera_pose': camera_pose}
                if not depth_only else {}),
                'depth': depth,
                'depth_conf': depth_conf,
                **({'valid_mask': frame["valid_mask"]}
                    if 'valid_mask' in frame else {}),  

                **({'track': track, 
                    'vis': vis,  
                    'track_conf': track_conf}
                if query_points is not None and not depth_only else {}),
                **({'scale_log': scale_log[:, 0],  # [B]
                    'depth_shape': depth_shape}  # [B, H, W, 1]
                if scale_log is not None else {}),
                **({'scale_log_sigma': scale_sigma[:, 0]}  # [B]
                if scale_sigma is not None else {}),
                **({'scale_log_probs': scale_probs[:, 0]}  # [B, K]
                if scale_probs is not None else {}),
                **({'ray_dirs': ray_dirs[:, 0]}  # [B, P, 3]
                if ray_dirs is not None else {}),
            })
            processed_frames.append(frame)
            if cuda_timing:
                events[-1][1].record(timing_stream)
            elif timing:
                host_times.append((time.perf_counter() - t0) * 1e3)
        
        if cuda_timing:
            # the one sync of the whole clip; the caller is about to read these
            # outputs, which would sync anyway
            torch.cuda.synchronize(timing_device)
            frame_times_ms.extend(s.elapsed_time(e) for s, e in events)
        elif timing:
            frame_times_ms.extend(host_times)

        if carry is not None:
            carry.past_kv = [
                None if kv is None else tuple(x.detach() for x in kv)
                for kv in past_key_values
            ]
            carry.scale_prev = None if scale_prev is None else scale_prev.detach()

        output = StreamVGGTOutput(ress=all_ress, views=processed_frames)
        return output


def truncate_kv(past_kv: list, window: int) -> list:
    """Keep the last `window` frame slices of every block's (K, V)
    ([B, heads, n_frames, P, head_dim]; dim 2 is the frame axis), the slice
    the export wrapper applies to its cache outputs."""
    return [
        None if kv is None else (kv[0][:, :, -window:], kv[1][:, :, -window:])
        for kv in past_kv
    ]


def truncate_kv_anchored(
    past_kv: list, window: int, anchor: int | None
) -> tuple[list, int | None]:
    """truncate_kv that never evicts one frame: `anchor` is that frame's index
    on the cache's frame axis (None: plain truncate_kv). Keeps the anchor and
    the last `window - 1` frames, so the cache holds `window` frames either
    way. Returns the cut cache and the anchor's index in it."""
    n = next((kv[0].shape[2] for kv in past_kv if kv is not None), 0)
    if anchor is None:
        return truncate_kv(past_kv, window), None
    if anchor >= n - window:  # the plain cut keeps it
        return truncate_kv(past_kv, window), anchor - max(n - window, 0)
    keep = torch.tensor([anchor, *range(n - window + 1, n)])
    return [
        None
        if kv is None
        else tuple(x.index_select(2, keep.to(x.device)) for x in kv)
        for kv in past_kv
    ], 0
