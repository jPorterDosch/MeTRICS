"""MetricStreamVGGT: StreamVGGT + config-driven depth conditioning.

Builds the DepthConditioner, routes its output to the configured injection
point (head = DPT fusion, post-KV-cache CONTROL; token = encoder tokens,
pre-KV-cache PROPOSED), applies LoRA to the aggregator attention, and handles
the frozen-encoder feature cache. Nothing here branches on values outside the
MetricCfg object.
"""

import hashlib
import time

import torch
import torch.nn as nn

from streamvggt.models.streamvggt import StreamCarry, StreamVGGT, StreamVGGTOutput

from .cache import EncoderFeatureCache
from .conditioner import DepthConditioner, dpt_fusion_sizes
from .config import (
    HeadType,
    InjectionType,
    MetricCfg,
    ScaleCarry,
    ScaleReadout,
    ScaleTarget,
)
from .scale_token import scale_by_oracle
from .lora import apply_lora, param_stats


class MetricStreamVGGT(nn.Module):
    def __init__(
        self,
        cfg: MetricCfg,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 1024,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.patch_size = patch_size
        st = cfg.scale_token
        self.model = StreamVGGT(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            scale_token=st.enabled,
            scale_recurrent=st.enabled and st.recurrent,
            scale_readout=st.enabled and st.readout is not ScaleReadout.NONE,
            scale_factorised=st.enabled and st.readout is ScaleReadout.FACTORISED,
            scale_normalised=st.enabled and st.normalise,
            scale_carry_readout=st.enabled and st.carry is ScaleCarry.READOUT,
            scale_sigma=st.enabled and st.sigma,
            scale_bins=st.bins if st.enabled else 0,
            scale_range=st.log_scale_range,
            scale_sigma_range=st.log_sigma_range,
            ray_head=cfg.ray_head.enabled,
        )

        self.conditioner = None
        if cfg.depth_cond.enabled:
            match cfg.depth_cond.injection:
                case InjectionType.HEAD:
                    # Fail fast if a configured target head cannot receive
                    # gradient signal (e.g. the head module is disabled/None):
                    # silently conditioning a dead head would waste an entire
                    # training run before anyone noticed.
                    for head in cfg.depth_cond.heads:
                        if self._head_module(head) is None:
                            raise ValueError(
                                f"depth_cond.heads includes {head.value!r} but the "
                                "corresponding head module is None; it would never "
                                "receive gradient signal from the conditioner"
                            )
                    # Read the head geometry from the model, not from constants.
                    ref_head = self.model.depth_head
                    out_spec = {
                        "features": ref_head.scratch.layer1_rn.out_channels,
                        "num_scales": len(ref_head.intermediate_layer_idx),
                        "heads": list(cfg.depth_cond.heads),
                    }
                case InjectionType.TOKEN:
                    out_spec = {"token_dim": embed_dim}
                case _:
                    raise ValueError(
                        f"unknown injection type: {cfg.depth_cond.injection!r}"
                    )
            self.conditioner = DepthConditioner(
                cfg.depth_cond, out_spec, patch_size=patch_size
            )

        self._encoder_cache_dir = (
            cfg.encoder_cache.dir if cfg.encoder_cache.enabled else None
        )
        self.cache = None
        self.model.aggregator.grad_checkpointing = cfg.train.grad_checkpoint
        self._lora_applied = False

    def _head_module(self, head: HeadType) -> nn.Module | None:
        """Enum -> head module dispatch. HeadType deliberately covers only the
        DPT heads that depth conditioning can target/train; the camera and
        track heads are not addressable here (extend the enum AND this match
        to change that)."""
        match head:
            case HeadType.DEPTH:
                return self.model.depth_head
            case HeadType.POINT:
                return self.model.point_head
            case _:
                raise ValueError(f"unhandled head type: {head!r}")

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def initialize_encoder_cache(self, checkpoint_path: str) -> None:
        if self._encoder_cache_dir is None:
            return
        checkpoint_hash = hashlib.sha256()
        with open(checkpoint_path, "rb") as checkpoint:
            for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                checkpoint_hash.update(chunk)
        self.cache = EncoderFeatureCache(
            self._encoder_cache_dir, checkpoint_hash.hexdigest()
        )

    def load_pretrained(self, path: str, map_location: str | torch.device = "cpu"):
        """Load the pretrained StreamVGGT checkpoint (raw state_dict) into the
        base model. Must run BEFORE apply_lora_adapters (wrapping renames keys)."""
        if self._lora_applied:
            raise RuntimeError(
                "load_pretrained must be called before apply_lora_adapters"
            )
        # mmap: the ~5GB state dict otherwise sits fully resident alongside the
        # freshly constructed model it is copied into (~2x peak host RAM)
        sd = torch.load(path, map_location=map_location, mmap=True)
        if (
            isinstance(sd, dict)
            and "model" in sd
            and not any(k.startswith("aggregator.") for k in sd)
        ):
            sd = sd["model"]
        # the pretrained checkpoint has none of the modules added here; nothing
        # else may be missing or left over
        new = ()
        if self.cfg.scale_token.enabled:
            new += ("aggregator.scale_token", "aggregator.scale_carry.", "scale_head.")
        if self.cfg.ray_head.enabled:
            new += ("ray_head.",)
        if not new:
            result = self.model.load_state_dict(sd, strict=True)
        else:
            result = self.model.load_state_dict(sd, strict=False)
            missing = [k for k in result.missing_keys if not k.startswith(new)]
            if missing or result.unexpected_keys:
                raise RuntimeError(
                    f"pretrained checkpoint mismatch: missing {missing}, "
                    f"unexpected {result.unexpected_keys}"
                )
        if self.cfg.scale_token.enabled:
            with torch.no_grad():
                # start the scale token as a copy of a pretrained register
                # token, a special token the backbone already attends to
                # sensibly, instead of the 1e-6 noise of a fresh parameter
                agg = self.model.aggregator
                agg.scale_token.copy_(agg.register_token[:, :, :1])
        self.initialize_encoder_cache(path)
        return result

    def apply_lora_adapters(self) -> int:
        if self.cfg.lora.enabled and not self._lora_applied:
            n = apply_lora(self.model.aggregator, self.cfg.lora)
            self._lora_applied = True
            return n
        return 0

    def freeze_for_finetune(self) -> dict:
        """Freeze everything except: LoRA adapters (the base projections stay
        frozen -- wrapping != unfreezing), the DepthConditioner (zero-init
        convs / projection / encoder), and the output heads named in
        train.train_heads -- unfrozen in BOTH injection arms so the heads can
        learn to emit metric-scaled output (the knob is part of the hashed
        manifest, keeping the arms comparable)."""
        for name, p in self.model.named_parameters():
            p.requires_grad = ("lora_A" in name) or ("lora_B" in name)
        for head in self.cfg.train.train_heads:
            head_module = self._head_module(head)
            if head_module is None:
                raise ValueError(
                    f"train.train_heads includes {head.value!r} but the "
                    "corresponding head module is None; it cannot be trained"
                )
            for p in head_module.parameters():
                p.requires_grad = True
        if self.conditioner is not None:
            for p in self.conditioner.parameters():
                p.requires_grad = True
            for p in self.conditioner.frozen_parameters():
                p.requires_grad = False
        agg = self.model.aggregator
        ray_head = getattr(self.model, "ray_head", None)
        for module in (agg.scale_carry, self.model.scale_head, ray_head):
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True
        if agg.scale_token is not None:
            agg.scale_token.requires_grad = True
        stats = param_stats(self)
        stats["base_attention_frozen"] = self.check_base_attention_frozen()
        return stats

    def check_base_attention_frozen(self) -> bool:
        """True iff every base attention projection matrix has requires_grad=False."""
        for name, p in self.model.aggregator.named_parameters():
            if ("attn" in name) and ("lora_A" not in name) and ("lora_B" not in name):
                if p.requires_grad:
                    return False
        return True

    # ------------------------------------------------------------------
    # depth gathering
    # ------------------------------------------------------------------
    def _gather_sparse_depth(
        self, views: list[dict], images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack per-view sparse depth + validity into [B,S,H,W]. Views without
        sparse depth contribute all-invalid (zero depth, zero mask) frames --
        'no measurement' is representable by construction."""
        B, S, _, H, W = images.shape
        depths, masks = [], []
        for view in views:
            if "sparse_depth" in view:
                if "sparse_depth_mask" not in view:
                    # the validity mask is load-bearing (it is how the model
                    # tells "0 m reading" from "no measurement"); deriving it
                    # from depth>0 would silently conflate the two
                    raise ValueError(
                        "view has 'sparse_depth' but no 'sparse_depth_mask'; "
                        "pass the validity mask explicitly"
                    )
                d = view["sparse_depth"]
                m = view["sparse_depth_mask"]
            else:
                d = images.new_zeros(B, H, W)
                m = images.new_zeros(B, H, W)
            depths.append(d.to(images.device))
            masks.append(m.to(device=images.device, dtype=images.dtype))
        depth = torch.stack(depths, dim=1)
        mask = torch.stack(masks, dim=1)
        return depth, mask

    def _conditioner_output(
        self, views: list[dict], images: torch.Tensor
    ) -> torch.Tensor | dict | None:
        """Run the conditioner for this batch. Returns whatever the configured
        injection produces: token features (TOKEN), per-head residuals dict
        (HEAD), or None when conditioning is disabled."""
        if self.conditioner is None:
            return None
        depth, mask = self._gather_sparse_depth(views, images)
        H, W = images.shape[-2:]
        match self.cfg.depth_cond.injection:
            case InjectionType.TOKEN:
                return self.conditioner(depth, mask)
            case InjectionType.HEAD:
                sizes = dpt_fusion_sizes(H, W, self.patch_size)
                return self.conditioner(depth, mask, out_hw_list=sizes)
            case _:
                raise ValueError(
                    f"unknown injection type: {self.cfg.depth_cond.injection!r}"
                )

    def _route_conditioning(self, views: list[dict], images: torch.Tensor) -> dict:
        """Map the conditioner output to the model kwargs of the configured arm."""
        out = self._conditioner_output(views, images)
        if out is None:
            return {"depth_token_feats": None, "depth_head_residuals": None}
        match self.cfg.depth_cond.injection:
            case InjectionType.TOKEN:
                return {"depth_token_feats": out, "depth_head_residuals": None}
            case InjectionType.HEAD:
                return {"depth_token_feats": None, "depth_head_residuals": out}
            case _:
                raise ValueError(
                    f"unknown injection type: {self.cfg.depth_cond.injection!r}"
                )

    # ------------------------------------------------------------------
    # encoder feature cache
    # ------------------------------------------------------------------
    def _cached_patch_tokens(
        self, views: list[dict], images: torch.Tensor
    ) -> torch.Tensor | None:
        """Load (or compute-and-store) frozen patch-embed features.

        Frames are keyed by view["cache_key"] (a str for B==1, else a list of B
        strings). Keys must uniquely identify the *processed* RGB frame
        (sequence, frame index, resolution/crop); caching with augmentations
        that change pixels per epoch would poison the cache. If any view lacks
        a key, the whole batch falls back to the live encoder.
        """
        if self.cache is None and self._encoder_cache_dir is not None:
            raise RuntimeError(
                "encoder cache requires load_pretrained before its first use"
            )
        if self.cache is None:
            return None
        B, S, _, H, W = images.shape
        keys = []  # [S][B]
        for view_index, view in enumerate(views):
            if "cache_key" not in view:
                return None
            k = view["cache_key"]
            if isinstance(k, str):
                k = [k]
            if len(k) != B:
                raise ValueError(
                    f"view {view_index} cache_key count mismatch: expected {B} "
                    f"cache keys, received {len(k)}"
                )
            keys.append(list(k))

        param = next(self.model.aggregator.patch_embed.parameters())
        loaded = {}
        missing = []
        for s in range(S):
            for b in range(B):
                t = self.cache.load(keys[s][b], device=images.device)
                if t is None:
                    missing.append((s, b))
                else:
                    loaded[(s, b)] = t.to(dtype=param.dtype)

        if missing:
            # Keep the persistent representation fp32 instead of making cache
            # contents depend on the caller's current autocast mode.
            with (
                torch.no_grad(),
                torch.autocast(device_type=images.device.type, enabled=False),
            ):
                imgs = torch.stack(
                    [images[b, s] for (s, b) in missing], dim=0
                )  # [M,3,H,W]
                feats = self.model.aggregator.embed_patches(
                    imgs.unsqueeze(1)
                )  # [M,P,C]
            for i, (s, b) in enumerate(missing):
                self.cache.save(keys[s][b], feats[i])
                loaded[(s, b)] = feats[i].to(dtype=param.dtype)

        # assemble in aggregator layout: [B*S, P, C] with frame-major flattening
        # matching images.reshape(B*S, ...) (b major, s minor)
        rows = [loaded[(s, b)] for b in range(B) for s in range(S)]
        return torch.stack(rows, dim=0)

    # ------------------------------------------------------------------
    # forward / inference
    # ------------------------------------------------------------------
    def forward(
        self,
        views: list[dict],
        query_points: torch.Tensor | None = None,
        carry: StreamCarry | None = None,
    ) -> StreamVGGTOutput:
        """`carry`: these views are one chunk of a longer clip
        (train.bptt_chunk); see StreamVGGT.inference. The conditioner then runs
        on the chunk alone.

        scale_token.target=oracle, in TRAINING mode only: the "depth" returned
        is the shape at the oracle's scale, not at the readout's
        (scale_token.scale_by_oracle), for the depth losses. In eval mode it
        is the model's output, exp(readout) x shape, as everywhere else."""
        output = self._forward(views, query_points, carry)
        st = self.cfg.scale_token
        if self.training and st.enabled and st.target is ScaleTarget.ORACLE:
            scale_by_oracle(output.ress, views)
        return output

    def _forward(
        self,
        views: list[dict],
        query_points: torch.Tensor | None = None,
        carry: StreamCarry | None = None,
    ) -> StreamVGGTOutput:
        images = torch.stack([view["img"] for view in views], dim=0).permute(
            1, 0, 2, 3, 4
        )
        if images.dim() == 4:
            images = images.unsqueeze(0)
        conditioning = self._route_conditioning(views, images)
        patch_tokens = self._cached_patch_tokens(views, images)
        if self.cfg.train.window is None:
            if carry is not None:
                raise ValueError(
                    "carry needs the one-frame-at-a-time forward (train.window)"
                )
            return self.model(
                views, query_points, patch_tokens=patch_tokens, **conditioning
            )
        return self._forward_windowed(views, patch_tokens, conditioning, carry)

    def _forward_windowed(
        self, views, patch_tokens, conditioning, carry=None
    ) -> StreamVGGTOutput:
        """train.window set: the clip one frame at a time through the KV cache,
        cut to the last train.window frames after every step, with gradients
        (the deployment's sliding cache, and the only forward a recurrent scale
        token can run). The conditioner still sees the whole clip at once, as in
        the parallel forward, so its MAE / temporal paths are unchanged."""
        if conditioning["depth_head_residuals"] is not None:
            raise NotImplementedError(
                "train.window is built for token injection; head injection would "
                "need its per-scale residuals sliced per frame"
            )
        S = len(views)
        feats = conditioning["depth_token_feats"]  # [B, S, P, C] or None
        B = views[0]["img"].shape[0] if views[0]["img"].dim() == 4 else 1
        token_list = None
        if feats is not None:
            feats = feats.reshape(B, S, *feats.shape[-2:])
            token_list = [feats[:, s] for s in range(S)]
        patch_list = None
        if patch_tokens is not None:  # [B*S, P, C], batch-major
            patch_tokens = patch_tokens.reshape(B, S, *patch_tokens.shape[1:])
            patch_list = [patch_tokens[:, s] for s in range(S)]
        # depth head only, in training AND validation (both come through here):
        # the depth losses and the validation metrics, images and glb export
        # read predicted depth alone (poses come from the GT views). The
        # camera, point and track heads would add a pass per frame each, with
        # its autograd graph; the track head would also feed every frame's
        # track back as the next frame's queries. finetune_depth refuses
        # train.window for the distill recipe, which supervises tracks.
        return self.model.inference(
            views,
            None,
            depth_only=True,
            depth_token_feats_list=token_list,
            window=self.cfg.train.window,
            patch_tokens_list=patch_list,
            carry=carry,
        )

    # KV cache window of inference(), in frames; None = unbounded. Set by the
    # caller that streams (bench_eval --bench.window), not part of the config.
    inference_window: int | None = None

    def inference(
        self,
        frames: list[dict],
        query_points: torch.Tensor | None = None,
        frame_times_ms=None,
    ) -> StreamVGGTOutput:
        """Streaming inference: per-frame conditioning (S=1 is the degenerate
        case of the same [B,S,H,W] contract; token feats enter before the KV
        cache each step).

        frame_times_ms: see StreamVGGT.inference. Conditioning runs as its own
        loop over frames here, so its per-frame cost is timed separately and
        added onto the backbone's entry -- otherwise the reported latency would
        omit a real part of the per-frame work, which matters once the encoder
        stops being `identity`."""
        token_list, residual_list = None, None
        timing = frame_times_ms is not None
        timing_device = frames[0]["img"].device
        cuda_timing = timing and timing_device.type == "cuda"
        timing_stream = (
            torch.cuda.current_stream(timing_device) if cuda_timing else None
        )
        cond_events, cond_host = [], []
        if self.conditioner is not None:
            token_list, residual_list = [], []
            for frame in frames:
                if cuda_timing:
                    cond_events.append(
                        (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                    )
                    cond_events[-1][0].record(timing_stream)
                elif timing:
                    t0 = time.perf_counter()
                img = frame["img"]
                if img.dim() == 3:
                    img = img.unsqueeze(0)
                images = img.unsqueeze(1)  # [B,1,3,H,W]
                conditioning = self._route_conditioning([frame], images)
                token_list.append(conditioning["depth_token_feats"])
                residual_list.append(conditioning["depth_head_residuals"])
                if cuda_timing:
                    cond_events[-1][1].record(timing_stream)
                elif timing:
                    cond_host.append((time.perf_counter() - t0) * 1e3)
        out = self.model.inference(
            frames,
            query_points,
            depth_token_feats_list=token_list,
            depth_head_residuals_list=residual_list,
            frame_times_ms=frame_times_ms,
            window=self.inference_window,
        )
        # the backbone's own sync has already resolved these events. It appended
        # one entry per frame, so fold conditioning onto the matching rows rather
        # than reporting two half-measurements of the same frame.
        cond_ms = (
            [s.elapsed_time(e) for s, e in cond_events] if cuda_timing else cond_host
        )
        base = len(frame_times_ms) - len(cond_ms) if timing else 0
        for i, ms in enumerate(cond_ms):
            frame_times_ms[base + i] += ms
        return out
