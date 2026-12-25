"""Configuration schema for the MeTRIC depth-conditioning module.

Single source of truth: everything downstream (conditioner, injection point,
LoRA wrapping, encoder cache, training wiring) branches on these dataclasses.
Nothing in the module bodies hard-codes the injection point, encoder type,
or temporal setting.
"""

import dataclasses
import enum
import hashlib
import json
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np


# sim_mask_ratio when nothing sets it (sim_mode other than pixel_freq, which
# derives its ratio from the map instead).
DEFAULT_SIM_MASK_RATIO = 0.95

# A derived sim_mask_ratio round-trips through checkpoints and manifests as a
# float, so re-validating a saved config must accept it. A saved ratio further
# from the map's density than this was hand-edited and is refused.
_DERIVED_RATIO_TOL = 1e-6


def _load_freq_array(path: str) -> "np.ndarray":
    with np.load(path) as artifact:
        if "freq" not in artifact:
            raise ValueError(f"freq map {path} must contain key 'freq'")
        return np.ascontiguousarray(artifact["freq"])


def _freq_digest(array: "np.ndarray") -> str:
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


SD2_VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"  # diffusers layout


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freq_map_sha256(path: str) -> str:
    """SHA-256 over the 'freq' array's dtype, shape and bytes. Hashes the array
    rather than the .npz file because np.savez embeds zip timestamps, so an
    identical rebuild would otherwise get a different digest."""
    return _freq_digest(_load_freq_array(path))


def freq_map_mask_ratio(path: str) -> float:
    """The mask ratio a pixel_freq run trains at: 1 - the map's mean validity.
    Accumulated in float64 so the value does not drift between machines."""
    return 1.0 - float(_load_freq_array(path).mean(dtype=np.float64))


class EncoderType(str, enum.Enum):
    IDENTITY = "identity"  # raw passthrough ("naive")
    CONV = "conv"
    MAE = "mae"
    # nearest-measurement prefill + distance channel, then a 3x3 conv stem
    # before the stride-14 patch embed (conditioner.PrefillConvDepthEncoder)
    PREFILL_CONV = "prefill_conv"
    # the same prefilled map rendered as an image through Stable Diffusion 2's
    # frozen VAE encoder (Marigold's depth latent), its 1/8 latent patchified
    # onto the patch grid, plus the pooled mask and distance channels, then a
    # trainable stem (conditioner.VAEDepthEncoder); needs vae_path
    SD2_VAE = "sd2_vae"
    # the same with FLUX.2's AE (32 latent channels; conditioner.VAEDepthEncoder)
    FLUX2_VAE = "flux2_vae"


class InjectionType(str, enum.Enum):
    HEAD = "head"  # into DPT fusion, post-KV-cache (CONTROL)
    TOKEN = "token"  # into encoder tokens, pre-KV-cache (PROPOSED)


class TemporalType(str, enum.Enum):
    NONE = "none"
    ATTENTION = "attention"  # causal self-attention over the S axis


class NormType(str, enum.Enum):
    # Per-frame / per-sample normalization is deliberately NOT representable:
    # it strips absolute metric scale from the input, the model then sees only
    # relative structure, and the output silently stops being metric while
    # still looking plausible. Do not add such a member.
    FIXED = "fixed"
    RAW = "raw"


class HeadType(str, enum.Enum):
    DEPTH = "depth"
    POINT = "point"


class LoRATarget(str, enum.Enum):
    Q = "q"
    K = "k"
    V = "v"
    O = "o"  # noqa: E741 - mirrors the q/k/v/o naming convention


class ScaleTarget(str, enum.Enum):
    """What the readout is supervised towards: a causal statistic of the GT
    depth over frames 0..t (scale_token.running_log_scale), or ORACLE."""

    # the scale the frame's own normalised shape needs: the mean over the
    # GT-valid pixels of log(GT / shape), detached (scale_token.scale_by_oracle).
    # Not a property of the scene but of the prediction, so readout == target
    # means the output has the right scale. Needs scale_token.normalise.
    # The depth losses then see the shape at this scale, not at the readout's:
    # they train the shape alone, the readout loss the scale alone.
    ORACLE = "oracle"

    # log of the mean valid depth: the 2026-11 sweep's target. Far pixels
    # dominate a mean, and the drift metric is a MEDIAN log ratio, so the two
    # did not share a definition
    LOG_MEAN = "log_mean"
    # median of the log depth over every valid pixel so far (a running
    # histogram, exact to its bin width): the metric's own statistic
    MEDIAN_LOG = "median_log"
    # the same median over the CURRENT frame's valid pixels only: what the
    # per-frame scale s_t is measured against, with no memory of earlier views
    FRAME_MEDIAN_LOG = "frame_median_log"
    # 90th percentile of the log depth over every valid pixel so far: the far
    # extent of the scene rather than its middle, which a new near object
    # entering the view does not move
    P90_LOG = "p90_log"


class DepthDropout(str, enum.Enum):
    """Shape of the sparse-depth dropout of a training clip
    (scale_token.withhold_depth). Every kind leaves some frames fed and some
    not; only TAIL always feeds frame 0."""

    TAIL = "tail"  # fed, then nothing from a random frame on
    LATE = "late"  # nothing, then fed from a random frame on
    GAP = "gap"  # fed, nothing for at least half the clip, fed again
    PERIODIC = "periodic"  # one or two fed frames every few, from a random offset


class DepthFault(str, enum.Enum):
    """A sensor fault in the fed sparse depth of a training clip
    (faults.fault_depth), named by what it is attached to."""

    SURFACE_HOLE = "surface_hole"  # no depth on a world-anchored region
    SURFACE_BIAS = "surface_bias"  # a world-anchored region's depth x a factor
    RANGE = "range"  # no depth beyond a distance, the whole clip
    BOUNDARY = "boundary"  # the depth across a depth edge, or between the two
    OUTLIER = "outlier"  # a few fed pixels read a depth from elsewhere
    SPECKLE = "speckle"  # per-pixel noise that grows with the depth


class FaultPlacement(str, enum.Enum):
    """Where the regions of the SURFACE faults stay over a clip. The regions
    are drawn the same way under all three, so a single frame looks the
    same; only what holds from one frame to the next differs."""

    WORLD = "world"  # on the scene: it moves through the image with the camera
    IMAGE = "image"  # on the image: the mask of one frame, on every frame
    FRAME = "frame"  # nowhere: a new region on every frame


class ScaleCarry(str, enum.Enum):
    """What a recurrent scale token hands to the next frame."""

    TOKEN = "token"  # its whole last-layer output, 2C numbers: a free state
    # only its readout: a bottleneck, the state is the estimate. One log scale,
    # or with scale_token.sigma two numbers, the mean and log sigma of a
    # Gaussian belief over it
    READOUT = "readout"


class ScaleReadout(str, enum.Enum):
    """What the scale token's readout (a small MLP on its last-layer output,
    one log-scale per frame) does."""

    NONE = "none"  # no readout: the token is free, nothing supervises it
    # train-only decoder: supervised against the clip's log scene scale, never
    # applied to the output (the depth head may or may not come to use it)
    AUX = "aux"
    # depth = exp(readout) * depth head output, so the scale the token carries
    # IS the output's global scale; the readout loss (if weighted) also pins
    # the depth head's map to the normalized scene
    FACTORISED = "factorised"


class SparseSimMode(str, enum.Enum):
    NONE = "none"  # no masking: full dense GT depth as conditioning
    RANDOM = "random"  # MAE-style: random visible patches, resampled per frame
    TUBE_MASK = "tube_mask"  # one patch mask shared by every frame of the clip
    PIXEL_FREQ = (
        "pixel_freq"  # per-pixel Bernoulli from an empirical validity-frequency map
    )


@dataclass
class DepthCondCfg:
    enabled: bool = True
    # AXIS 1: what encodes the depth
    encoder: EncoderType = EncoderType.IDENTITY
    # AXIS 2: where depth is injected
    injection: InjectionType = InjectionType.TOKEN
    # AXIS 3: temporal mixing inside the conditioner
    temporal: TemporalType = TemporalType.NONE

    # depth preprocessing (always disparity space, see conditioner.prepare)
    norm: NormType = NormType.FIXED
    # Unit-range scaling: channel 0 of the conditioning input is
    # log1p(norm_constant_m / depth). With 10 m, indoor depth 0.5-10 m maps
    # raw disparity 0.1-2 to 0.7-3.0, i.e. an O(1) signal next to the
    # DINOv2 patch tokens it is added to, instead of a raw 1/depth that
    # spans two orders of magnitude. 10 m is also the indoor eval depth cap
    # (ScanNet/Bonn/NYU), so "far indoor" lands at the fixed point
    # log1p(1) = 0.69. The value is not tuned; it is part of the experiment
    # hash, so a sweep is clean. Note that outdoor range suffers: KITTI
    # 20-80 m is squeezed into 0.12-0.4.
    norm_constant_m: float = 10.0
    log_depth: bool = True

    # which DPT heads receive head-injection (head arm only). Depth only by
    # default: under the default depth_train loss nothing reads the point head,
    # so injecting into it is wasted compute. Add POINT together with
    # train.train_heads when training a recipe that supervises points.
    heads: list[HeadType] = field(default_factory=lambda: [HeadType.DEPTH])

    # conv encoder width (encoder == CONV, PREFILL_CONV, SD2_VAE or FLUX2_VAE)
    conv_channels: int = 128
    # diffusers directory of the VAE (encoder == SD2_VAE / FLUX2_VAE), read on a FRESH
    # run only: its diffusion_pytorch_model.safetensors initialises the frozen
    # encoder, whose weights then live in the checkpoint. A reload rebuilds the
    # architecture from SD2_VAE_CONFIG and loads the checkpoint, so the path
    # need not exist then (and is not part of the experiment identity:
    # finetune_depth._NON_IDENTITY_KEYS); vae_sha256 is.
    vae_path: str = ""
    # sha256 of that safetensors file, filled by validate() on a fresh run and
    # checked against the file on reload when the path still exists
    vae_sha256: str = ""

    # MAE encoder and training-only reconstruction head (encoder == MAE)
    mae_dim: int = 256
    mae_depth: int = 4
    mae_num_heads: int = 8
    mae_decoder_dim: int = 128
    mae_decoder_depth: int = 2
    mae_recon_weight: float = 0.1

    # token arm: residual-add into RGB patch tokens (built). Appending extra
    # tokens is a possible future sub-flag; selecting it raises for now.
    token_append: bool = False

    # sparse-depth simulation from GT depthmaps during training (sparse.py)
    sim_mode: SparseSimMode = SparseSimMode.RANDOM  # pixel_freq uses the empirical map
    sim_patch_size: int = 14
    # Fraction of patches masked out (invisible). None = unset, which validate()
    # resolves: DEFAULT_SIM_MASK_RATIO for the random/tube modes, or the map's
    # own density for pixel_freq. pixel_freq draws per-pixel from the map and
    # ignores this knob entirely, so passing a value there is an error rather
    # than a number that silently means nothing.
    sim_mask_ratio: float | None = None
    # empirical per-pixel validity-frequency map (sim_mode == PIXEL_FREQ): .npz
    # with key 'freq', [H,W] float32 in [0,1], raw sensor orientation. Loaded and
    # density-checked in sparse.load_freq_map. Empty = unset.
    sim_freq_map_path: str = ""
    # content digest of the map (freq_map_sha256), part of the experiment hash.
    # Filled by validate() on a fresh run; a checkpoint's saved value is checked
    # against the file on reload, so a rebuilt map fails loudly.
    sim_freq_map_sha256: str = ""

    def validate(self) -> None:
        # coerce plain strings (CLI / YAML / tests) to enum members
        self.encoder = EncoderType(self.encoder)
        self.injection = InjectionType(self.injection)
        self.temporal = TemporalType(self.temporal)
        self.norm = NormType(self.norm)
        self.heads = [HeadType(h) for h in self.heads]
        self.sim_mode = SparseSimMode(self.sim_mode)
        if self.enabled and self.injection is InjectionType.HEAD and not self.heads:
            raise ValueError(
                "depth_cond.heads must be non-empty when enabled with head injection"
            )
        if (
            self.enabled
            and self.norm is NormType.FIXED
            and (not math.isfinite(self.norm_constant_m) or self.norm_constant_m <= 0)
        ):
            raise ValueError(
                "depth_cond.norm_constant_m must be finite and positive when "
                f"depth_cond.norm=fixed, got {self.norm_constant_m}"
            )
        if self.enabled and self.encoder in (
            EncoderType.SD2_VAE,
            EncoderType.FLUX2_VAE,
        ):
            weights = pathlib.Path(self.vae_path, SD2_VAE_WEIGHTS)
            if not self.vae_sha256:  # a fresh run: the file is required
                if not self.vae_path:
                    raise ValueError(
                        "--depth-cond.vae-path is required when "
                        f"--depth-cond.encoder={self.encoder.value}"
                    )
                if not weights.is_file():
                    raise ValueError(f"--depth-cond.vae-path has no {weights}")
                self.vae_sha256 = file_sha256(str(weights))
            elif self.vae_path and weights.is_file():
                digest = file_sha256(str(weights))
                if digest != self.vae_sha256:
                    raise ValueError(
                        f"VAE {weights} has sha256 {digest}, but the config "
                        f"expects {self.vae_sha256}: a different VAE than the "
                        "run was trained with"
                    )
        if self.token_append:
            raise NotImplementedError(
                "depth_cond.token_append=True (append extra tokens) is not built; "
                "the residual-add path is the default. Leave token_append=False."
            )
        if self.sim_mode is SparseSimMode.PIXEL_FREQ:
            if not self.sim_freq_map_path:
                raise ValueError(
                    "--depth-cond.sim-freq-map-path is required when "
                    "--depth-cond.sim-mode=pixel_freq"
                )
            if not pathlib.Path(self.sim_freq_map_path).is_file():
                raise ValueError(
                    "--depth-cond.sim-freq-map-path does not exist: "
                    f"{self.sim_freq_map_path}"
                )
            array = _load_freq_array(self.sim_freq_map_path)
            digest = _freq_digest(array)
            # the map IS the density: derive the ratio, never accept a typed one.
            # A non-empty sha256 marks a config that came back from a checkpoint
            # or manifest, where the derived ratio round-trips as a plain float;
            # an empty one marks a fresh config, where any ratio was typed.
            derived = 1.0 - float(array.mean(dtype=np.float64))
            if not self.sim_freq_map_sha256:
                if self.sim_mask_ratio is not None:
                    raise ValueError(
                        "--depth-cond.sim-mask-ratio must not be set when "
                        "--depth-cond.sim-mode=pixel_freq: the density is fixed "
                        f"by the map ({derived:.6f} for {self.sim_freq_map_path}), "
                        "which per-pixel sampling reads directly. Got "
                        f"{self.sim_mask_ratio}; drop the flag"
                    )
                self.sim_freq_map_sha256 = digest
                self.sim_mask_ratio = derived
            else:
                if self.sim_freq_map_sha256 != digest:
                    raise ValueError(
                        f"freq map {self.sim_freq_map_path} has sha256 {digest}, "
                        f"but the config expects {self.sim_freq_map_sha256}; the "
                        "map was rebuilt since this run was configured"
                    )
                if self.sim_mask_ratio is None:
                    self.sim_mask_ratio = derived
                elif abs(self.sim_mask_ratio - derived) > _DERIVED_RATIO_TOL:
                    raise ValueError(
                        f"saved sim_mask_ratio {self.sim_mask_ratio} disagrees "
                        f"with freq map {self.sim_freq_map_path} ({derived:.6f}) "
                        "even though the map's contents match; the saved config "
                        "was hand-edited"
                    )
        if self.sim_mask_ratio is None:
            self.sim_mask_ratio = DEFAULT_SIM_MASK_RATIO
        if not 0.0 <= self.sim_mask_ratio < 1.0:
            raise ValueError(
                f"sim_mask_ratio must be in [0, 1), got {self.sim_mask_ratio}"
            )
        if self.sim_patch_size <= 0:
            raise ValueError(
                f"sim_patch_size must be positive, got {self.sim_patch_size}"
            )
        if self.mae_dim <= 0:
            raise ValueError(f"mae_dim must be positive, got {self.mae_dim}")
        if self.mae_depth <= 0:
            raise ValueError(f"mae_depth must be positive, got {self.mae_depth}")
        if self.mae_num_heads <= 0:
            raise ValueError(
                f"mae_num_heads must be positive, got {self.mae_num_heads}"
            )
        if self.mae_dim % self.mae_num_heads != 0:
            raise ValueError(
                "mae_num_heads must divide mae_dim, got "
                f"mae_num_heads={self.mae_num_heads}, mae_dim={self.mae_dim}"
            )
        if self.mae_decoder_dim <= 0:
            raise ValueError(
                f"mae_decoder_dim must be positive, got {self.mae_decoder_dim}"
            )
        if self.mae_decoder_depth <= 0:
            raise ValueError(
                f"mae_decoder_depth must be positive, got {self.mae_decoder_depth}"
            )
        if not math.isfinite(self.mae_recon_weight) or self.mae_recon_weight < 0:
            raise ValueError(
                "mae_recon_weight must be finite and non-negative, got "
                f"{self.mae_recon_weight}"
            )


@dataclass
class LoRACfg:
    enabled: bool = True
    targets: list[LoRATarget] = field(
        default_factory=lambda: [LoRATarget.Q, LoRATarget.K, LoRATarget.V, LoRATarget.O]
    )
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0

    def validate(self) -> None:
        self.targets = [LoRATarget(t) for t in self.targets]
        if self.enabled and not self.targets:
            raise ValueError("lora.targets must be non-empty when LoRA is enabled")
        if self.enabled and (not math.isfinite(self.alpha) or self.alpha <= 0):
            raise ValueError(
                "lora.alpha must be finite and positive when LoRA is enabled, "
                f"got {self.alpha}"
            )
        # unconditional: a nonsensical rank must never survive into a run,
        # even one that currently has LoRA disabled
        if self.rank <= 0:
            raise ValueError(f"lora.rank must be positive, got {self.rank}")


@dataclass
class EncoderCacheCfg:
    enabled: bool = False
    dir: str = ""

    def validate(self) -> None:
        if self.enabled and not self.dir:
            raise ValueError("encoder_cache.enabled=True requires encoder_cache.dir")


def _pair(name: str, value) -> tuple[float, float]:
    """`value` as (lowest, highest): a list after a round trip through a
    checkpoint or a manifest."""
    pair = tuple(value)
    if len(pair) != 2 or not pair[0] <= pair[1]:
        raise ValueError(f"{name} takes the lowest and the highest value, got {value}")
    return pair


@dataclass
class FaultRangesCfg:
    """What a faulty training clip draws the strengths of its faults from
    (faults.fault_depth), uniformly, integers included. Only the OUTLIER
    numbers come from a paper; the rest are chosen wide and have no
    measurement behind them. Part of the hashed manifest: a run with other
    ranges is another experiment."""

    # odds that a faulty clip carries a given kind (at least one always)
    kind_odds: float = 0.5
    # surface regions per clip, and each one's radius as a share of the median
    # depth of the frame its centre is drawn on
    regions: tuple[int, int] = (1, 4)
    radius: tuple[float, float] = (0.05, 0.4)
    # log factor of a SURFACE_BIAS region: half to twice the depth
    surface_bias: tuple[float, float] = (-0.7, 0.7)
    # RANGE: the quantile of the clip's GT depth the sensor reaches
    range_quantile: tuple[float, float] = (0.3, 0.9)
    # BOUNDARY: pixels between a pixel and the one it reads, and the log
    # depth ratio from which two neighbours count as two surfaces
    boundary_shift: tuple[int, int] = (1, 8)
    boundary_edge: float = 0.1
    # OUTLIER: share of the fed pixels (0-5% and the 5th-95th percentile of
    # the frame's depth are OMNI-DC's, arXiv 2411.19278 appendix F.2)
    outlier_fraction: tuple[float, float] = (0.0, 0.05)
    outlier_quantiles: tuple[float, float] = (0.05, 0.95)
    # SPECKLE: sigma of the log depth at the frame's median depth. It grows
    # in proportion to the depth, up to speckle_growth x that sigma: without
    # the cap the far pixels of an outdoor frame are fed noise only
    speckle: tuple[float, float] = (0.005, 0.05)
    speckle_growth: float = 4.0

    def validate(self) -> None:
        for name in (
            "regions",
            "radius",
            "surface_bias",
            "range_quantile",
            "boundary_shift",
            "outlier_fraction",
            "outlier_quantiles",
            "speckle",
        ):
            setattr(
                self,
                name,
                _pair(f"train.depth_fault_ranges.{name}", getattr(self, name)),
            )
        for name in ("regions", "boundary_shift"):
            lo, hi = getattr(self, name)
            if lo != int(lo) or hi != int(hi) or lo < 1:
                raise ValueError(
                    f"train.depth_fault_ranges.{name} takes two whole numbers from "
                    f"1, got {(lo, hi)}"
                )
            setattr(self, name, (int(lo), int(hi)))
        for name in ("range_quantile", "outlier_fraction", "outlier_quantiles"):
            lo, hi = getattr(self, name)
            if lo < 0.0 or hi > 1.0:
                raise ValueError(
                    f"train.depth_fault_ranges.{name} must lie in [0, 1], got {(lo, hi)}"
                )
        if not 0.0 <= self.kind_odds <= 1.0:
            raise ValueError(
                f"train.depth_fault_ranges.kind_odds must be in [0, 1], got {self.kind_odds}"
            )
        if self.radius[0] <= 0 or self.speckle[0] < 0 or self.speckle_growth <= 0:
            raise ValueError(
                "train.depth_fault_ranges: radius and speckle_growth must be "
                "positive, speckle non-negative"
            )


@dataclass
class TrainCondCfg:
    grad_checkpoint: bool = True
    clip_len: int | None = 10  # repo default: num_views=10 in config/finetune.yaml
    # KV window of the training forward, in frames. None: the parallel causal
    # forward over the whole clip (every frame sees every earlier one). An int:
    # the clip runs one frame at a time through the KV cache, cut to the last
    # `window` frames after every step -- the sliding cache the deployment and
    # scale_drift.py use -- so frames do leave the cache during training. With
    # clips of 10 frames and the parallel forward nothing is ever evicted,
    # which is the regime a recurrent scale token exists for.
    window: int | None = None
    # Truncated backpropagation through time: a training clip runs in chunks
    # of this many frames, each with its own loss and backward pass; the KV
    # cache and the scale state cross a chunk boundary detached, and the
    # optimizer steps once per clip. The forward pass is that of the unbroken
    # clip, so memory stays that of one chunk whatever the clip length. None:
    # one backward pass over the whole clip. Needs train.window. The clip
    # need not be a multiple of it: the last chunk is whatever is left, but
    # not a single frame, which has no temporal loss (finetune_depth.main).
    bptt_chunk: int | None = None
    # Probability that a training clip loses its sparse depth on some frames
    # (scale_token.withhold_depth; training batches only); the other
    # 1 - depth_dropout_p of the clips stay fed on every frame, whatever
    # depth_dropout_kinds lists. Without dropout nothing ever asks the
    # model to hold a scale without measurements -- the dropout the scale
    # token exists for.
    depth_dropout_p: float = 0.0
    # Latest frame the dropout may start at: the start is drawn uniformly in
    # [1, depth_dropout_last_start] (None: [1, S-1]). With a KV window W, a
    # frame t >= start + W has no fed frame left in its cache -- the regime a
    # persistent scale state is for -- so an early start trains it on more
    # frames (16-frame clips, W 8: start <= 7 leaves 8 - start such frames).
    depth_dropout_last_start: int | None = None
    # Dropout shapes a cut clip draws from (DepthDropout). TAIL alone is the
    # 2026-11 recipe, draw for draw; depth_dropout_last_start applies to TAIL
    # only.
    depth_dropout_kinds: list[DepthDropout] = field(
        default_factory=lambda: [DepthDropout.TAIL]
    )
    # Relative frequency of each entry of depth_dropout_kinds among the cut
    # clips (need not sum to 1); None: uniform.
    depth_dropout_weights: list[float] | None = None
    # Probability that a training clip's fed sparse depth carries sensor
    # faults (faults.fault_depth; training batches only, drawn before the
    # dropout and independently of it), and the kinds such a clip draws a
    # random non-empty subset of. The GT and the oracle scale are untouched.
    # The SURFACE kinds need the datasets' world points (view['pts3d']).
    depth_fault_p: float = 0.0
    depth_fault_kinds: list[DepthFault] = field(
        default_factory=lambda: list(DepthFault)
    )
    # Where the SURFACE regions stay over the clip. WORLD is the fault; IMAGE
    # and FRAME are its controls, with the same regions on any one frame.
    depth_fault_placement: FaultPlacement = FaultPlacement.WORLD
    # What a faulty clip draws the strengths of its faults from.
    depth_fault_ranges: FaultRangesCfg = field(default_factory=FaultRangesCfg)
    # Lowest and highest share of the patches a training clip is fed sparse
    # depth on. A clip draws one share for all its frames, log-uniform over
    # the range (sparse.draw_mask_ratio), in place of the one share
    # 1 - depth_cond.sim_mask_ratio that every clip gets when this is None.
    # Training batches only: validation stays at sim_mask_ratio, so its
    # numbers are comparable between runs. For the patch modes of
    # depth_cond.sim_mode only (MetricCfg.validate).
    depth_density_range: tuple[float, float] | None = None
    # Output heads to fully unfreeze during fine-tuning, in BOTH injection
    # arms (the arms stay comparable because this knob is part of the hashed
    # manifest). The pretrained heads must be free to move for the output to
    # become metric; camera/track heads stay frozen (out of scope).
    #
    # Depth only by default. The default depth_train loss reads only the depth
    # head (depth / depth_conf), so an unfrozen point head receives no gradient
    # and never moves: on run be510a2bdb9e7035 point_head was byte-identical to
    # pretrained (0/62 tensors changed) while the log counted it as trainable.
    # Recipes that DO supervise points (finetune_train, distill read
    # pts3d_in_other_view) must add POINT explicitly -- finetune_depth.main()
    # refuses to train them otherwise.
    train_heads: list[HeadType] = field(default_factory=lambda: [HeadType.DEPTH])

    def validate(self) -> None:
        self.train_heads = [HeadType(h) for h in self.train_heads]
        self.depth_dropout_kinds = [DepthDropout(k) for k in self.depth_dropout_kinds]
        self.depth_fault_kinds = [DepthFault(k) for k in self.depth_fault_kinds]
        self.depth_fault_placement = FaultPlacement(self.depth_fault_placement)
        if isinstance(self.depth_fault_ranges, dict):
            # a dict after a round trip through a checkpoint
            self.depth_fault_ranges = FaultRangesCfg(**self.depth_fault_ranges)
        self.depth_fault_ranges.validate()
        if not 0.0 <= self.depth_fault_p <= 1.0:
            raise ValueError(
                f"train.depth_fault_p must be in [0, 1], got {self.depth_fault_p}"
            )
        if self.depth_fault_p > 0 and not self.depth_fault_kinds:
            raise ValueError("train.depth_fault_kinds must name at least one kind")
        if self.depth_density_range is not None:
            # a list after a round trip through a checkpoint or manifest
            self.depth_density_range = tuple(float(d) for d in self.depth_density_range)
            if len(self.depth_density_range) != 2:
                raise ValueError(
                    "train.depth_density_range takes the lowest and the highest "
                    f"density, got {self.depth_density_range}"
                )
            lo, hi = self.depth_density_range
            if not 0.0 < lo <= hi <= 1.0:
                raise ValueError(
                    "train.depth_density_range must satisfy 0 < lowest <= highest "
                    f"<= 1, got {self.depth_density_range}"
                )
        if not self.depth_dropout_kinds:
            raise ValueError("train.depth_dropout_kinds must name at least one kind")
        w = self.depth_dropout_weights
        if w is not None and (
            len(w) != len(self.depth_dropout_kinds)
            or not all(math.isfinite(x) and x >= 0 for x in w)
            or sum(w) <= 0
        ):
            raise ValueError(
                "train.depth_dropout_weights needs one finite weight >= 0 per entry "
                f"of depth_dropout_kinds, not all zero; got {w} for "
                f"{[k.value for k in self.depth_dropout_kinds]}"
            )
        if self.window is not None and self.window < 1:
            raise ValueError(f"train.window must be >= 1 or None, got {self.window}")
        if self.bptt_chunk is not None and (self.bptt_chunk < 2 or self.window is None):
            raise ValueError(
                "train.bptt_chunk must be >= 2 frames and needs train.window, got "
                f"bptt_chunk {self.bptt_chunk}, window {self.window}"
            )
        if (
            self.depth_dropout_last_start is not None
            and self.depth_dropout_last_start < 1
        ):
            raise ValueError(
                "train.depth_dropout_last_start must be >= 1 (frame 0 keeps its "
                f"depth) or None, got {self.depth_dropout_last_start}"
            )
        if not 0.0 <= self.depth_dropout_p <= 1.0:
            raise ValueError(
                f"train.depth_dropout_p must be in [0, 1], got {self.depth_dropout_p}"
            )


@dataclass
class ScaleTokenCfg:
    """An extra special token (after the camera and register tokens) meant to
    hold the clip's global metric scale: a time-invariant latent, as opposed
    to the per-frame structure in the patch tokens."""

    enabled: bool = False
    # frame t's input token = the learned token + a zero-init projection of
    # frame t-1's last-layer output token, so the state survives eviction from
    # the KV cache. False: a plain token, evicted with its frame (the
    # cache-only control). Recurrence needs the one-frame-at-a-time forward,
    # i.e. train.window set.
    recurrent: bool = True
    readout: ScaleReadout = ScaleReadout.AUX
    # weight of the readout loss: L1 between frame t's readout and `target`,
    # a running statistic of the GT depth over frames 0..t
    # (scale_token.scale_readout_loss)
    readout_weight: float = 0.1
    target: ScaleTarget = ScaleTarget.MEDIAN_LOG
    # weight of the readout's temporal loss: L1 between the change of the
    # readout from frame t-1 to t and the change of its target
    # (scale_token.scale_temporal_loss). 0: off, as every run before 2026-12-20
    temporal_weight: float = 0.0
    # a factorised readout multiplies the depth head's map divided by its
    # geometric mean (mean log 0 over the frame) instead of the map as it is:
    # the readout is then the output's scale by construction, not only as far
    # as the readout loss pins it
    normalise: bool = False
    carry: ScaleCarry = ScaleCarry.TOKEN
    # the readout is a Gaussian belief over the log scale: a second output,
    # its log sigma, and the readout loss its negative log likelihood of the
    # target (scale_token.scale_readout_loss) in place of the L1. The output
    # still uses the mean. With carry=readout the state is (mean, log sigma).
    sigma: bool = False
    # K > 0: the readout is a histogram belief over the log scale instead, K
    # fixed bins evenly spaced over log_scale_range. The readout loss is the cross entropy against the target spread
    # over its two nearest bin centres (scale_token.scale_readout_loss); the
    # output uses the histogram's mean. With carry=readout the state is the K
    # probabilities. Not with `sigma`.
    bins: int = 0
    # the bin centres of a histogram span this range of log scale: a frame
    # whose geometric-mean depth is 1.8 cm .. 55 m. Symmetric, so the uniform
    # histogram of a new head has mean 0, as the other heads start. A target
    # outside it is trained as the end bin (train log: scale_target_outside).
    log_scale_range: tuple[float, float] = (-4.0, 4.0)
    # log sigma of a Gaussian belief is kept in this range, softly: 1e-4 (a
    # scale known to 0.01%, well under the 0.3% a fit to the fed depth
    # reaches) .. 150
    log_sigma_range: tuple[float, float] = (-9.2, 5.0)

    def validate(self) -> None:
        self.log_scale_range = _pair(
            "scale_token.log_scale_range", self.log_scale_range
        )
        self.log_sigma_range = _pair(
            "scale_token.log_sigma_range", self.log_sigma_range
        )
        for name in ("log_scale_range", "log_sigma_range"):
            lo, hi = getattr(self, name)
            if not lo < hi:
                raise ValueError(
                    f"scale_token.{name} needs lowest < highest, got {(lo, hi)}"
                )
            setattr(self, name, (float(lo), float(hi)))
        self.readout = ScaleReadout(self.readout)
        self.target = ScaleTarget(self.target)
        self.carry = ScaleCarry(self.carry)
        if not math.isfinite(self.readout_weight) or self.readout_weight < 0:
            raise ValueError(
                "scale_token.readout_weight must be finite and non-negative, got "
                f"{self.readout_weight}"
            )
        if not math.isfinite(self.temporal_weight) or self.temporal_weight < 0:
            raise ValueError(
                "scale_token.temporal_weight must be finite and non-negative, got "
                f"{self.temporal_weight}"
            )
        if not self.enabled:
            return
        if self.temporal_weight > 0 and self.readout is ScaleReadout.NONE:
            raise ValueError("scale_token.temporal_weight > 0 needs a readout")
        if self.readout is ScaleReadout.AUX and self.readout_weight == 0:
            raise ValueError(
                "scale_token.readout=aux with readout_weight 0 trains a readout "
                "nothing reads; set a weight or readout=none"
            )
        if self.readout is ScaleReadout.NONE and self.readout_weight > 0:
            raise ValueError(
                "scale_token.readout_weight > 0 needs a readout (aux or factorised)"
            )
        if self.sigma and (
            self.readout is ScaleReadout.NONE or self.readout_weight == 0
        ):
            raise ValueError(
                "scale_token.sigma needs a readout with a weighted loss: only "
                "the likelihood trains a sigma"
            )
        if self.bins < 0 or self.bins == 1:
            raise ValueError(
                f"scale_token.bins must be 0 or at least 2, got {self.bins}"
            )
        if self.bins and self.sigma:
            raise ValueError(
                "scale_token.bins and scale_token.sigma are two beliefs: set one"
            )
        if self.bins and (
            self.readout is ScaleReadout.NONE or self.readout_weight == 0
        ):
            raise ValueError(
                "scale_token.bins needs a readout with a weighted loss: only "
                "the cross entropy trains a histogram"
            )
        if self.normalise and self.readout is not ScaleReadout.FACTORISED:
            raise ValueError("scale_token.normalise needs readout=factorised")
        if self.target is ScaleTarget.ORACLE and not self.normalise:
            raise ValueError(
                "scale_token.target=oracle needs scale_token.normalise: without "
                "it the depth head's map can carry the scale and the target is 0"
            )
        if self.target is ScaleTarget.ORACLE and self.readout_weight == 0:
            raise ValueError(
                "scale_token.target=oracle with readout_weight 0: the depth "
                "losses do not reach the readout, nothing would train it"
            )
        if self.carry is ScaleCarry.READOUT and not (
            self.recurrent and self.readout is not ScaleReadout.NONE
        ):
            raise ValueError(
                "scale_token.carry=readout needs a recurrent token with a readout"
            )


@dataclass
class RayHeadCfg:
    """A head that predicts every patch's unit ray direction in the frame's
    own camera coordinates (depth_cond.rays): the field of view as an output,
    supervised from the intrinsics alone. Auxiliary: nothing reads it at
    inference, the depth output is unchanged."""

    enabled: bool = False
    # weight of the angle (radians) to the intrinsics' directions
    # (rays.ray_direction_loss)
    weight: float = 0.1

    def validate(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError(
                f"ray_head.weight must be finite and non-negative, got {self.weight}"
            )
        if self.enabled and self.weight == 0:
            raise ValueError(
                "ray_head.enabled with weight 0 trains a head nothing reads"
            )


@dataclass
class MetricCfg:
    depth_cond: DepthCondCfg = field(default_factory=DepthCondCfg)
    lora: LoRACfg = field(default_factory=LoRACfg)
    encoder_cache: EncoderCacheCfg = field(default_factory=EncoderCacheCfg)
    train: TrainCondCfg = field(default_factory=TrainCondCfg)
    scale_token: ScaleTokenCfg = field(default_factory=ScaleTokenCfg)
    ray_head: RayHeadCfg = field(default_factory=RayHeadCfg)

    def validate(self) -> "MetricCfg":
        self.depth_cond.validate()
        self.lora.validate()
        self.encoder_cache.validate()
        self.train.validate()
        self.scale_token.validate()
        self.ray_head.validate()
        if (
            self.train.depth_density_range is not None
            and self.depth_cond.sim_mode
            not in (SparseSimMode.RANDOM, SparseSimMode.TUBE_MASK)
        ):
            raise ValueError(
                "train.depth_density_range draws a share of the patches, so it "
                "needs depth_cond.sim_mode random or tube_mask, got "
                f"{self.depth_cond.sim_mode.value}"
            )
        if (
            self.scale_token.enabled
            and self.scale_token.recurrent
            and self.train.window is None
        ):
            raise ValueError(
                "scale_token.recurrent trains only through the one-frame-at-a-time "
                "forward: set train.window (frames kept in the KV cache)"
            )
        return self


# ---------------------------------------------------------------------------
# Experiment identity.
#
# manifest = the flattened config itself, minus an explicit blacklist of
# fields that don't change the trained model (save paths, logging cadence).
# hash = SHA-256 over the manifest. The hash names the experiment and its
# save directory; the entrypoint fails fast on a directory collision, so a
# finished experiment is never silently re-run. The manifest is written to
# disk and to wandb, where callers filter runs for comparisons (e.g.
# head-vs-token pairs that agree on every other knob).
# ---------------------------------------------------------------------------


def experiment_manifest(cfg, exclude: tuple[str, ...] = ()) -> dict:
    """Flatten any config dataclass into a JSON-serializable {dotted.key: value}
    dict, dropping the blacklisted top-level field names in `exclude`."""
    d = dataclasses.asdict(cfg)
    for k in exclude:
        d.pop(k, None)
    flat: dict = {}

    def _jsonable(v):
        # recursive: enums/Paths must be converted at ANY nesting depth
        # (e.g. tuple[Path, ...] dataset roots), else json.dumps in
        # experiment_hash raises TypeError
        if isinstance(v, enum.Enum):
            return v.value
        if isinstance(v, pathlib.Path):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [_jsonable(x) for x in v]
        return v

    def _flatten(prefix: str, obj: dict) -> None:
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                _flatten(key, v)
            else:
                flat[key] = _jsonable(v)

    _flatten("", d)
    return flat


# Length of the short, human-facing experiment id (hex chars of the full
# hash). 16 hex = 64 bits: collision-free at any realistic experiment count,
# still short enough for a directory name. This is the SINGLE source of truth
# for the truncation -- every consumer (dir name, wandb run name, logs) uses
# experiment_id() rather than slicing the hash itself, so the length can never
# desync between call sites.
SHORT_HASH_LEN = 16


def experiment_hash(manifest: dict) -> str:
    """Canonical full SHA-256 over a manifest dict. Same config <=> same hash;
    any changed knob changes the hash. This is
    the authoritative identity (used for equality checks); for naming/display
    use experiment_id()."""
    blob = json.dumps(manifest, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def experiment_id(manifest: dict) -> str:
    """Short, human-facing experiment id: the first SHORT_HASH_LEN hex chars of
    experiment_hash. The one place display-length truncation is defined, so dir
    names, wandb run names, and logs stay in lockstep."""
    return experiment_hash(manifest)[:SHORT_HASH_LEN]
