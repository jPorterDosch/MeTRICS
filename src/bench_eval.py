"""End-of-training video-depth benchmark: the Video Depth Anything datasets
(Sintel, ScanNet, KITTI, Bonn, NYUv2 stills) scored under three protocols,
over a sweep of sparse-depth densities, on the per-frame KV-cache (streaming) path.

Streaming only, on purpose. StreamVGGT.forward -- the "offline" full-sequence
pass -- applies the same causal mask the cache reproduces incrementally, so
for this model the two are one function up to kernel numerics; there is no
streaming-vs-offline gap to measure (unlike VDA, whose offline model attends
bidirectionally). The full forward also materialises an [S*P, S*P] mask
(~24 GB at 110 frames, 58 GB at the 170-frame TAE sequences) and would OOM.

Called once from finetune_depth.run() on the final weights (and in the
--epochs 0 pure-eval path), never per epoch. Everything is logged under
"final_bench/<dataset>/<mode>/d<density%>/<protocol>_<metric>" next to the
val_* series, and written to <output_dir>/bench_results.json
with the per-sequence rows behind every mean.

Protocol definitions live in eval.protocols; dataset constants and loading
in eval.vda_benchmark. This module only orchestrates: sparse depth simulation,
inference, sharding over ranks, aggregation, and the point-cloud snapshots.

Cameras: TAE and the cloud snapshots use the GT cameras the preparer writes
into every manifest (benchmark_cameras.py), except SPOT, which has none and
renders with the predicted ones; the model's predicted cameras
are stored in the snapshots but never scored -- the camera head is frozen
and reads fine-tuned tokens, so its output is not a result.

Sparse depth: one TUBE_MASK patch mask per sequence (the same pixels in every
frame, like a static sensor pattern, so no mask flicker leaks into the TAE),
drawn from a seed fixed by (dataset, sequence, density) -- the identical
pixel set for every mode, every checkpoint and every baseline arm.

With bench.sensor the sparse depth is what that sensor recorded instead (the
sets whose manifests carry one: hammer, kitti_sensor, void_*), and a density
is the share of the frame, in the same patches, on which its map is kept:
1.0 feeds the whole map. Every row also has `completion`: MAE and RMSE in
millimetres, the numbers of the depth-completion literature.
"""

from __future__ import annotations

import dataclasses
import json
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object

from dust3r.inference import loss_of_one_batch
from eval import protocols as P
from eval import provenance as PROV
from eval.spot_benchmark import SpotSequence
from eval.spot_benchmark import load_views as spot_views
from eval.spot_benchmark import split_sensor_depth as spot_split
from eval.spot_benchmark import window as spot_window
from eval.vda_benchmark import (
    SPECS,
    BenchSpec,
    Sequence,
    attach_sensor_depth,
    bench_root_ok,
    build_views,
    gt_stack,
    load_manifest,
    model_to_gt,
    scaled_intrinsics,
)
from streamvggt.depth_cond.config import SparseSimMode
from streamvggt.depth_cond.sparse import _patch_mask, simulate_sparse_depth
from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri

to_primitive = PROV.to_primitive

# the code this process imported: fingerprinted at import, because the
# benchmark may only run at the end of a multi-day training run, when the
# working tree can have moved on
CODE_AT_IMPORT = PROV.code_fingerprint()

_BENCH_ROOT = Path("/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/bench")
_SPOT_ROOT = Path("/lustre/isaac24/proj/UTK0516/metrics_data/spot_data")

PROTOCOLS = ("published", "sparse_aligned", "metric")
# trees that reproduce one baseline table and are never benchmark datasets:
# sintel_bgr (VDA's channel-swapped colour files), nyuv2_full (the whole
# 480x640 frame; the benchmark's loaders apply the Eigen crop to it anyway)
REPRODUCE_ONLY = ("sintel_bgr", "nyuv2_full")
MODE_STREAM = "stream"  # the only mode; kept in the keys so a baseline arm's offline rows can sit next to it


@dataclass
class BenchmarkCfg:
    """The end-of-training benchmark. Not part of the experiment identity:
    it reads the trained weights and changes nothing upstream of them."""

    enabled: bool = False
    root: Path = _BENCH_ROOT
    """Benchmark tree from datasets_preprocess/prepare_vda_benchmark.py."""
    datasets: tuple[str, ...] = ("sintel", "scannet", "kitti", "bonn_all", "nyuv2")
    """bonn_all (all 26 Bonn sequences) is what Video Depth Anything's Bonn
    numbers are over; `bonn` is DepthCrafter's 5-sequence list, kept for that
    comparison (see README, "What reproducing VDA showed about the data")."""
    densities: tuple[float, ...] = (0.01, 0.05, 0.40)
    """Sparse depth densities (fraction of patches visible) swept per sequence. 5%
    is the training density; 40% is SPOT's real sensor."""
    sensor: str | None = None
    """Feed the depth this sensor recorded (a key of the manifests' `sensors`,
    as `points` on void_1500_test) in place of a draw from the GT. Every
    dataset of `datasets` must have it. `densities` then thin the sensor's
    map to that share of the frame; 1.0 is the whole map."""
    tae_datasets: tuple[str, ...] = (
        "sintel",
        "scannet",
        "kitti",
        "bonn_all",
        "scannet_500",
        "kitti_500",
        "bonn_all_500",
        "bonn",
        "bonn_500",
    )
    """Datasets scored for TAE (both definitions), per density -- every video
    dataset, whenever it is also in `datasets`. ScanNet uses VDA's TAE
    manifest (100 x 170 consecutive frames, its own pass; the only split VDA
    reports TAE on); every other one is scored on the predictions of its
    main pass with the GT cameras the preparer attached, so those rows are
    ours-only until the baselines are run."""
    clouds_per_dataset: int = 2
    """Sequences per dataset snapshotted as re-renderable .npz (+ .glb)."""
    cloud_frames: int = 32
    cloud_density: float = 0.05
    """The density whose streaming pass is snapshotted; must be swept."""
    image_size: int = 518
    """Long side the model runs at (dust3r load_images_for_eval convention)."""
    window: int | None = None
    """KV cache window of the streaming pass, in frames. None: unbounded, as
    every row before 2026-12. A run trained with train.window was scored with
    more cached frames than it ever trained on; this scores it as deployed."""
    seed: int = 42
    """Seed of every sparse-depth draw (and SPOT hold-out). Part of the
    benchmark, NOT the training seed: every checkpoint and every baseline arm
    gets the identical pixels whatever seed it was trained with."""
    patch_size: int = 14
    """Sparse-depth patch size of the TUBE_MASK draw, fixed for the same
    reason (not the run's depth_cond.sim_patch_size)."""
    max_sequences: int = 0
    """Cap on sequences per dataset, for smoke tests. 0 = all."""
    spot: bool = True
    """Also score the real-sensor SPOT sequences (eval/spot_benchmark.py):
    the model is fed the real sensor depth minus a held-out share, scored on
    that share (metric + sparse_aligned; no dense GT, no TAE)."""
    spot_root: Path = _SPOT_ROOT
    spot_sequences: tuple[str, ...] = ("seq_0", "seq_1")
    spot_starts: tuple[int, ...] = (0, 998)
    """Window starts (raw frame index). 0 is the most static stretch of the
    Oscar seq 0 capture and 998 the most dynamic (eval_all.sh's choice)."""
    spot_frames: int = 110
    spot_stride: int = 2
    """SPOT walks fast; every 2nd raw frame, as the SPOT GIFs."""
    spot_holdout: float = 0.1
    """Share of each frame's valid sensor pixels held out for scoring."""
    spot_max_depth: float = 10.0
    spot_gifs: bool = True
    """Write <out>/bench_gifs/spot_<seq>_<start>.gif per window: RGB | sensor |
    prediction | rel. error vs sensor | confidence (eval/spot_gif.py)."""
    spot_framing: str = "portrait"
    """portrait: the whole upright frame at 392x518 (full scene). landscape_crop:
    the top 4:3 window at 518x392, as the earlier SPOT GIFs. Not comparable."""

    def validate(self) -> "BenchmarkCfg":
        reproduce_only = [d for d in self.datasets if d in REPRODUCE_ONLY]
        if reproduce_only:
            raise ValueError(
                f"bench.datasets {reproduce_only} exist only to reproduce a "
                "baseline's published number (src/bench_baselines.py reproduce)"
            )
        unknown = [d for d in self.datasets if d not in SPECS]
        if unknown:
            raise ValueError(
                f"bench.datasets has unknown entries {unknown}; known: {list(SPECS)}"
            )
        if self.window is not None and self.window < 1:
            raise ValueError(f"bench.window must be >= 1 or None, got {self.window}")
        if not self.datasets:
            raise ValueError("bench.datasets is empty")
        if not self.densities:
            raise ValueError("bench.densities is empty")
        for d in self.densities:
            if not 0.0 < d <= 1.0:
                raise ValueError(f"bench.densities entries must be in (0, 1], got {d}")
        bad_tae = [d for d in self.tae_datasets if d not in SPECS or not SPECS[d].video]
        if bad_tae:
            raise ValueError(
                f"bench.tae_datasets must be video datasets from {list(SPECS)}, got {bad_tae}"
            )
        if self.clouds_per_dataset > 0 and self.cloud_density not in self.densities:
            raise ValueError(
                f"bench.cloud_density {self.cloud_density} is not one of the swept "
                f"densities {self.densities}"
            )
        if self.cloud_frames <= 0:
            raise ValueError(
                f"bench.cloud_frames must be positive, got {self.cloud_frames}"
            )
        if self.patch_size <= 0:
            raise ValueError(
                f"bench.patch_size must be positive, got {self.patch_size}"
            )
        if self.image_size % 14 != 0:
            raise ValueError(
                f"bench.image_size must be a multiple of 14, got {self.image_size}"
            )
        if self.spot:
            if not self.spot_sequences or not self.spot_starts:
                raise ValueError("bench.spot needs spot_sequences and spot_starts")
            if self.spot_frames < 2 or self.spot_stride < 1:
                raise ValueError(
                    f"bench.spot_frames >= 2 and spot_stride >= 1, got {self.spot_frames}, {self.spot_stride}"
                )
            if self.spot_framing not in ("portrait", "landscape_crop"):
                raise ValueError(
                    f"bench.spot_framing must be portrait|landscape_crop, got {self.spot_framing!r}"
                )
            if not 0.0 < self.spot_holdout < 1.0:
                raise ValueError(
                    f"bench.spot_holdout must be in (0, 1), got {self.spot_holdout}"
                )
        if self.max_sequences < 0:
            raise ValueError(
                f"bench.max_sequences must be >= 0, got {self.max_sequences}"
            )
        return self


def density_key(density: float) -> str:
    """0.05 -> 'd5', 0.4 -> 'd40', 0.01 -> 'd1'."""
    return f"d{density * 100:g}"


# ---------------------------------------------------------------------------
# sparse depth + inference
# ---------------------------------------------------------------------------
def _sparse_seed(base_seed: int, tag: str, density: float) -> int:
    return (
        base_seed * 1_000_003 + zlib.crc32(tag.encode()) + int(round(density * 10_000))
    ) % (2**31)


def attach_sparse_depth(
    views: list[dict],
    density: float,
    tag: str,
    patch_size: int,
    base_seed: int,
    device: torch.device,
) -> float:
    """Replace the views' sparse depth with a fresh TUBE_MASK draw at
    `density`, seeded by (tag, density), and return the realized density
    (GT holes lower it below the requested value)."""
    for v in views:
        v.pop("sparse_depth", None)
        v.pop("sparse_depth_mask", None)
    seed = _sparse_seed(base_seed, tag, density)
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        simulate_sparse_depth(
            views,
            mode=SparseSimMode.TUBE_MASK,
            patch_size=patch_size,
            mask_ratio=1.0 - density,
        )
    masks = torch.stack([v["sparse_depth_mask"][0] for v in views])
    return float(masks.to(torch.float32).mean())


def thin_sensor_depth(
    views: list[dict],
    density: float,
    tag: str,
    patch_size: int,
    base_seed: int,
    device: torch.device,
) -> None:
    """Keep the views' sparse depth -- a real sensor's map, from
    attach_sensor_depth -- only inside one TUBE_MASK patch draw at `density`,
    seeded as attach_sparse_depth seeds its own: the sensor's values on the
    share of the frame the model was trained to be given. Unlike that draw,
    the patches are not limited to pixels with ground truth, so the sensor
    keeps what it measured where the GT has nothing."""
    seed = _sparse_seed(base_seed, tag, density)
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        height, width = views[0]["sparse_depth_mask"].shape[-2:]
        visible = _patch_mask(1, height, width, patch_size, 1.0 - density, device)
    for v in views:
        mask = v["sparse_depth_mask"] & visible
        v["sparse_depth_mask"] = mask
        v["sparse_depth"] = v["sparse_depth"] * mask


def feed_depth(
    cfg: BenchmarkCfg,
    views: list[dict],
    seq: Sequence,
    spec: BenchSpec,
    density: float,
    tag: str,
    device: torch.device,
) -> float:
    """Give the views their sparse depth for one density -- a draw from the
    GT, or with bench.sensor that sensor's map, thinned below density 1 --
    and return the share of the pixels that are fed."""
    if cfg.sensor is None:
        return attach_sparse_depth(
            views, density, tag, cfg.patch_size, cfg.seed, device
        )
    attach_sensor_depth(views, seq, spec, cfg.sensor)
    if density < 1.0:
        thin_sensor_depth(views, density, tag, cfg.patch_size, cfg.seed, device)
    masks = torch.stack([v["sparse_depth_mask"][0] for v in views])
    return float(masks.to(torch.float32).mean())


@dataclass
class Prediction:
    depth: np.ndarray  # [S,h,w] metres, model resolution
    conf: np.ndarray  # [S,h,w]
    w2c: np.ndarray  # [S,3,4] predicted world->cam
    K: np.ndarray  # [S,3,3] predicted intrinsics at model resolution
    output: str = "depth"
    """"depth" (metres) or "disparity": a baseline's native output, held in
    `depth` as-is. Decides how the protocols read it (score_sequence); only
    a depth output can be scored under `metric`."""
    at_gt: np.ndarray | None = None
    """The same prediction already on the GT grid [S,H,W], when the caller
    has it at a better resolution than `depth` (a baseline predicting at
    frame resolution): `published` / `metric` / TAE then use it instead of
    resizing `depth` up again. `depth` stays the sparse-fit copy."""


def predict_on_gt(
    net, accelerator: Accelerator, views: list[dict], gt_hw, amp: bool = True
) -> Prediction:
    """predict(), with the prediction also put on the GT grid when the views
    are whole frames of an uncropped manifest (resized to the frame, then
    cropped to the GT region: VDA's --hard_crop), so every protocol and TAE
    reads the GT-registered map."""
    pred = predict(net, accelerator, views, amp)
    box = views[0].get("gt_box")
    if box is not None:
        pred.at_gt = model_to_gt(pred.depth, tuple(gt_hw), box)
    return pred


def predict(
    net, accelerator: Accelerator, views: list[dict], amp: bool = True
) -> Prediction:
    """One streaming pass over a sequence: the per-frame KV-cache path
    (MetricStreamVGGT.inference via loss_of_one_batch(inference=True)),
    i.e. deployment. `amp` is the run's own --amp."""
    with torch.no_grad():
        result = loss_of_one_batch(
            views,
            net,
            None,
            accelerator,
            inference=True,
            symmetrize_batch=False,
            use_amp=amp,
        )
    preds = result["pred"]
    depth = (
        torch.stack([p["depth"][0] for p in preds]).squeeze(-1).float().cpu().numpy()
    )
    conf = torch.stack([p["depth_conf"][0] for p in preds]).float().cpu().numpy()
    h, w = depth.shape[-2:]
    enc = torch.stack(
        [p["camera_pose"].detach().float().cpu() for p in preds], dim=1
    )  # [1,S,9]
    extri, intri = pose_encoding_to_extri_intri(enc, (h, w))
    del result, preds
    return Prediction(depth, conf, extri[0].numpy(), intri[0].numpy())


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _sparse_arrays(views: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    depth = torch.stack([v["sparse_depth"][0] for v in views]).float().cpu().numpy()
    mask = torch.stack([v["sparse_depth_mask"][0] for v in views]).bool().cpu().numpy()
    return depth, mask


def score_sequence(
    spec: BenchSpec,
    seq: Sequence,
    gt: np.ndarray,
    views: list[dict],
    pred: Prediction,
    mode: str,
    density: float,
    realized: float,
    sensor: str | None = None,
) -> tuple[dict, np.ndarray]:
    """One row: the three protocols for one (sequence, mode, density), plus
    the published-aligned depth, which score_tae_sequence takes so the
    resize + per-video least squares run once per (sequence, density).
    `sensor` is what fed the views (bench.sensor; None: a draw from the GT),
    written into the row."""
    H, W = gt.shape[1:]
    box = views[0].get("gt_box")  # whole-frame input (build_views)
    pred_gt = (
        pred.at_gt if pred.at_gt is not None else model_to_gt(pred.depth, (H, W), box)
    )
    if pred_gt.shape != gt.shape:
        raise ValueError(f"prediction {pred_gt.shape} does not match gt {gt.shape}")
    sparse_depth, sparse_mask = _sparse_arrays(views)
    sparse_mask_gt = model_to_gt(sparse_mask, (H, W), box, mask=True)
    disparity = pred.output == "disparity"
    published, aligned = P.published_metrics(
        P.as_disparity(pred_gt, pred.output), gt, spec.max_depth
    )
    sparse_depth_gt, sparse_scored, sparse_clipped = P.sparse_aligned_depth(
        pred.depth,
        sparse_depth,
        sparse_mask,
        pred_gt,
        sparse_mask_gt,
        gt,
        spec.max_depth,
        native_disparity=disparity,
    )
    sparse = dataclasses.replace(
        P.vda_frame_metrics(sparse_depth_gt, gt, sparse_scored),
        clipped=sparse_clipped,
    )
    # an affine-invariant disparity has no metric scale: nothing to score.
    # Every GT-valid pixel, the fed ones too, as depth completion is scored
    # (KITTI DC, NYUv2) and as `published` does; only sparse_aligned holds the
    # fed pixels out, because it is fitted on them
    metric = P.EMPTY if disparity else P.metric_metrics(pred_gt, gt, spec.max_depth)
    depth_range = (spec.min_depth, spec.max_depth)
    nothing = np.zeros_like(gt, dtype=bool)
    row = {
        "dataset": spec.name,
        "sequence": seq.name,
        "mode": mode,
        "density": density,
        "realized_density": realized,
        "sensor": sensor,
        "frames": int(gt.shape[0]),
        "published": published.as_dict(),
        "sparse_aligned": sparse.as_dict(),
        "metric": metric.as_dict(),
        # MAE and RMSE in mm, the depth-completion literature's numbers, on
        # the depth each protocol scores: aligned per video, aligned per
        # frame to the fed pixels (which it holds out), and as predicted
        "completion": {
            "published": P.completion_metrics(aligned, gt, *depth_range),
            "sparse_aligned": P.completion_metrics(
                sparse_depth_gt, gt, *depth_range, scored=sparse_scored
            ),
            "metric": P.completion_metrics(
                pred_gt, gt, *depth_range, scored=nothing if disparity else None
            ),
        },
    }
    return row, aligned


def has_cameras(seq: Sequence) -> bool:
    """Every frame carries K -- what TAE needs to be scored at all. Poses may
    be missing or non-finite (ScanNet's -inf on tracking failure, a Bonn
    mocap gap): the TAE functions handle those per pair (score_tae_sequence:
    upstream's 0 only on VDA's TAE manifest, otherwise the pair is dropped)."""
    return len(seq.frames) > 1 and all(fr.K is not None for fr in seq.frames)


def _pose_or_nan(pose: np.ndarray | None) -> np.ndarray:
    return np.full((4, 4), np.nan) if pose is None else pose


def score_tae_sequence(
    spec: BenchSpec,
    seq: Sequence,
    gt: np.ndarray,
    pred: Prediction,
    mode: str,
    density: float,
    realized: float,
    aligned: np.ndarray | None = None,
) -> dict:
    """One TAE row on the published-aligned depth, both definitions.
    On VDA's own TAE manifest (the uncropped-frame ScanNet split, the only one
    with a published number), tae_vda is upstream's verbatim: K as written
    (their eval does not shift the principal point for the 8/11 crop) and a
    pair touching a non-finite pose scored 0. Everywhere else it uses the
    crop-corrected K and drops such pairs, like tae_ours, since there is no
    upstream number to match and both quirks only bias it. `aligned` is
    score_sequence's published-aligned depth when the main pass already
    computed it."""
    H, W = gt.shape[1:]
    if aligned is None:
        pred_gt = (
            pred.at_gt if pred.at_gt is not None else model_to_gt(pred.depth, (H, W))
        )
        _, aligned = P.published_metrics(
            P.as_disparity(pred_gt, pred.output), gt, spec.max_depth
        )
    Ks_raw = [fr.K for fr in seq.frames]
    if any(k is None for k in Ks_raw):
        raise ValueError(f"{spec.name}/{seq.name}: TAE manifest frames lack K")
    poses = [_pose_or_nan(fr.pose) for fr in seq.frames]
    bad_pairs = sum(
        1
        for a, b in zip(poses, poses[1:])
        if not (np.isfinite(a).all() and np.isfinite(b).all())
    )
    Ks_ours = [scaled_intrinsics(k, spec.crop, (H, W), (H, W)) for k in Ks_raw]
    parity = spec.tae_json is not None and seq.rgb_uncropped
    valid = P.gt_valid_mask(gt, spec.max_depth)
    tae_abs, tae_sq = P.tae_ours(aligned, valid, Ks_ours, poses)
    return {
        "dataset": spec.name,
        "sequence": seq.name,
        "mode": mode,
        "density": density,
        "realized_density": realized,
        "frames": int(gt.shape[0]),
        "tae_vda": (
            P.tae_vda(aligned, Ks_raw, poses)
            if parity
            else P.tae_vda(aligned, Ks_ours, poses, bad_pose_pairs_score_zero=False)
        ),
        "tae_ours": tae_abs,
        "tae_ours_sq": tae_sq,
        # pairs touching a non-finite pose: scored 0 in tae_vda on VDA's TAE
        # manifest, dropped everywhere else and always in tae_ours
        "tae_bad_pose_pairs": bad_pairs,
    }


# ---------------------------------------------------------------------------
# SPOT (real sensor, held-out scoring)
# ---------------------------------------------------------------------------
class _SpotSpec:
    name = "spot"


_SPOT_SPEC = _SpotSpec()


def _spot_gif(
    path: Path, views: list[dict], sensor: np.ndarray, pred: Prediction, title: str
) -> None:
    """GIF of one SPOT window; a failure costs the GIF, never the scores."""
    with PROV.display_only():
        from eval.spot_gif import write_spot_gif

    try:
        imgs = torch.stack([v["img"][0] for v in views]).float().cpu()
        rgb = (
            (imgs * 255.0)
            .round()
            .clamp(0, 255)
            .permute(0, 2, 3, 1)
            .to(torch.uint8)
            .numpy()
        )
        with PROV.display_only():
            write_spot_gif(path, rgb, sensor, pred.depth, pred.conf, title)
    except Exception as e:  # noqa: BLE001
        print(
            f"[bench] GIF for {title} failed ({type(e).__name__}: {e}); scores kept",
            flush=True,
        )


def spot_missing(cfg: BenchmarkCfg) -> list[str]:
    """SPOT sequences requested but absent (as "spot/<seq>")."""
    if not cfg.spot:
        return []
    return [
        f"spot/{s}"
        for s in cfg.spot_sequences
        if not (Path(cfg.spot_root) / s / "color").is_dir()
    ]


def score_spot_window(
    seq: SpotSequence,
    sensor: np.ndarray,
    fed: np.ndarray,
    held: np.ndarray,
    pred: Prediction,
    max_depth: float,
) -> dict:
    """One SPOT row, scored on the held-out sensor pixels at model
    resolution: `metric` (raw prediction) and `sparse_aligned` (per-frame
    scale+shift fitted on the fed pixels). No `published` -- a per-video
    fit to the held-out pixels would be fitting to the answer key."""
    gt_held = np.where(held, sensor, 0.0).astype(np.float32)
    fed_depth = np.where(fed, sensor, 0.0).astype(np.float32)
    metric = P.metric_metrics(pred.depth, gt_held, max_depth)
    sparse = P.sparse_aligned_metrics(
        pred.depth, fed_depth, fed, pred.depth, fed, gt_held, max_depth
    )
    return {
        "dataset": "spot",
        "sequence": seq.name,
        "mode": MODE_STREAM,
        "frames": len(seq),
        "fed_density": float(fed.mean()),
        "held_pixels": int(held.sum()),
        "metric": metric.as_dict(),
        "sparse_aligned": sparse.as_dict(),
    }


def aggregate_spot(rows: list[dict]) -> dict[str, float]:
    """spot/stream/real/<protocol>_<metric>: mean over windows."""
    if not rows:
        return {}
    base = f"spot/{MODE_STREAM}/real"
    out = {
        f"{base}/n_windows": float(len(rows)),
        f"{base}/fed_density": _mean([r["fed_density"] for r in rows]),
    }
    for proto in ("metric", "sparse_aligned"):
        for m in P.METRIC_NAMES:
            out[f"{base}/{proto}_{m}"] = _mean([r[proto][m] for r in rows])
        out[f"{base}/{proto}_n_scored"] = float(
            sum(1 for r in rows if np.isfinite(r[proto]["abs_rel"]))
        )
    return out


# ---------------------------------------------------------------------------
# point-cloud snapshots
# ---------------------------------------------------------------------------
def save_cloud(
    path: Path,
    spec: BenchSpec,
    seq: Sequence,
    views: list[dict],
    pred: Prediction,
    density: float,
    mode: str,
    n_frames: int,
    score_mask: np.ndarray | None = None,
) -> Path:
    """Everything needed to re-render the first n_frames of a sequence later
    (render_clouds.py): RGB, predicted depth + confidence, the sparse depth, the GT
    at model resolution, predicted cameras and the GT cameras when the
    manifest carries them. Compressed npz, one per (sequence, density)."""
    n = min(n_frames, len(views))
    rgb = torch.stack([(v["img"][0] * 255.0).round().clamp(0, 255) for v in views[:n]])
    payload = {
        "rgb": rgb.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy(),
        "pred_depth": pred.depth[:n].astype(np.float32),
        "pred_conf": pred.conf[:n].astype(np.float32),
        "sparse_depth": torch.stack([v["sparse_depth"][0] for v in views[:n]])
        .float()
        .cpu()
        .numpy(),
        "sparse_mask": torch.stack([v["sparse_depth_mask"][0] for v in views[:n]])
        .bool()
        .cpu()
        .numpy(),
        "gt_depth": torch.stack([v["depthmap"][0] for v in views[:n]])
        .float()
        .cpu()
        .numpy(),
        "gt_valid": torch.stack([v["valid_mask"][0] for v in views[:n]])
        .bool()
        .cpu()
        .numpy(),
        # pixels the viewer's per-frame stats and error colouring use: the
        # scored ones (SPOT: the held-out sensor pixels), else all GT-valid
        **(
            {"score_mask": score_mask[:n].astype(bool)}
            if score_mask is not None
            else {}
        ),
        "K_pred": pred.K[:n].astype(np.float32),
        "w2c_pred": pred.w2c[:n].astype(np.float32),
        "frames": np.array([str(fr.image) for fr in seq.frames[:n]]),
        "dataset": np.array(spec.name),
        "sequence": np.array(seq.name),
        "density": np.array(density, dtype=np.float32),
        "mode": np.array(mode),
    }
    if all("camera_intrinsics" in v and "camera_pose" in v for v in views[:n]):
        payload["K_gt"] = (
            torch.stack([v["camera_intrinsics"][0] for v in views[:n]])
            .float()
            .cpu()
            .numpy()
        )
        payload["pose_gt"] = (
            torch.stack([v["camera_pose"][0] for v in views[:n]]).float().cpu().numpy()
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def _render_cloud(path: Path) -> None:
    # trimesh via visual_util; imported here so this module stays importable
    # (and testable) without the GLB stack
    with PROV.display_only():
        from render_clouds import render_npz

    try:
        with PROV.display_only():
            render_npz(path)
    except Exception as e:  # the snapshot is the deliverable; a GLB is a convenience
        print(f"[bench] GLB render of {path.name} failed ({e}); npz kept", flush=True)


def _render_viewers(paths: list[Path], results: Path) -> None:
    """The interactive .html per snapshot (cloud_viewer.py): error /
    confidence / sparse-input colouring, GT toggle, frame slider, and the
    sequence's rows next to the dataset means -- hence written AFTER
    bench_results.json exists, unlike the GLB."""
    with PROV.display_only():
        from cloud_viewer import write_html

    for path in paths:
        try:
            with PROV.display_only():
                write_html(path, results=results)
        except Exception as e:
            print(
                f"[bench] HTML viewer for {path.name} failed ({e}); npz kept",
                flush=True,
            )


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
_mean = P.finite_mean


def aggregate(rows: list[dict], tae_rows: list[dict]) -> dict[str, float]:
    """Per (dataset, mode, density): mean over sequences of every metric,
    keyed "<dataset>/<mode>/d<pct>/<protocol>_<metric>", plus the sequence
    count, realized density and both TAEs. NaN where nothing scored."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault(
            (r["dataset"], r["mode"], density_key(r["density"])), []
        ).append(r)
    out: dict[str, float] = {}
    for (ds, mode, dk), rs in sorted(groups.items()):
        base = f"{ds}/{mode}/{dk}"
        out[f"{base}/n_sequences"] = float(len(rs))
        out[f"{base}/realized_density"] = _mean([r["realized_density"] for r in rs])
        for proto in PROTOCOLS:
            for m in P.METRIC_NAMES:
                out[f"{base}/{proto}_{m}"] = _mean([r[proto][m] for r in rs])
            out[f"{base}/{proto}_frames"] = _mean([r[proto]["frames"] for r in rs])
            # frames aligned to a constant by the s >= 0 bound, summed over the
            # sequences (0 outside sparse_aligned; absent in pre-2026-10-18 rows)
            out[f"{base}/{proto}_clipped_frames"] = float(
                sum(r[proto].get("clipped", 0.0) for r in rs)
            )
            # _mean skips NaN rows (e.g. a 1% KITTI frame set whose sparse
            # patches all miss the LiDAR), so n_sequences can overstate what a
            # protocol's mean covers; this is the count actually averaged
            out[f"{base}/{proto}_n_scored"] = float(
                sum(1 for r in rs if np.isfinite(r[proto]["abs_rel"]))
            )
        # "completion_<protocol>_...": the depth-completion literature's MAE
        # and RMSE, named apart from "<protocol>_rmse" above because they are
        # computed differently -- millimetres, GT from min_depth up, and the
        # mean over the FRAMES of the split rather than over its sequences
        for proto in PROTOCOLS:
            done = [c for r in rs if (c := r["completion"][proto])["frames"]]
            frames = sum(c["frames"] for c in done)
            for m in ("mae_mm", "rmse_mm"):
                out[f"{base}/completion_{proto}_{m}"] = (
                    sum(c[m] * c["frames"] for c in done) / frames
                    if frames
                    else float("nan")
                )
            out[f"{base}/completion_{proto}_frames"] = float(frames)
    tgroups: dict[tuple[str, str, str], list[dict]] = {}
    for r in tae_rows:
        tgroups.setdefault(
            (r["dataset"], r["mode"], density_key(r["density"])), []
        ).append(r)
    for (ds, mode, dk), rs in sorted(tgroups.items()):
        base = f"{ds}/{mode}/{dk}"
        out[f"{base}/tae_n_sequences"] = float(len(rs))
        for m in ("tae_vda", "tae_ours", "tae_ours_sq", "tae_bad_pose_pairs"):
            out[f"{base}/{m}"] = _mean([r.get(m) for r in rs])
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _prepare_sequence(
    spec: BenchSpec, seq: Sequence, size: int, device
) -> tuple[np.ndarray, list[dict]]:
    gt = gt_stack(seq, spec)
    views = build_views(seq, spec, gt, size, device)
    for v in views:  # ImgNorm [-1,1] -> [0,1], as _prepare_batch does for training
        v["img"] = (v["img"] + 1.0) / 2.0
    return gt, views


def tae_window(
    spec: BenchSpec, seq: Sequence, gt: np.ndarray, pred: Prediction
) -> tuple[Sequence, np.ndarray, Prediction]:
    """The scored [lo:hi] window of a TAE clip that was predicted IN FULL, as
    VDA does it (infer.py runs all 192 frames, eval_tae.py scores 10..180):
    the model has its context before frame lo, so warm-up is not scored."""
    lo, hi = spec.tae_range
    win = Sequence(seq.dataset, seq.name, seq.frames[lo:hi], seq.rgb_uncropped)
    sl = Prediction(
        pred.depth[lo:hi],
        pred.conf[lo:hi],
        pred.w2c[lo:hi],
        pred.K[lo:hi],
        output=pred.output,
        at_gt=None if pred.at_gt is None else pred.at_gt[lo:hi],
    )
    return win, gt[lo:hi], sl


def refuse_other_window(output_dir: str, window: int | None) -> None:
    """Raise when <output_dir>/bench_results.json was scored with another KV
    cache window (bench.window; None, also for results older than the option,
    is the unbounded cache). The two are different rows of a table, and a
    table reads the file by its path alone."""
    prior = Path(output_dir) / "bench_results.json"
    if not prior.exists():
        return
    with open(prior) as f:
        scored = json.load(f).get("config", {}).get("window")
    if scored != window:
        raise FileExistsError(
            f"{prior} was scored with bench.window={scored}; this scoring has "
            f"bench.window={window} and would replace it. Give it another "
            "output directory."
        )


def run_benchmark(
    model: torch.nn.Module,
    accelerator: Accelerator,
    cfg: BenchmarkCfg,
    mcfg,
    output_dir: str,
    step: int,
    amp: bool = True,
    weights: str | None = None,
    trained: dict | None = None,
) -> dict[str, float]:
    """Score every configured dataset and log/write the results. Sequences
    are sharded round-robin over ranks and the per-sequence rows gathered on
    the main process, so a multi-GPU run finishes proportionally faster.
    Sparse draws use cfg.seed / cfg.patch_size, never the run's training
    values; `amp` is the run's own --amp. `weights` names what is scored
    (checkpoint file, or a description), written into the results, with
    `trained` (how far its training had got: LoadedRun.trained)."""
    # code and precision of THIS scoring
    provenance = {
        "commit": CODE_AT_IMPORT,
        "weights": weights,
        "trained": trained,
        **PROV.device_info(),
        "manifests": PROV.manifest_hashes(
            cfg.root,
            [SPECS[d] for d in cfg.datasets],
        ),
    }
    if provenance["autocast_dtype"] not in (None, "bfloat16"):
        # dust3r.inference autocasts to fp16 below compute capability 8: the
        # same checkpoint then scores differently from its bf16 training and
        # validation, and from every other benchmark run
        raise RuntimeError(
            f"benchmark needs a bf16 GPU (A40/H100); this is {provenance['gpu']} "
            f"({provenance['autocast_dtype']} autocast)"
        )
    cfg.validate()
    refuse_other_window(output_dir, cfg.window)
    missing = bench_root_ok(cfg.root, cfg.datasets, cfg.tae_datasets)
    missing += spot_missing(cfg)
    if missing:
        raise FileNotFoundError(
            f"bench enabled but inputs missing: {missing} (manifests under {cfg.root}: "
            "run datasets_preprocess/prepare_vda_benchmark.py; spot/* under "
            f"{cfg.spot_root}: --bench.spot-root, or --bench.no-spot)"
        )
    net = accelerator.unwrap_model(model)
    net.eval()
    if cfg.window is not None:
        if not hasattr(net, "inference_window"):
            raise ValueError(
                "bench.window needs a MetricStreamVGGT (its inference_window)"
            )
        net.inference_window = cfg.window
    device = accelerator.device
    rank, world = accelerator.process_index, accelerator.num_processes
    seed = cfg.seed
    cloud_dir = Path(output_dir) / "bench_clouds"

    rows: list[dict] = []
    tae_rows: list[dict] = []
    seconds: dict[str, float] = {}
    tae_skipped: dict[str, int] = {}
    # Per-sequence failures (a corrupt frame, a CUDA OOM on a long stream)
    # are recorded and skipped rather than raised: the ranks meet at the
    # gather below, and a rank that died on its shard would leave the others
    # waiting there forever -- at the end of a multi-day run.
    failed: list[dict] = []
    cloud_paths: list[Path] = []

    def _guard(tag: str, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- see above
            if device.type == "cuda":
                torch.cuda.empty_cache()
            failed.append({"sequence": tag, "error": f"{type(e).__name__}: {e}"})
            print(f"[bench] FAILED {tag}: {type(e).__name__}: {e}", flush=True)
            return None

    for name in cfg.datasets:
        spec = SPECS[name]
        t0 = time.time()
        # a malformed manifest costs that dataset, not the whole run (every
        # rank reads the same file, so they all skip it alike)
        seqs = (
            _guard(f"{spec.name}/<manifest>", lambda: load_manifest(cfg.root, spec))
            or []
        )
        if cfg.max_sequences:
            seqs = seqs[: cfg.max_sequences]
        for gi in range(rank, len(seqs), world):
            seq = seqs[gi]
            tag = f"{spec.name}/{seq.name}"

            def _one_sequence(seq=seq, gi=gi, tag=tag):
                gt, views = _prepare_sequence(spec, seq, cfg.image_size, device)
                # TAE on the main pass for datasets without a dedicated TAE
                # manifest (ScanNet's separate pass is below)
                main_tae = spec.name in cfg.tae_datasets and spec.tae_json is None
                if main_tae and not has_cameras(seq):
                    main_tae = False
                    tae_skipped[spec.name] = tae_skipped.get(spec.name, 0) + 1
                    accelerator.print(f"[bench] {tag}: missing GT camera(s); no TAE")
                new_rows, new_tae = [], []
                for density in cfg.densities:
                    realized = feed_depth(cfg, views, seq, spec, density, tag, device)
                    pred = predict_on_gt(net, accelerator, views, gt.shape[1:], amp)
                    row, aligned = score_sequence(
                        spec,
                        seq,
                        gt,
                        views,
                        pred,
                        MODE_STREAM,
                        density,
                        realized,
                        cfg.sensor,
                    )
                    new_rows.append(row)
                    if main_tae:
                        new_tae.append(
                            score_tae_sequence(
                                spec,
                                seq,
                                gt,
                                pred,
                                MODE_STREAM,
                                density,
                                realized,
                                aligned,
                            )
                        )
                    if gi < cfg.clouds_per_dataset and density == cfg.cloud_density:
                        path = (
                            cloud_dir
                            / f"{spec.name}_{seq.name}_{density_key(density)}_{MODE_STREAM}.npz"
                        )
                        # the viewer's stats on the pixels `metric` scores:
                        # every GT-valid one (save_cloud's default)
                        save_cloud(
                            path,
                            spec,
                            seq,
                            views,
                            pred,
                            density,
                            MODE_STREAM,
                            cfg.cloud_frames,
                        )
                        _render_cloud(path)
                        cloud_paths.append(path)
                    del pred
                del views
                # rows land only once the whole sequence scored, so a failure
                # mid-sweep cannot leave a sequence with some densities and
                # not others
                rows.extend(new_rows)
                tae_rows.extend(new_tae)
                accelerator.print(
                    f"[bench] {tag}: {len(seq)} frames done ({time.time() - t0:.0f}s into {name})"
                )

            _guard(tag, _one_sequence)
        if spec.name in cfg.tae_datasets and spec.tae_json:
            tseqs = (
                _guard(
                    f"{spec.name}/tae/<manifest>",
                    # every listed frame (192): predicted in full, scored on
                    # the [lo:hi] window (tae_window), as VDA does
                    lambda: load_manifest(cfg.root, spec, tae=True, tae_slice=False),
                )
                or []
            )
            if cfg.max_sequences:
                tseqs = tseqs[: cfg.max_sequences]
            for gi in range(rank, len(tseqs), world):
                seq = tseqs[gi]
                tag = f"{spec.name}/tae/{seq.name}"
                if not has_cameras(seq):
                    tae_skipped[spec.name] = tae_skipped.get(spec.name, 0) + 1
                    accelerator.print(f"[bench] {tag}: missing GT intrinsics; skipped")
                    continue

                def _one_tae_sequence(seq=seq, tag=tag):
                    gt, views = _prepare_sequence(spec, seq, cfg.image_size, device)
                    new_tae = []
                    for density in cfg.densities:
                        realized = feed_depth(
                            cfg, views, seq, spec, density, tag, device
                        )
                        pred = predict_on_gt(net, accelerator, views, gt.shape[1:], amp)
                        win, win_gt, win_pred = tae_window(spec, seq, gt, pred)
                        new_tae.append(
                            score_tae_sequence(
                                spec,
                                win,
                                win_gt,
                                win_pred,
                                MODE_STREAM,
                                density,
                                realized,
                            )
                        )
                        del pred
                    del views
                    tae_rows.extend(new_tae)
                    accelerator.print(f"[bench] {tag}: {len(seq)} frames predicted")

                _guard(tag, _one_tae_sequence)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        seconds[name] = time.time() - t0

    spot_rows: list[dict] = []
    if cfg.spot:
        t0 = time.time()
        wins = [(s_, st) for s_ in cfg.spot_sequences for st in cfg.spot_starts]
        if cfg.max_sequences:
            wins = wins[: cfg.max_sequences]
        for wi in range(rank, len(wins), world):
            seq_name, start = wins[wi]
            tag = f"spot/{seq_name}@{start}"

            def _one_spot(seq_name=seq_name, start=start, wi=wi, tag=tag):
                seq = spot_window(
                    cfg.spot_root / seq_name, start, cfg.spot_frames, cfg.spot_stride
                )
                views, sensor = spot_views(
                    seq, device, cfg.spot_framing, cfg.image_size
                )
                fed, held = spot_split(
                    views,
                    sensor,
                    cfg.spot_holdout,
                    _sparse_seed(seed, tag, cfg.spot_holdout),
                )
                pred = predict(net, accelerator, views, amp)
                row = score_spot_window(
                    seq, sensor, fed, held, pred, cfg.spot_max_depth
                )
                row["framing"] = cfg.spot_framing
                if cfg.spot_gifs:
                    gif = (
                        Path(output_dir) / "bench_gifs" / f"spot_{seq_name}_{start}.gif"
                    )
                    _spot_gif(gif, views, sensor, pred, seq.name)
                # one snapshot per window: the starts are chosen to differ
                # (static vs dynamic), so each needs its own cloud
                if cfg.clouds_per_dataset > 0:
                    path = cloud_dir / f"spot_{seq_name}_{start}_real_{MODE_STREAM}.npz"
                    realized = float(fed.mean())
                    save_cloud(
                        path,
                        _SPOT_SPEC,
                        seq,
                        views,
                        pred,
                        realized,
                        MODE_STREAM,
                        cfg.cloud_frames,
                        score_mask=held,
                    )
                    _render_cloud(path)
                    cloud_paths.append(path)
                # last: a window whose snapshot failed is in `failed` only,
                # like the VDA path, never also aggregated
                spot_rows.append(row)
                del pred, views
                accelerator.print(f"[bench] {tag}: {len(seq)} frames done")

            _guard(tag, _one_spot)
        seconds["spot"] = time.time() - t0

    accelerator.wait_for_everyone()
    if world > 1:
        spot_rows = [r for part in gather_object([spot_rows]) for r in part]
        rows = [r for part in gather_object([rows]) for r in part]
        tae_rows = [r for part in gather_object([tae_rows]) for r in part]
        seconds_all = gather_object([seconds])
        seconds = {
            k: max(s.get(k, 0.0) for s in seconds_all)
            for k in {*cfg.datasets, *(("spot",) if cfg.spot else ())}
        }
        skipped_all = gather_object([tae_skipped])
        tae_skipped = {}
        for part in skipped_all:
            for k, v in part.items():
                tae_skipped[k] = tae_skipped.get(k, 0) + v
        failed = [f for part in gather_object([failed]) for f in part]
        # a manifest failure is hit by every rank; keep one entry per tag
        failed = list({f["sequence"]: f for f in failed}.values())
        cloud_paths = [
            Path(p)
            for part in gather_object([[str(p) for p in cloud_paths]])
            for p in part
        ]

    result = aggregate(rows, tae_rows)
    for name, sec in seconds.items():
        result[f"{name}/seconds"] = float(sec)
    for name, n in tae_skipped.items():
        result[f"{name}/tae_skipped_sequences"] = float(n)
    result["failed_sequences"] = float(len(failed))
    result.update(aggregate_spot(spot_rows))

    if accelerator.is_main_process:
        accelerator.log({f"final_bench/{k}": v for k, v in result.items()}, step=step)
        out = Path(output_dir) / "bench_results.json"
        with open(out, "w") as f:
            json.dump(
                {
                    "config": to_primitive(cfg),
                    **provenance,
                    # taken now, after scoring: the code that ran, including
                    # modules imported lazily during the run
                    "code_files": PROV.loaded_code(),
                    "step": step,
                    "aggregate": result,
                    "rows": rows,
                    "tae_rows": tae_rows,
                    "spot_rows": spot_rows,
                    "failed": failed,
                },
                f,
                indent=2,
                sort_keys=True,
            )
        accelerator.print(f"[bench] wrote {out}")
        _render_viewers(cloud_paths, out)
        if failed:
            accelerator.print(
                f"[bench] {len(failed)} sequence(s) FAILED and were skipped -- see bench_results.json"
            )
        for k in sorted(result):
            if k.endswith(
                (
                    "published_abs_rel",
                    "sparse_aligned_abs_rel",
                    "metric_abs_rel",
                    "tae_vda",
                    "tae_ours",
                )
            ):
                accelerator.print(f"[bench] {k}: {result[k]:.4f}")
    return result
