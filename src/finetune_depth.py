# --------------------------------------------------------
# MeTRIC: fine-tune depth-conditioned StreamVGGT (LoRA + DepthConditioner).
# Head-injection (control) and token-injection (proposed) launch from this
# same entrypoint with only --depth-cond.injection changed. Each run is named
# by a canonical SHA over its config; directory collisions fail fast so a
# finished experiment is never silently re-run, and the manifest is logged to
# wandb where runs can be filtered for comparison.
# Adapted from finetune.py (CUT3R/DUSt3R training code).
# --------------------------------------------------------
import datetime
import json
import math
import os
import time
from functools import partial
from collections import defaultdict
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: compute nodes have no display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import wandb
from torch.utils.data import DataLoader

from streamvggt.loss import LossConfig, Recipe
from dust3r.inference import loss_of_one_batch  # noqa
import dust3r.utils.path_to_croco  # noqa: F401
import croco.utils.misc as misc  # noqa
from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler  # noqa

import tyro

from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.utils import gather_object
from datetime import timedelta
import torch.multiprocessing

from streamvggt.depth_cond import (
    DepthCondCfg,
    EncoderCacheCfg,
    HeadType,
    LoRACfg,
    MetricCfg,
    MetricStreamVGGT,
    ScaleReadout,
    ScaleTarget,
    RayHeadCfg,
    ScaleTokenCfg,
    TrainCondCfg,
    draw_mask_ratio,
    experiment_hash,
    experiment_id,
    experiment_manifest,
    seed_everything,
    simulate_sparse_depth,
)
from streamvggt.depth_cond.faults import fault_depth
from streamvggt.depth_cond.rays import angular_error_deg, ray_direction_loss
from streamvggt.depth_cond.scale_token import (
    scale_readout_loss,
    scale_temporal_loss,
    withhold_depth,
)
from streamvggt.models.streamvggt import StreamCarry
from eval.boundary import boundary_f1, fed_pixel_metrics
from eval.temporal_consistency.metrics import depth_evaluation, tae
from streamvggt.teacher import TeacherCfg, TeacherModel, build_teacher
import model_io
from finetune import save_current_code, setup_for_distributed  # reuse
from bench_eval import BenchmarkCfg, run_benchmark, spot_missing
from eval.vda_benchmark import bench_root_ok
from val_images import ValImageSampler, clip_dataset_label, clip_predictions
from visual_util import predictions_to_glb
from streamvggt.datasets import (
    CatDataset,
    DatasetName,
    MultiDatasetConfig,
    Split,
    TransformName,
    get_data_loader,
)
from train_utils import picklable_args, resolve_output_dir, to_primitive

torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12
torch.multiprocessing.set_sharing_strategy("file_system")

printer = get_logger(__name__, log_level="DEBUG")

# kept under its historical name: visualize_depth.py / visualize_spot.py import
# it from here
_clip_predictions = clip_predictions

WANDB_PROJECT = "MeTRIC"
WANDB_ENTITY = "sparse_representation_learning"

# Preprocessed datasets on the ISAAC project filesystem. Kept as one constant
# so a mixture entry is a dataset name rather than a repeated absolute path.
_DATA_ROOT = Path("/lustre/isaac24/proj/UTK0516/metrics_data/processed")

# Everything rebuilt as video lives HERE, not under _DATA_ROOT:
# metrics_data/processed is owned by hqi with mode drwxr-sr-x, so this uid
# cannot create directories in it (the preprocess job failed with EACCES doing
# exactly that), and its trees are written to a sibling root via
# METRICS_PROCESSED_ROOT. Fold this back into _DATA_ROOT once processed/ is
# group-writable -- both are on the same Lustre mount, so the move is
# metadata-only.
#
# _DATA_ROOT still holds the PRE-REBUILD ScanNet++: 228 scenes of ~143 thinned
# iPhone frames plus DSLR stills, against ~637 contiguous iPhone frames per
# scene here. Both paths exist and both load, so pointing ScanNet++ at
# _DATA_ROOT trains on the old selection with nothing to show for it but a
# smaller dataset -- which is why the two roots are named for what they hold
# rather than for which dataset lives in them.
_REBUILT_ROOT = Path("/lustre/isaac24/proj/UTK0516/metrics_data/processed_jd")

# The training aspect-ratio list (config/train.yaml verbatim). Shared by every
# dataset in a mixture -- CatDataset requires agreement -- and not specific to
# any one of them despite where it was first introduced.
_TRAIN_RESOLUTIONS = (
    (518, 392),
    (518, 336),
    (518, 294),
    (518, 266),
    (518, 210),
    (518, 154),
    (392, 518),
    (336, 518),
    (294, 518),
    (266, 518),
)


@dataclass
class FinetuneDepthCfg:
    """Depth-conditioned StreamVGGT fine-tuning. All depth-conditioning /
    LoRA / cache knobs live in the nested dataclasses (tyro exposes them as
    e.g. --depth-cond.injection, --lora.rank)."""

    depth_cond: DepthCondCfg = field(default_factory=DepthCondCfg)
    lora: LoRACfg = field(default_factory=LoRACfg)
    encoder_cache: EncoderCacheCfg = field(default_factory=EncoderCacheCfg)
    train: TrainCondCfg = field(default_factory=TrainCondCfg)
    scale_token: ScaleTokenCfg = field(default_factory=ScaleTokenCfg)
    ray_head: RayHeadCfg = field(default_factory=RayHeadCfg)
    # frozen monocular teacher for the edge-aware loss (--loss.edge-weight);
    # run online on every training and validation frame (streamvggt.teacher)
    teacher: TeacherCfg = field(default_factory=TeacherCfg)

    # checkpointing / identity
    pretrained: str = "../ckpt/checkpoints.pth"
    resume: str | None = None
    save_dir: str = "../checkpoints"
    exp_group: str = "metric_depth_cond"
    """Experiment / sweep label. Every run sharing it is bucketed under one group
    in the wandb UI and nests its runs under ``<save_dir>/<exp_group>/<run_id>``; the
    run_id (config hash) distinguishes the individual arms within the sweep, so a
    whole ablation ladder gets one --exp-group. Naming only -- NOT part of the
    config hash."""

    # optimization
    seed: int = 42
    batch_size: int = 1
    accum_iter: int = 1
    epochs: int = 10
    start_epoch: int = 0
    start_step: int = 0
    weight_decay: float = 0.05
    lr: float = 1e-5
    min_lr: float = 1e-7
    warmup_epochs: float = 0.5
    amp: int = 1

    # data -- the datasets are a nested config of parallel per-dataset tuples
    # (tyro exposes --dataset.root A B, --dataset.dataset arkitscenes_lowres
    # arkitscenes_highres, --dataset.epoch-size 4500 2250, ...); entry i of
    # every tuple describes dataset i and lengths are validated up front. It is
    # the single source of truth for num_views/resolution (shared across the
    # mixture); build with dataset.build_all() and concatenate -- no eval.
    # Default mixture: the three datasets preprocessed on the cluster today --
    # ScanNet++ (mesh-rendered depth), TartanAir (synthetic, outdoor, sky) and
    # ScanNet (real sensor). The previous default pointed at ARKitScenes under
    # ../data/train/, which does not exist here; recover it per-run with
    #   --train-dataset.root <lowres> <highres>
    #   --train-dataset.dataset arkitscenes_lowres arkitscenes_highres
    #   --train-dataset.stride-range 1 8 1 8 --train-dataset.epoch-size 4500 2250
    #   --train-dataset.highres-root <highres> None
    #
    # Each stride_range is that loader's own default, preserved from the DUSt3R
    # max_interval it replaced: ScanNet++ 3 (its frames are already a decimated
    # selection of the capture), TartanAir 20 (rendered at a constant high rate,
    # so adjacent frames are near-duplicates), ScanNet 8, ARKitScenes 8.
    #
    # epoch_size is the `N @` weight, and the slices are per DOMAIN rather than
    # per directory: 1125 each to ScanNet++, TartanAir and ScanNet, and 1125 to
    # ARKitScenes split 750/375 between its lowres and highres variants (the
    # DUSt3R recipe's 2:1). Giving the two ARKitScenes directories a full share
    # each would hand one sensor 2/5 of the mixture for being preprocessed
    # twice. Total stays 4,500 samples/epoch, so the step budget the schedule
    # is sized against (15 epochs = 67,500 steps) is unchanged by this addition.
    #
    # highres_root is passed EXPLICITLY for the lowres entry and must stay that
    # way. The lowres loader subtracts the highres scene list from its own so
    # the two variants partition the scenes; left at None it falls back to the
    # DUSt3R sibling convention (ROOT + "_highres") and, per arkitscenes.py,
    # "silently skipped when absent" -- a wrong path would not raise, it would
    # quietly leave the highres scenes in BOTH datasets. Given these trees sit
    # under a non-standard root, that failure is a real possibility.
    #
    # ScanNet trains on the official v2 train list only (1201 scenes): the
    # 312 official val scenes, which share scans_train on disk, are held out
    # for val_dataset below, and scans_test is the benchmark's.
    train_dataset: MultiDatasetConfig = field(
        default_factory=lambda: MultiDatasetConfig(
            root=(
                _REBUILT_ROOT / "processed_scannetpp",
                _DATA_ROOT / "processed_tartanair",
                _DATA_ROOT / "processed_scannet",
                _REBUILT_ROOT / "processed_arkitscenes",
                _REBUILT_ROOT / "processed_arkitscenes_highres",
            ),
            dataset=(
                DatasetName.SCANNETPP,
                DatasetName.TARTANAIR,
                DatasetName.SCANNET,
                DatasetName.ARKITSCENES_LOWRES,
                DatasetName.ARKITSCENES_HIGHRES,
            ),
            stride_range=((1, 3), (1, 20), (1, 8), (1, 8), (1, 8)),
            epoch_size=(1125, 1125, 1125, 750, 375),
            highres_root=(
                None,
                None,
                None,
                _REBUILT_ROOT / "processed_arkitscenes_highres",
                None,
            ),
            num_views=10,
            resolution=_TRAIN_RESOLUTIONS,
            split=Split.TRAIN,
            aug_crop=16,
            transform=TransformName.SEQ_COLOR_JITTER,
            n_corres=0,
            scannet_official_split="train",
        )
    )

    # The default mirrors the original recipe's test slice:
    # 1000 @ ARKitScenes lowres, split test, single (518, 392) resolution,
    # num_views 4, seed 42 (per-__getitem__ reseed -> deterministic clips).
    # Note Split.VAL does not exist -- the dataset classes only accept
    # TRAIN/TEST (highres maps TEST to its Validation/ tree on disk).
    # Default val: ScanNet v2's official val scenes (312, under scans_train,
    # excluded from training above). It used to be scans_test, which holds the
    # video-depth benchmark's ScanNet scenes, so checkpoint-best was selected
    # on benchmark scenes. ARKitScenes was dropped as the default when its raw
    # dataset was found to be ~5.7TB; runs can still override per-experiment
    # (the hammer sweep passes --val-dataset.* explicitly).
    val_dataset: MultiDatasetConfig = field(
        default_factory=lambda: MultiDatasetConfig(
            root=(_DATA_ROOT / "processed_scannet",),
            dataset=(DatasetName.SCANNET,),
            # TEST split must be (1, 1): consecutive frames, enforced by
            # DatasetConfig.validate() and the dataset constructors
            stride_range=((1, 1),),
            epoch_size=(1000,),
            num_views=4,
            resolution=((518, 392),),
            split=Split.TEST,
            n_corres=0,
            seed=42,
            scannet_official_split="val",
        )
    )

    num_workers: int = 12
    fixed_length: bool = True
    benchmark: bool = False

    # Training objective. tyro exposes the knobs as e.g. --loss.recipe,
    # --loss.pixel-loss, --loss.conf-alpha. The default recipe is DEPTH_TRAIN
    # (DepthTrainLoss: temporal depth-gradient consistency + depth accuracy);
    # pass --loss.recipe finetune_train for the historical
    #   ConfLoss(Regr3DPose(L21, norm_mode='?avg_dis'), alpha=0.2) + FinetuneLoss()
    loss: LossConfig = field(default_factory=LossConfig)

    # Validation configuration
    val_freq: int = 1

    # logging / saving cadence (not part of the experiment identity)
    print_freq: int = 10
    save_freq: float = 0.1

    # visualization: export predicted-depth point clouds (.glb) during the
    # val / streaming-eval passes to <output_dir>/glb/. Off by default; the
    # cap bounds how many clips are written per pass (accumulated over the
    # first batches). Not part of the experiment identity.
    export_glb: bool = False
    export_glb_max_clips: int = 4

    # visualization: per-validation-pass [image | prediction | GT depth] panels
    # logged to wandb, stratified over the configured val datasets. This is the
    # whole knob -- how many panels per pass; 0 disables. Not part of the
    # experiment identity.
    val_log_images: int = 5

    # end-of-training video-depth benchmark (Sintel / ScanNet / KITTI / Bonn /
    # NYUv2 under the published, sparse-aligned and metric protocols, over a
    # prompt-density sweep; see bench_eval.py). Off by default; runs once on
    # the final weights, never per epoch. Not part of the experiment identity.
    bench: BenchmarkCfg = field(default_factory=BenchmarkCfg)

    # derived at startup (do not set on the CLI)
    output_dir: str = ""


# Blacklist: the only fields that do NOT define the experiment (output naming,
# logging cadence, worker counts, resume bookkeeping). Everything else in the
# config -- nested depth_cond/lora/cache/train blocks included -- is hashed.
_NON_IDENTITY_FIELDS = (
    "save_dir",
    "exp_group",
    "output_dir",
    "resume",
    "start_epoch",
    "start_step",
    "print_freq",
    "save_freq",
    "num_workers",
    "benchmark",
    "export_glb",
    "export_glb_max_clips",
    "val_log_images",
    "bench",
)

# Nested manifest keys that do not define the experiment. The freq map is
# identified by depth_cond.sim_freq_map_sha256; its path differs per machine
# (Oscar vs ISAAC checkouts), so it is recorded in manifest.json but not hashed.
# paths whose CONTENT is hashed instead (sim_freq_map_sha256, vae_sha256)
_NON_IDENTITY_KEYS = ("depth_cond.sim_freq_map_path", "depth_cond.vae_path")


def build_manifest(cfg: FinetuneDepthCfg) -> dict:
    # Every knob that could change training is hashed, new ones included:
    # the teacher / edge-loss / ScanNet-split fields (2026-10-17) change the
    # hash of every configuration, so runs from before them cannot --resume
    # on this code. Accepted, in favour of a hash that never omits anything.
    manifest = experiment_manifest(cfg, exclude=_NON_IDENTITY_FIELDS)
    for key in _NON_IDENTITY_KEYS:
        manifest.pop(key, None)
    return manifest


def _validate_resume_identity(cfg: FinetuneDepthCfg, manifest: dict) -> None:
    if not cfg.resume:
        return
    manifest_path = Path(cfg.resume).resolve().parent / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"missing owning manifest for resume: {manifest_path}")
    try:
        with manifest_path.open() as handle:
            owner = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"cannot parse owning manifest for resume: {manifest_path}: {error}"
        ) from error
    if not isinstance(owner, dict):
        raise RuntimeError(
            f"owning manifest for resume must be a JSON object: {manifest_path}"
        )

    owner = {
        key: value
        for key, value in owner.items()
        if key not in ("experiment_hash", "experiment_id", *_NON_IDENTITY_KEYS)
    }
    missing = object()
    drift = []
    for key in sorted(set(owner) | set(manifest)):
        old, new = owner.get(key, missing), manifest.get(key, missing)
        if old != new:
            old_value = "<missing>" if old is missing else repr(old)
            new_value = "<missing>" if new is missing else repr(new)
            drift.append(f"{key}: owner={old_value}, current={new_value}")
    if drift:
        raise ValueError("resume config identity drift: " + "; ".join(drift))


def build_train_loader(
    args: FinetuneDepthCfg,
    split: Split,
    accelerator,
    batch_size: int | None = None,
) -> torch.utils.data.DataLoader:
    """Build the dataset mixture (one CatDataset over every configured
    dataset, mirroring the original `N @ ds1 + M @ ds2` recipes) and wrap it
    in the batched-sampler loader. batch_size overrides args.batch_size when
    given.
    """
    if batch_size is None:
        batch_size = args.batch_size
    match split:
        case Split.TRAIN:
            printer.info("Building train datasets %s", args.train_dataset)
            train_datasets = args.train_dataset.build_all()
            train_dataset = (
                train_datasets[0]
                if len(train_datasets) == 1
                else CatDataset(train_datasets)
            )
            return get_data_loader(
                train_dataset,
                batch_size=batch_size,
                num_workers=args.num_workers,
                shuffle=True,
                drop_last=True,
                accelerator=accelerator,
                fixed_length=args.fixed_length,
                seed=args.seed,
            )
        case Split.TEST:
            printer.info("Building validation datasets %s", args.val_dataset)
            val_datasets = args.val_dataset.build_all()
            val_dataset = (
                val_datasets[0] if len(val_datasets) == 1 else CatDataset(val_datasets)
            )
            # Evaluation always uses consecutive frames: TEST-split datasets
            # require stride_range=(1, 1) (enforced at config validation and
            # dataset construction), so every dataset built here is temporal
            # by birth -- no loader-side forcing, and cross-view "temporal"
            # metrics are unrepresentable.
            # shuffle=True is still deterministic here: every draw in
            # CustomRandomSampler comes from a rng seeded by the epoch number
            # (epoch + 788), and ResizedDataset's 1000-slot mapping from
            # epoch + 777 -- val_loop pins both with set_epoch(0) each pass.
            # (make_sampler raises NotImplementedError on shuffle=False.)
            return _test_loader(val_dataset, args, accelerator, batch_size)

        case _:
            raise ValueError(f"Expected split in {list(Split)}, got: {split}.")


def _test_loader(
    dataset, args: FinetuneDepthCfg, accelerator, batch_size: int
) -> torch.utils.data.DataLoader:
    """The evaluation loader settings, in one place (shared by the combined
    TEST loader and the per-dataset val loaders)."""
    return get_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=False,
        accelerator=accelerator,
        fixed_length=args.fixed_length,
    )


def build_val_loaders(
    args: FinetuneDepthCfg,
    accelerator,
    batch_size: int | None = None,
) -> list[torch.utils.data.DataLoader]:
    """One loader per configured val dataset -- never a CatDataset.

    CatDataset concatenates into a flat index space and CustomRandomSampler
    shuffles that space globally, so at batch_size > 1 a batch mixes datasets
    (~88% of batches for a 50/50 pair at batch_size 4). The criterion reduces
    over the whole batch, so such a batch has no honest per-dataset loss. One
    dataset per loader makes homogeneity structural rather than hoped-for, and
    val_loop asserts it per batch.

    A single-dataset config delegates to build_train_loader: same dataset
    object, same sampler, same seed as before this split existed."""
    if len(args.val_dataset.dataset) == 1:
        return [build_train_loader(args, Split.TEST, accelerator, batch_size)]

    printer.info("Building per-dataset validation loaders %s", args.val_dataset)
    if batch_size is None:
        batch_size = args.batch_size
    return [
        _test_loader(dataset, args, accelerator, batch_size)
        for dataset in args.val_dataset.build_all()
    ]


def build_model(
    args: FinetuneDepthCfg,
    mcfg: MetricCfg,
    device: torch.device,
    load_pretrained: bool = True,
) -> tuple[MetricStreamVGGT, dict]:
    """model_io.build_model with the run config's pretrained / resume paths."""
    return model_io.build_model(
        mcfg,
        device,
        pretrained=args.pretrained,
        resume=args.resume,
        load_pretrained=load_pretrained,
    )


def _commit_checkpoint(
    output_dir: str, fname: str, temporary_fname: str, accelerator: Accelerator
) -> None:
    # Rank-0 fsync/replace can raise before the barrier, leaving peer ranks
    # blocked there until timeout.
    if accelerator.is_main_process:
        temporary = os.path.join(output_dir, f"checkpoint-{temporary_fname}.pth")
        target = os.path.join(output_dir, f"checkpoint-{fname}.pth")
        with open(temporary, "rb") as checkpoint:
            os.fsync(checkpoint.fileno())
        os.replace(temporary, target)
    accelerator.wait_for_everyone()


def _validate_loader_lengths(
    train_loader: DataLoader,
    val_loaders: list[DataLoader],
) -> None:
    loaders = [("training loader", train_loader)]
    loaders.extend(
        (f"validation loader {index}", loader)
        for index, loader in enumerate(val_loaders)
    )
    for name, loader in loaders:
        if len(loader) == 0:
            raise ValueError(
                f"{name} has zero batches after sharding; dataset is too small for "
                "the world size: lower the world size, lower the batch size, or "
                "disable drop_last"
            )


def _validate_resume_step(args: FinetuneDepthCfg) -> None:
    if args.start_step != 0:
        raise ValueError(
            "mid-epoch resume is unsupported because sampler and RNG state are not "
            f"restored (checkpoint start_step={args.start_step})"
        )


def _wandb_init_kwargs(args: FinetuneDepthCfg, run_id: str) -> dict:
    tracker_id = experiment_id({"exp_group": args.exp_group, "run_id": run_id})
    kwargs = {
        "name": f"{args.exp_group}_{run_id}",
        "group": args.exp_group,
        "dir": args.output_dir,
        "id": tracker_id,
        "resume": "allow",
    }
    if WANDB_ENTITY:
        kwargs["entity"] = WANDB_ENTITY
    return kwargs


def run(
    args: FinetuneDepthCfg, mcfg: MetricCfg, manifest: dict, run_hash: str, run_id: str
) -> None:
    accelerator = Accelerator(
        gradient_accumulation_steps=args.accum_iter,
        mixed_precision="bf16",
        log_with="wandb",
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True),
            InitProcessGroupKwargs(timeout=timedelta(seconds=6000)),
        ],
    )
    device = accelerator.device
    setup_for_distributed(accelerator)
    teacher = build_teacher(args.teacher, device)
    if teacher is not None:
        printer.info(
            f">> Teacher {args.teacher.model.value} at {args.teacher.res_scale}x "
            f"for the edge term (weight {args.loss.edge_weight})"
        )

    printer.info("output_dir: " + args.output_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # the manifest goes to disk AND to wandb so runs can be filtered for
    # comparison (e.g. head-vs-token pairs agreeing on every other knob)
    record = {
        "experiment_hash": run_hash,
        "experiment_id": run_id,
        # recorded for provenance only; excluded from the hash (_NON_IDENTITY_KEYS)
        "depth_cond.sim_freq_map_path": args.depth_cond.sim_freq_map_path,
    }
    if accelerator.is_main_process:
        with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
            json.dump({**manifest, **record}, f, indent=2, sort_keys=True)

    wandb_config = {**to_primitive(args), **manifest, **record}
    # Stable id reconnects resumes; "allow" admits older checkpoints.
    wandb_init_kwargs = _wandb_init_kwargs(args, run_id)
    accelerator.init_trackers(
        project_name=WANDB_PROJECT,
        config=wandb_config,
        init_kwargs={"wandb": wandb_init_kwargs},
    )

    if accelerator.is_main_process:
        dst_dir = save_current_code(outdir=args.output_dir)
        printer.info(f"Saving current code to {dst_dir}")

    seed = args.seed + accelerator.state.process_index
    printer.info(
        f"Setting seed to {seed} for process {accelerator.state.process_index}"
    )
    seed_everything(seed)
    cudnn.benchmark = args.benchmark

    # the benchmark runs after training: a missing tree must fail HERE, not
    # after a multi-day run has finished
    if args.bench.enabled:
        missing = bench_root_ok(
            args.bench.validate().root, args.bench.datasets, args.bench.tae_datasets
        )
        missing += spot_missing(args.bench)
        if missing:
            raise FileNotFoundError(
                f"--bench.enabled but manifests missing under {args.bench.root} for "
                f"{missing}; run datasets_preprocess/prepare_vda_benchmark.sbatch first"
            )

    data_loader_train = build_train_loader(args, Split.TRAIN, accelerator)
    data_loaders_val = build_val_loaders(args, accelerator) if args.val_freq > 0 else []
    printer.info("Loading depth-conditioned model")
    model, _ = build_model(args, mcfg, device)

    train_criterion = args.loss.build().to(device)
    printer.info(f">> Creating train criterion = {train_criterion!r}")

    param_groups = misc.get_parameter_groups(model, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler(accelerator=accelerator)

    best_so_far = misc.load_model(
        args=args, model_without_ddp=model, optimizer=optimizer, loss_scaler=loss_scaler
    )
    _validate_resume_step(args)
    if best_so_far is None:
        best_so_far = float("inf")

    accelerator.even_batches = False
    optimizer, model, data_loader_train = accelerator.prepare(
        optimizer, model, data_loader_train
    )
    if data_loaders_val:
        data_loaders_val = [accelerator.prepare(dl) for dl in data_loaders_val]
    _validate_loader_lengths(data_loader_train, data_loaders_val)

    def save_model(
        epoch: int, fname: str, best_so_far: float, data_iter_step: int
    ) -> None:
        temporary_fname = f".{fname}.tmp-{os.getpid()}"
        misc.save_model(
            accelerator=accelerator,
            args=picklable_args(args),
            model_without_ddp=accelerator.unwrap_model(model),
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=epoch,
            step=data_iter_step,
            fname=temporary_fname,
            best_so_far=best_so_far,
        )
        _commit_checkpoint(args.output_dir, fname, temporary_fname, accelerator)

    printer.info(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs + 1):
        # For fractional start_epoch, this will fire every epoch: this is intentional, want to frequently save for long epochs in case of crash.
        if epoch > args.start_epoch:
            if (
                args.save_freq
                and np.allclose(epoch / args.save_freq, int(epoch / args.save_freq))
                or epoch == args.epochs
            ):
                save_model(epoch - 1, "last", best_so_far, args.start_step)
        if epoch >= args.epochs:
            break

        train_loop(
            model,
            train_criterion,
            data_loader_train,
            optimizer,
            accelerator,
            epoch,
            loss_scaler,
            args=args,
            mcfg=mcfg,
            save_model=save_model,
            best_so_far=best_so_far,
            teacher=teacher,
        )

        # the loop breaks at `epoch >= args.epochs` before training, so the
        # last epoch that reaches this point is args.epochs - 1
        is_last_epoch = epoch == args.epochs - 1
        if data_loaders_val and (epoch % args.val_freq == 0 or is_last_epoch):
            val_stats = val_loop(
                model,
                train_criterion,
                data_loaders_val,
                accelerator,
                epoch,
                # training already logged up to (epoch+1)*len this epoch, and
                # wandb drops rows whose step is below the current max
                step=(epoch + 1) * len(data_loader_train),
                args=args,
                mcfg=mcfg,
                prefix="val",
                teacher=teacher,
                export_glb=args.export_glb and is_last_epoch,
            )
            # Select "best" on metric AbsRel, NOT the criterion loss. The
            # confidence-regularized loss (-alpha*log sigma) is not monotonic
            # with depth quality: it can keep falling as the confidence inflates
            # while AbsRel plateaus/worsens, so selecting on loss_avg pinned
            # "best" to the earliest epoch. absrel_metric_avg (metric-scale,
            # lower is better) tracks the actual objective and is already
            # globally reduced across ranks (_reduce_metrics), so it needs
            # no median/avg caveat. Fall back to loss_avg only if the metric
            # never fired on any rank (e.g. a val pass with no valid GT pixels).
            selection = val_stats.get("absrel_metric_avg", val_stats["loss_avg"])
            if selection < best_so_far:
                best_so_far = selection
                save_model(epoch, "best", best_so_far, args.start_step)

    total_time = time.time() - start_time
    printer.info(
        "Training time {}".format(str(datetime.timedelta(seconds=int(total_time))))
    )

    # epochs == 0 --> pure-eval run: the loop above never reached a val pass,
    # so run ONE here. Two uses: baseline eval (no --resume: the model is the
    # pretrained backbone, all conditioning zero-init) and checkpoint re-eval
    # (--resume checkpoint-best.pth: rescore an arm under the current eval
    # protocol, e.g. after the sequential-sampling change). This IS the only
    # val pass, so it is the one that exports GLBs when asked.
    if args.epochs == 0 and data_loaders_val:
        val_loop(
            model,
            train_criterion,
            data_loaders_val,
            accelerator,
            0,
            step=0,
            args=args,
            mcfg=mcfg,
            prefix="val",
            export_glb=args.export_glb,
            teacher=teacher,
        )

    # The deployment (per-frame KV-cache) path is scored by the benchmark
    # below, under its protocols; there is no separate post-training streaming
    # pass over the val clips any more.
    # published-protocol benchmark, once, on the final weights (the pure-eval
    # path reaches here too, so --epochs 0 --bench.enabled rescores any arm)
    if args.bench.enabled:
        run_benchmark(
            model,
            accelerator,
            args.bench,
            mcfg,
            args.output_dir,
            step=args.epochs * len(data_loader_train),
            amp=bool(args.amp),
            weights=(
                f"{args.output_dir}: weights at the end of training"
                if args.epochs > 0
                else f"{args.output_dir}: loaded weights, no training (--epochs 0)"
            ),
        )

    # No separate checkpoint-final.pth: the `epoch == args.epochs` branch above
    # always writes checkpoint-last.pth after the final training epoch, and only
    # the (weight-preserving) benchmark runs since, so checkpoint-last.pth
    # already holds the end-of-training weights (plus optimizer state).
    accelerator.end_training()


def _check_loader_list(data_loaders, caller: str) -> None:
    """A bare DataLoader here would iterate BATCHES as if they were loaders and
    die deep in the forward, naming nothing useful. One dataset per loader is
    the contract (build_val_loaders); say so at the door."""
    if not isinstance(data_loaders, (list, tuple)):
        raise TypeError(
            f"{caller} takes a list of per-dataset loaders (build_val_loaders), "
            f"got {type(data_loaders).__name__}"
        )


def _set_data_epoch(data_loader: DataLoader, epoch: int) -> None:
    """Propagate the epoch to the dataset and the sampler stack. Delegates to
    accelerate's DataLoaderShard.set_epoch, which handles both the
    single-process layout (batch_sampler IS the raw BatchedRandomSampler) and
    the sharded one (BatchSamplerShard wrapping it). The duck-typed
    data_loader.batch_sampler.batch_sampler hop this replaces silently no-oped
    on single-process runs, leaving the sampler epoch unset ('Epoch number not
    set' on the first batch). The dataset call stays explicit because
    DataLoaderShard.set_epoch skips it on the sharded layout (elif), and
    ResizedDataset.__getitem__ requires it; plain DataLoaders (tests) fall
    through every guard."""
    if hasattr(data_loader, "dataset") and hasattr(data_loader.dataset, "set_epoch"):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, "set_epoch"):  # accelerate DataLoaderShard
        data_loader.set_epoch(epoch)
    elif hasattr(data_loader, "batch_sampler") and hasattr(
        data_loader.batch_sampler, "set_epoch"
    ):  # not accelerator.prepare'd: the raw streamvggt batched sampler
        data_loader.batch_sampler.set_epoch(epoch)


def _prepare_batch(
    batch: list[dict],
    mcfg: MetricCfg,
    teacher=None,
    density_range: tuple[float, float] | None = None,
) -> float | torch.Tensor:
    """Shared train/val batch preprocessing, in this order: rescale imgs to
    [0, 1], then attach the sparse-depth conditioning input (patch-masked
    samples of the GT depth), then the teacher depth for the edge term
    (view["teacher_depth"], when a teacher is configured).

    Returns the mask ratio the sparse depth was drawn at: sim_mask_ratio, or
    with density_range (train.depth_density_range, which only the training
    loop passes) one ratio per clip [B]."""
    mask_ratio: float | torch.Tensor = mcfg.depth_cond.sim_mask_ratio
    if density_range is not None:
        img = batch[0]["img"]
        mask_ratio = draw_mask_ratio(img.shape[0], density_range, img.device)
    if isinstance(batch, list) and all(
        isinstance(v, dict) and "img" in v for v in batch
    ):
        for view in batch:
            view["img"] = (view["img"] + 1.0) / 2.0
    simulate_sparse_depth(
        batch,
        mode=mcfg.depth_cond.sim_mode,
        patch_size=mcfg.depth_cond.sim_patch_size,
        mask_ratio=mask_ratio,
        freq_map_path=mcfg.depth_cond.sim_freq_map_path,
    )
    if teacher is not None:
        teacher.annotate(batch)
    return mask_ratio


def sparse_depth_stats(
    batch: list[dict], mask_ratio: float | torch.Tensor
) -> dict | None:
    """Achieved sparsity of the conditioning input for one batch.

    ``mask_ratio`` (one number, or one per clip [B]) is applied to the PATCH GRID, but a revealed pixel also has
    to be GT-valid (simulate_sparse_depth intersects the two), so the pixels
    actually measured are the intersection and the achieved ratio is always
    >= the one requested. The excess is whatever share of the frame had no
    depth to begin with, which is dataset-dependent -- sky on TartanAir,
    sensor dropout on ScanNet -- so realized sparsity is a distribution, not
    the number configured. Logging it means a run records the sparsity it
    actually trained on.

    Density is reduced per FRAME so the worst frame survives into
    ``ratio_max``; averaging over the batch first would hide exactly the tail
    that matters. Returns None when no view carries a sparse mask.

    ``ratio_max`` IS NOT COMPARABLE ACROSS BATCH SIZES. It is a max over
    batch_size * num_views frames, and a max over more draws is stochastically
    larger: on TartanAir its expectation climbs 97.9% -> 99.3% going from 10
    to 160 frames per batch on identical data, which is wider than the real
    spread between datasets. Read it within a fixed batch size only; for a
    tail figure that survives a batch-size or dataset-mix change, use
    ``starved_frac`` (an indicator mean, unbiased at any n).
    """
    per_frame = []
    for view in batch:
        mask = view.get("sparse_depth_mask")
        if mask is None:
            continue
        per_frame.append(mask.to(dtype=torch.float32).flatten(1).mean(dim=1))
    if not per_frame:
        return None
    density = torch.cat(per_frame)
    ratio = 1.0 - density
    # guard mask_ratio == 1.0 (nothing requested visible) so the ratio of
    # achieved to requested density stays finite
    # per frame, in the order of ``density`` (views outermost)
    requested = torch.as_tensor(mask_ratio, dtype=density.dtype, device=density.device)
    requested_density = (1.0 - requested).clamp(min=1e-9).expand(per_frame[0].shape[0])
    rel = density / requested_density.repeat(len(per_frame))
    return {
        "sparse_ratio_requested": float(requested.mean()),
        "sparse_ratio": float(ratio.mean()),
        "sparse_ratio_max": float(ratio.max()),
        "sparse_density_rel": float(rel.mean()),
        # same definition as the val accumulator's, so the two are readable
        # against each other
        "sparse_starved_frac": float((rel < 0.5).to(dtype=torch.float32).mean()),
    }


def _check_finite_loss(
    loss_value: float, loss_details: dict, accelerator: Accelerator
) -> None:
    local_finite = math.isfinite(loss_value)
    finite = torch.tensor(local_finite, device=accelerator.device)
    if accelerator.num_processes > 1:
        finite = accelerator.reduce(finite, reduction="min")
    if not finite.item():
        if local_finite:
            raise FloatingPointError("Non-finite loss detected on another rank")
        raise FloatingPointError(f"Loss is {loss_value}, loss details: {loss_details}")


def train_loop(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    accelerator: Accelerator,
    epoch: int,
    loss_scaler: NativeScaler,
    args: FinetuneDepthCfg,
    mcfg: MetricCfg,
    save_model: Callable[[int, str, float, int], None] | None = None,
    best_so_far: float = float("inf"),
    teacher=None,
) -> dict:
    if not torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("TF32 matmul must stay enabled (set at module import)")

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    accum_iter = args.accum_iter

    _set_data_epoch(data_loader, epoch)

    optimizer.zero_grad()

    for data_iter_step, batch in enumerate(
        metric_logger.log_every(data_loader, args.print_freq, accelerator, header)
    ):
        with accelerator.accumulate(model):
            # training batches only: validation is fed at sim_mask_ratio
            mask_ratio = _prepare_batch(
                batch, mcfg, teacher, mcfg.train.depth_density_range
            )
            # stats before the dropout: they describe the configured sparsity,
            # comparable with runs without it
            sparse_stats = sparse_depth_stats(batch, mask_ratio)
            # training batches only, as the dropout below: validation is fed
            # the exact GT samples on every frame
            fault_depth(
                batch,
                mcfg.train.depth_fault_p,
                mcfg.train.depth_fault_kinds,
                mcfg.train.depth_fault_placement,
                mcfg.train.depth_fault_ranges,
            )
            # training batches only: validation keeps every frame fed
            withhold_depth(
                batch,
                mcfg.train.depth_dropout_p,
                mcfg.train.depth_dropout_kinds,
                mcfg.train.depth_dropout_last_start,
                mcfg.train.depth_dropout_weights,
            )

            epoch_f = epoch + data_iter_step / len(data_loader)
            if data_iter_step % accum_iter == 0:
                misc.adjust_learning_rate(optimizer, epoch_f, args)
            step = int(epoch_f * len(data_loader))

            unwrapped_model = accelerator.unwrap_model(model)
            conditioner = getattr(unwrapped_model, "conditioner", None)
            st = mcfg.scale_token
            # train.bptt_chunk: the clip in chunks, a backward pass each, the
            # stream's state carried across (detached) in `carry`; one
            # optimizer step per clip either way. Each chunk's loss is weighted
            # by its share of the clip's frames, so the gradients add up to
            # those of the clip's mean loss, less what crosses a boundary.
            S = len(batch)
            chunk = mcfg.train.bptt_chunk or S
            carry = StreamCarry() if mcfg.train.bptt_chunk is not None else None
            loss_value, loss_details = 0.0, {}
            scale_before = None  # scale_temporal_loss's state across chunks
            for start in range(0, S, chunk):
                views = batch[start : start + chunk]
                share = len(views) / S
                if conditioner is not None:
                    conditioner.pop_aux_loss()  # discard any interrupted prior step
                    conditioner.set_reconstruction_target(views)

                result = loss_of_one_batch(
                    views,
                    model if carry is None else partial(model, carry=carry),
                    criterion,
                    accelerator,
                    inference=False,
                    symmetrize_batch=False,
                    use_amp=bool(args.amp),
                )
                loss, details = result["loss"]
                mae_recon = (
                    conditioner.pop_aux_loss() if conditioner is not None else None
                )
                if mae_recon is not None:
                    loss = loss + mcfg.depth_cond.mae_recon_weight * mae_recon
                    details["mae_recon"] = mae_recon.detach()
                if st.enabled and st.readout is not ScaleReadout.NONE:
                    # the chunk's predictions against the whole clip's views:
                    # the target at frame t reads frames 0..t (`start` is the
                    # chunk's first frame in the clip)
                    readout = scale_readout_loss(
                        result["pred"],
                        batch,
                        st.target,
                        start,
                        nll=st.sigma,
                        centers=(
                            unwrapped_model.model.scale_head.centers
                            if st.bins
                            else None
                        ),
                    )
                    loss = loss + st.readout_weight * readout
                    details["scale_readout"] = readout.detach()
                    if st.temporal_weight > 0:
                        # `scale_before`: the readout and target of the last
                        # frame of the previous bptt chunk (None in the first
                        # chunk), so the two neighbouring frames that fall in
                        # different chunks are compared too. Unrelated to
                        # depth dropout: the target is from the dense GT, so
                        # every frame has one whether or not depth was fed.
                        temporal, scale_before = scale_temporal_loss(
                            result["pred"], batch, st.target, start, scale_before
                        )
                        loss = loss + st.temporal_weight * temporal
                        details["scale_temporal"] = temporal.detach()
                    if st.target is ScaleTarget.ORACLE:
                        # to watch for a collapse: the depth losses no longer
                        # see the readout, so its error (scale_readout) and
                        # where it and its target sit are the only signs
                        s = torch.stack([p["scale_log"] for p in result["pred"]])
                        t = torch.stack([p["scale_target"] for p in result["pred"]])
                        details["scale_log_mean"] = s.detach().float().mean()
                        ok = torch.isfinite(t)
                        if ok.any():
                            details["scale_target_mean"] = t[ok].mean()
                            # the same in every arm (scale_readout is an L1, a
                            # likelihood or a cross entropy, by arm)
                            details["scale_abs_error"] = (
                                (s.detach().float() - t)[ok].abs().mean()
                            )
                            if st.bins:
                                # targets the histogram cannot say: two_hot
                                # puts them on its end bin (an end of
                                # scale_token.log_scale_range), whatever they are
                                centers = unwrapped_model.model.scale_head.centers
                                outside = (t[ok] < centers[0]) | (t[ok] > centers[-1])
                                details["scale_target_outside"] = outside.float().mean()
                    if st.sigma or st.bins:
                        log_sigma = torch.stack(
                            [p["scale_log_sigma"] for p in result["pred"]]
                        )
                        sigma = log_sigma.detach().exp()
                        details["scale_sigma_mean"] = sigma.mean()
                        # against the head's lower bound (scale_token
                        # .log_sigma_range, 1e-4; for a histogram 0.41 of a bin):
                        # a sigma resting on it is not a belief
                        details["scale_sigma_min"] = sigma.min()
                if mcfg.ray_head.enabled:
                    rays = ray_direction_loss(
                        result["pred"], result["views"], unwrapped_model.patch_size
                    )
                    loss = loss + mcfg.ray_head.weight * rays
                    details["ray_direction"] = rays.detach()
                _check_finite_loss(float(loss), details, accelerator)
                loss_value += share * float(loss)
                for name, val in details.items():
                    if chunk >= S or isinstance(val, dict) or getattr(val, "ndim", 0):
                        loss_details[name] = val  # not a scalar: the last chunk's
                    else:
                        loss_details[name] = loss_details.get(name, 0.0) + share * val
                loss_scaler(
                    loss * share,
                    optimizer,
                    parameters=model.parameters(),
                    # with --accum-iter the optimizer steps on the last clip
                    # of the group only; clip the gradient there too, once, on
                    # the whole accumulated gradient
                    update_grad=start + chunk >= S and accelerator.sync_gradients,
                    clip_grad=1.0,
                )
                del loss, result
            optimizer.zero_grad()

            del batch

            lr = optimizer.param_groups[0]["lr"]
            metric_logger.update(epoch=epoch_f)
            metric_logger.update(lr=lr)
            metric_logger.update(step=step)
            metric_logger.update(loss=loss_value, **loss_details)
            if sparse_stats is not None:
                metric_logger.update(**sparse_stats)

            if (data_iter_step + 1) % accum_iter == 0 and (
                (data_iter_step + 1) % (accum_iter * args.print_freq)
            ) == 0:
                loss_value_reduce = accelerator.gather(
                    torch.tensor(loss_value).to(accelerator.device)
                ).mean()
                # "/"-namespaced keys so wandb groups metrics into sections
                # (train/..., val/<dataset>/..., final_bench/...)
                log_dict = {
                    "train/loss": loss_value_reduce,
                    "train/lr": lr,
                    "epoch": epoch_f,
                }
                for name, val in loss_details.items():
                    if isinstance(val, torch.Tensor) and val.ndim > 0:
                        continue
                    if isinstance(val, dict):
                        continue
                    log_dict["train/" + name] = val
                if sparse_stats is not None:
                    # gather across ranks so the row describes the global batch;
                    # ratio_max takes a true max rather than a mean of per-rank
                    # maxima, which would blunt the tail it exists to report
                    def _g(value):
                        return accelerator.gather(
                            torch.tensor(value, device=accelerator.device)
                        )

                    log_dict["train/sparse/ratio"] = _g(
                        sparse_stats["sparse_ratio"]
                    ).mean()
                    log_dict["train/sparse/ratio_max"] = _g(
                        sparse_stats["sparse_ratio_max"]
                    ).max()
                    log_dict["train/sparse/density_rel"] = _g(
                        sparse_stats["sparse_density_rel"]
                    ).mean()
                    log_dict["train/sparse/starved_frac"] = _g(
                        sparse_stats["sparse_starved_frac"]
                    ).mean()
                    log_dict["train/sparse/ratio_requested"] = _g(
                        sparse_stats["sparse_ratio_requested"]
                    ).mean()
                accelerator.log(misc.aggregate_per_view_metrics(log_dict), step=step)

        # mid-epoch checkpoint-last saves (ported from finetune.py): without
        # these, a crash/preemption inside a long epoch loses all progress and
        # leaves nothing for --resume to point at
        if save_model is not None:
            save_every = int(args.save_freq * len(data_loader))
            if (
                save_every > 0
                and data_iter_step % save_every == 0
                and data_iter_step != 0
                and data_iter_step != len(data_loader) - 1
            ):
                print("saving at step", data_iter_step)
                # pass the live best_so_far: a hardcoded inf here poisoned
                # best tracking on resume from a mid-epoch checkpoint, letting
                # a worse model overwrite checkpoint-best.pth
                save_model(epoch - 1, "last", best_so_far, data_iter_step)

    metric_logger.synchronize_between_processes(accelerator)
    printer.info("Averaged stats: %s", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def _stack_depth_batch(
    views: list[dict], preds: list[dict]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """views/preds are the [S]-lists loss_of_one_batch returns as
    result["views"]/result["pred"] -- the training forward and the streaming
    inference path emit the same per-view shapes. Real GT is g["depthmap"]
    (NOT g["depth"], the teacher output); p["depth"] is the prediction.
    Returns (pred, gt, valid, K, pose), all [B,S,...] on cpu."""
    pred = torch.stack([p["depth"].detach() for p in preds], dim=1)
    pred = pred.squeeze(-1).float().cpu()  # [B,S,H,W,1] -> [B,S,H,W]
    gt = torch.stack([g["depthmap"] for g in views], dim=1).float().cpu()
    valid = torch.stack([g["valid_mask"] for g in views], dim=1).cpu().bool()
    K = torch.stack([g["camera_intrinsics"] for g in views], dim=1).float().cpu()
    pose = torch.stack([g["camera_pose"] for g in views], dim=1).float().cpu()
    return pred, gt, valid, K, pose


def _export_selected_glbs(
    sampler: ValImageSampler | None,
    out_dir: str,
    tag: str,
    max_clips: int,
) -> int:
    """Write the sampler's selected clips as predicted-depth point clouds to
    <out_dir>/glb/<tag>_clipN_<dataset>.glb, and return how many were written.

    N is the SELECTION index, the same one render() puts in a panel caption, so
    <tag>_clip2_hammer.glb is the cloud of the clip whose panel reads
    "hammer clip2". The selection is round-robin over datasets, so a mixed val
    set gets clouds from each rather than max_clips of whichever dataset the
    loader happened to reach first.

    Main process only, implicitly: the sampler is built there alone (the export
    is redundant across ranks, which walk shards of the same clip set, and
    predictions_to_glb prints / does file IO we do not want N-fold)."""
    if sampler is None or max_clips <= 0:
        return 0
    glb_dir = os.path.join(out_dir, "glb")
    os.makedirs(glb_dir, exist_ok=True)
    written = 0
    for n, label, clip in sampler.clips(limit=max_clips):
        predictions = _clip_predictions(
            clip["img"], clip["depth"], clip["valid"], clip["K"], clip["pose"]
        )
        # prediction_mode without "Pointmap" takes the world_points_from_depth
        # branch directly (no missing-key fallback warning)
        scene = predictions_to_glb(
            predictions,
            conf_thres=0.0,
            show_cam=True,
            prediction_mode="Depthmap and Camera",
        )
        scene.export(file_obj=os.path.join(glb_dir, f"{tag}_clip{n}_{label}.glb"))
        written += 1
    return written


def _img2lidar(K: torch.Tensor, pose: torch.Tensor) -> np.ndarray:
    """Matrix mapping homogeneous pixel coords (u*z, v*z, z, 1) to world, the
    convention metrics.tae expects: inv(K_4x4 @ world2cam) = cam2world @
    inv(K_4x4). K [3,3], pose [4,4] cam2world. float32 throughout -- the
    inputs are float32 and float64 doubles the TAE reprojection cost."""
    k4 = np.eye(4, dtype=np.float32)
    k4[:3, :3] = K.numpy()
    return pose.numpy() @ np.linalg.inv(k4)


def _log_val_images(
    sampler: ValImageSampler | None,
    accelerator: Accelerator,
    prefix: str,
    epoch: int,
    step: int,
    limit: int,
) -> int:
    """Log the first `limit` of the pass's [image | prediction | GT] panels as
    one wandb media row and return how many went out. Same `step` as the pass's
    scalar row, so the panels land on the epoch's existing row (wandb drops rows
    whose step is below the current max -- equal is fine, lower is not).

    `limit` because the sampler may be sized for the larger GLB budget; the
    selection is round-robin, so its prefix is still spread over the datasets.

    No-ops when nothing was collected or no tracker is initialized (the sampler
    is main-process-only, and so is accelerator.log)."""
    if sampler is None or limit <= 0 or not accelerator.trackers:
        return 0
    figs = sampler.render(epoch, limit=limit)
    if not figs:
        return 0
    accelerator.log(
        {f"{prefix}/samples": [wandb.Image(fig, caption=cap) for cap, fig in figs]},
        step=step,
    )
    for _, fig in figs:
        plt.close(fig)
    return len(figs)


def _val_depth_metrics(views: list[dict], preds: list[dict]) -> dict[str, list[float]]:
    """Sequence-level depth metrics for one batch: affine-invariant (one lstsq
    scale/shift over the whole clip) and metric (no-alignment) AbsRel /
    delta<1.25, plus TAE over adjacent frames of the ALIGNED prediction. The
    whole-clip alignment is non-causal -- fine for the training-forward val
    pass; the causal numbers come from the benchmark (bench_eval.py).
    Returns PER-CLIP value lists (not batch means) so the caller's
    accumulation weights every clip equally regardless of batch size. Keys are
    '<dataset>/<metric>' so a mixed-dataset val set yields per-dataset numbers
    (the caller blends them for the overall figure)."""
    pred, gt, valid, K, pose = _stack_depth_batch(views, preds)

    out: dict[str, list[float]] = {}
    B, S, H, W = gt.shape
    for b in range(B):
        mask = valid[b] & (gt[b] > 0)  # [S,H,W]
        if not mask.any():
            continue
        ds = clip_dataset_label(views, b)
        # the 3rd return is the aligned full-size prediction, reused for TAE
        res_affine, _, aligned, _ = depth_evaluation(
            pred[b], gt[b], custom_mask=mask, scale_and_shift=True
        )
        # affine-variant: raw prediction vs GT, measures metric alignment
        res_metric, _, _, _ = depth_evaluation(
            pred[b], gt[b], custom_mask=mask, metric_scale=True
        )
        out.setdefault(f"{ds}/absrel_affine", []).append(res_affine["Abs Rel"])
        out.setdefault(f"{ds}/delta1_affine", []).append(res_affine["delta < 1.25"])
        out.setdefault(f"{ds}/rmse_affine", []).append(res_affine["RMSE"])
        out.setdefault(f"{ds}/absrel_metric", []).append(res_metric["Abs Rel"])
        out.setdefault(f"{ds}/delta1_metric", []).append(res_metric["delta < 1.25"])
        # RMSE in metres: absolute error magnitude the relative AbsRel hides --
        # the calibration number for a metric-conditioned model.
        out.setdefault(f"{ds}/rmse_metric", []).append(res_metric["RMSE"])

        # hint uptake: error at the pixels the model was given, and the
        # per-frame scale it is off by there (eval.boundary); plus whether
        # its depth discontinuities sit where the GT's do
        if all("sparse_depth_mask" in v for v in views):
            fed = torch.stack([v["sparse_depth_mask"][b] for v in views]).cpu().bool()
            fed_rel, fed_log_s = fed_pixel_metrics(pred[b], gt[b], fed & mask)
            for name, vals in (("fed_absrel", fed_rel), ("fed_logscale", fed_log_s)):
                finite = vals[torch.isfinite(vals)]
                if len(finite):
                    out.setdefault(f"{ds}/{name}", []).append(float(finite.mean()))
        f1 = boundary_f1(pred[b], gt[b], mask)
        f1 = f1[torch.isfinite(f1)]
        if len(f1):
            out.setdefault(f"{ds}/boundary_f1", []).append(float(f1.mean()))
        # a run with the ray head: the angle between its directions and the
        # intrinsics', in degrees, mean over the clip's frames (a frame with a
        # non-finite direction is NaN and left out)
        if all("ray_dirs" in p for p in preds):
            err = torch.stack(
                [
                    angular_error_deg(
                        p["ray_dirs"][b].float().cpu(),
                        v["camera_intrinsics"][b].cpu(),
                        tuple(int(x) for x in v["img"].shape[-2:]),
                    )
                    for v, p in zip(views, preds, strict=True)
                ]
            )
            err = err[torch.isfinite(err)]
            if len(err):
                out.setdefault(f"{ds}/ray_angle_err_deg", []).append(float(err.mean()))

        aligned = aligned.reshape(S, H, W).numpy()
        mask_np = mask.numpy()
        i2l = [_img2lidar(K[b, i], pose[b, i]) for i in range(S)]
        pairs = [
            tae(
                aligned[i],
                mask_np[i],
                i2l[i],
                aligned[i + 1],
                mask_np[i + 1],
                i2l[i + 1],
            )
            for i in range(S - 1)
        ]
        # tae -> (mean-abs, mean-sq) of the relative frame-to-frame error; tae_sq
        # is the spike-sensitive squared companion (finiteness of the two
        # coincides, but filter each independently to be safe).
        abs_errs = [a for a, _ in pairs if np.isfinite(a)]
        sq_errs = [s for _, s in pairs if np.isfinite(s)]
        if abs_errs:
            out.setdefault(f"{ds}/tae", []).append(float(np.mean(abs_errs)))
        if sq_errs:
            out.setdefault(f"{ds}/tae_sq", []).append(float(np.mean(sq_errs)))
    return out


# Accumulator keys are "<dataset>/<metric>", logged as
# "<prefix>/<dataset>/<metric>_avg" per dataset and "<prefix>/all/<metric>_avg"
# for the blend.
def _accumulate_sparse_stats(
    views: list[dict],
    sums: dict[str, float],
    counts: dict[str, int],
    mask_ratio: float,
) -> None:
    """Per-dataset realized sparsity of the conditioning input, into the same
    "<dataset>/<metric>" accumulator _reduce_metrics consumes.

    Validation conditions on patch-masked depth exactly like training
    (_prepare_batch is shared, and nothing overrides sim_mask_ratio for val),
    so the sparsity a val number was measured at belongs next to it. The
    achieved ratio exceeds the requested one by whatever share of the frame
    had no GT depth, which is a property of the dataset rather than of the
    config -- HAMMER is ~100% valid, ScanNet ~89% -- so a blended figure would
    average away the very thing that makes the datasets differ.

    Only mean-aggregatable quantities go in here: _reduce_metrics sums and
    divides, so a max would come back as a mean of per-batch maxima. The tail
    is carried by `sparse_starved_frac` instead -- the share of frames given
    under half the requested density -- which is an indicator mean and so
    reduces correctly.
    """
    requested_density = max(1.0 - mask_ratio, 1e-9)
    masks = [v["sparse_depth_mask"] for v in views if "sparse_depth_mask" in v]
    if not masks:
        return
    for b in range(views[0]["img"].shape[0]):
        dataset = clip_dataset_label(views, b)
        for mask in masks:
            density = float(mask[b].to(dtype=torch.float32).mean())
            rel = density / requested_density
            for name, val in (
                ("sparse_ratio", 1.0 - density),
                ("sparse_density_rel", rel),
                ("sparse_starved_frac", float(rel < 0.5)),
            ):
                sums[f"{dataset}/{name}"] += val
                counts[f"{dataset}/{name}"] += 1


def _reduce_metrics(
    sums: dict[str, float], counts: dict[str, int], accelerator: Accelerator
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Cross-rank mean of a per-dataset accumulator (depth metrics or losses).
    Input keys are "<dataset>/<metric>".

    The reduced key set is UNIONED across ranks first: the accumulators are
    data-dependent (a rank's shard may miss a whole dataset, or a metric that
    never fired -- e.g. no finite TAE pair), so a per-rank key list would give
    mismatched collective shapes and hang NCCL. Unioning yields one fixed order
    every rank agrees on. Keys with zero global count are dropped.

    Returns (per_dataset, blended): {dataset: {metric: value}} keeping the two
    levels apart (a metric name can itself contain "/", e.g. the per-view loss
    terms, so a flattened "<dataset>/<metric>" string could not be split back
    reliably), and {metric: value} blended over datasets, count-weighted --
    what checkpoint selection reads."""
    keys = sorted(set(sums) | set(counts))
    if accelerator.num_processes > 1:
        # [keys] per rank -> list of each rank's key list -> flatten to the union
        keys = sorted({k for part in gather_object([keys]) for k in part})
    if not keys:
        return {}, {}

    t = torch.tensor(
        [[sums.get(k, 0.0), counts.get(k, 0)] for k in keys],
        dtype=torch.float64,
        device=accelerator.device,
    )
    if accelerator.num_processes > 1:
        accelerator.wait_for_everyone()
        t = accelerator.reduce(t, reduction="sum")

    per_dataset: dict[str, dict[str, float]] = defaultdict(dict)
    blended_sum: dict[str, float] = defaultdict(float)
    blended_cnt: dict[str, float] = defaultdict(float)
    for i, key in enumerate(keys):
        s, c = t[i, 0].item(), t[i, 1].item()
        dataset, metric = key.split("/", 1)
        blended_sum[metric] += s
        blended_cnt[metric] += c
        if c > 0:
            per_dataset[dataset][metric] = s / c
    blended = {m: blended_sum[m] / c for m, c in blended_cnt.items() if c > 0}
    return dict(per_dataset), blended


def _accumulate_batch_loss(
    views: list[dict],
    loss_value: torch.Tensor | float,
    loss_details: dict,
    sums: dict[str, float],
    counts: dict[str, int],
) -> None:
    """Attribute one batch's criterion loss (and every scalar term in
    loss_details) to its dataset, into the same "<dataset>/<metric>" accumulator
    shape _reduce_metrics consumes.

    The criterion reduces over the whole batch (a masked mean over its valid
    pixels), so a mixed batch has no per-clip decomposition to split: build the
    val loaders per dataset (build_val_loaders) and every batch is homogeneous
    by construction."""
    labels = {clip_dataset_label(views, b) for b in range(views[0]["img"].shape[0])}
    if len(labels) != 1:
        # a mixed batch can only be mis-attributed or silently dropped, and a
        # wrong per-dataset loss is worse than no run at all
        raise ValueError(
            f"val batch spans datasets {sorted(labels)}: the per-dataset loss "
            "requires one dataset per batch (build_val_loaders guarantees this)"
        )
    dataset = labels.pop()
    batch_size = views[0]["img"].shape[0]

    def scalar(v) -> float | None:
        """Same coercion misc.MetricLogger.update applies, so the per-dataset
        series carry exactly the terms the blended meters do."""
        if isinstance(v, torch.Tensor):
            return None if v.ndim > 0 else float(v.item())
        return (
            float(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            else None
        )

    for name, val in (("loss", loss_value), *loss_details.items()):
        v = scalar(val)
        if v is not None:
            sums[f"{dataset}/{name}"] += v * batch_size
            counts[f"{dataset}/{name}"] += batch_size
    return True


def _criterion_per_clip(
    criterion: torch.nn.Module, views: list[dict], preds: list[dict]
):
    batch_size = views[0]["img"].shape[0]

    def one_clip(items: list[dict], index: int) -> list[dict]:
        out = []
        for item in items:
            out.append(
                {
                    key: value[index : index + 1]
                    if (
                        isinstance(value, torch.Tensor)
                        and value.ndim > 0
                        and value.shape[0] == batch_size
                    )
                    or (isinstance(value, list) and len(value) == batch_size)
                    else value
                    for key, value in item.items()
                }
            )
        return out

    for index in range(batch_size):
        clip_views = one_clip(views, index)
        yield clip_views, *criterion(clip_views, one_clip(preds, index))


def _log_val_stats(
    metric_logger: misc.MetricLogger,
    per_dataset: dict[str, dict[str, float]],
    blended: dict[str, float],
    accelerator: Accelerator,
    prefix: str,
    step: int,
) -> dict:
    """Whole-epoch avg/med aggregation + wandb logging, ported from
    finetune.py::test_one_epoch. Loss meters get avg (globally reduced) and
    med (gathered from every rank); depth metrics and per-dataset losses arrive
    pre-reduced as plain avgs.

    Logged keys are "<prefix>/<dataset>/<metric>_avg" per dataset and
    "<prefix>/all/<metric>_avg" for the dataset-blended figure, so a mixed val
    set reads as one wandb group per dataset instead of one flat group per
    MIXTURE (the old "val/hammer+scannet/hammer_absrel_..." layout, which put
    every mixture in its own section and could not be compared across runs).
    The RETURNED dict is the blended view only, with the historical flat names
    ("absrel_metric_avg", "loss_avg") that checkpoint selection reads."""
    metric_logger.synchronize_between_processes(accelerator)
    printer.info("Averaged stats: %s", metric_logger)

    results = {}
    for name, meter in metric_logger.meters.items():
        if meter.count == 0:
            continue
        results[f"{name}_avg"] = meter.global_avg
        if len(meter.deque):
            observations = list(meter.deque)
            if accelerator.num_processes > 1:
                observations = [
                    value for part in gather_object([observations]) for value in part
                ]
            results[f"{name}_med"] = torch.tensor(observations).median().item()
    results.update({f"{k}_avg": v for k, v in blended.items()})

    def loggable(val) -> bool:
        if isinstance(val, torch.Tensor) and val.ndim > 0:
            return False
        return not isinstance(val, dict)

    log_dict = {
        f"{prefix}/all/{name}": val for name, val in results.items() if loggable(val)
    }
    for dataset, metrics in per_dataset.items():
        for name, val in metrics.items():
            if loggable(val):
                log_dict[f"{prefix}/{dataset}/{name}_avg"] = val
    accelerator.log(misc.aggregate_per_view_metrics(log_dict), step=step)
    return results


@torch.no_grad()
def val_loop(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loaders: list[DataLoader],
    accelerator: Accelerator,
    epoch: int,
    step: int,
    args: FinetuneDepthCfg,
    mcfg: MetricCfg,
    prefix: str = "val",
    export_glb: bool = False,
    teacher=None,
) -> dict:
    """Validation on the training forward path: loss_of_one_batch with
    inference=False gives the criterion loss AND the predictions for the depth
    metrics in a single pass. Mirrors finetune.py::test_one_epoch.

    Takes ONE LOADER PER VAL DATASET (build_val_loaders) and walks them in
    sequence, accumulating into shared meters. Every batch is then a single
    dataset by construction, which is what makes the per-dataset loss series
    meaningful -- see _accumulate_batch_loss. The accumulators are reduced and
    logged ONCE at the end, so a validation epoch is still one wandb row and
    the blended figures cover every dataset.

    export_glb is decided by the CALLER (which pass counts as the last one is
    the caller's business -- the epochs==0 pure-eval path has no "last epoch"
    at all), and is still bounded by args.export_glb_max_clips here."""
    if not torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("TF32 matmul must stay enabled (set at module import)")
    _check_loader_list(data_loaders, "val_loop")

    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.meters = defaultdict(lambda: misc.SmoothedValue(window_size=9**9))
    depth_sums: dict[str, float] = defaultdict(float)
    depth_counts: dict[str, int] = defaultdict(int)
    loss_sums: dict[str, float] = defaultdict(float)
    loss_counts: dict[str, int] = defaultdict(int)
    # one sampler across all passes, feeding BOTH the wandb panels and the glb
    # export, so clipN is the same sequence in each. Sized for the larger of the
    # two budgets; each takes its own prefix of the (round-robin) selection.
    # Main process only: the val loaders shard the same clip set across ranks,
    # so every rank would bank near-identical clips and only rank 0's survive
    # accelerator.log / the file write anyway.
    glb_clips = args.export_glb_max_clips if export_glb else 0
    n_select = max(args.val_log_images, glb_clips)
    sampler = (
        ValImageSampler(n_select, keep_clip=glb_clips > 0)
        if n_select > 0 and accelerator.is_main_process
        else None
    )

    # fork + fix the torch RNG: the sparse-conditioning masks (torch.rand) and
    # query-point sampling are identical every epoch, and the training RNG
    # stream is restored on exit
    devices = [accelerator.device] if accelerator.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        for i, data_loader in enumerate(data_loaders):
            # re-seed per loader, so each dataset's masks are independent of how
            # many clips the earlier loaders happened to consume
            torch.manual_seed(args.seed)
            if devices:
                torch.cuda.manual_seed_all(args.seed)
            # pin to epoch 0 every pass: the sampler seeds its rng from
            # epoch + 788 and ResizedDataset its slot mapping from epoch + 777,
            # so this yields the identical clip set and order on every validation
            _set_data_epoch(data_loader, 0)
            header = f"Val Epoch: [{epoch}] ({i + 1}/{len(data_loaders)})"
            for batch in metric_logger.log_every(
                data_loader, args.print_freq, accelerator, header
            ):
                _prepare_batch(batch, mcfg, teacher)
                _accumulate_sparse_stats(
                    batch, loss_sums, loss_counts, mcfg.depth_cond.sim_mask_ratio
                )
                result = loss_of_one_batch(
                    batch,
                    model,
                    criterion,
                    accelerator,
                    inference=False,
                    symmetrize_batch=False,
                    use_amp=bool(args.amp),
                )
                loss_value, loss_details = result["loss"]
                metric_logger.update(loss=float(loss_value), **loss_details)
                if criterion is None:
                    _accumulate_batch_loss(
                        result["views"],
                        loss_value,
                        loss_details,
                        loss_sums,
                        loss_counts,
                    )
                else:
                    for clip_views, clip_loss, clip_details in _criterion_per_clip(
                        criterion, result["views"], result["pred"]
                    ):
                        _accumulate_batch_loss(
                            clip_views,
                            clip_loss,
                            clip_details,
                            loss_sums,
                            loss_counts,
                        )
                for k, vals in _val_depth_metrics(
                    result["views"], result["pred"]
                ).items():
                    depth_sums[k] += float(np.sum(vals))
                    depth_counts[k] += len(vals)
                if sampler is not None:
                    sampler.add_batch(result["views"], result["pred"])
                del result, batch

    depth_per_dataset, depth_blended = _reduce_metrics(
        depth_sums, depth_counts, accelerator
    )
    # the meters already carry the blended losses over every loader (and the
    # medians), so only the per-dataset half of this reduction is used
    loss_per_dataset, loss_blended = _reduce_metrics(
        loss_sums, loss_counts, accelerator
    )
    per_dataset = {
        ds: {**depth_per_dataset.get(ds, {}), **loss_per_dataset.get(ds, {})}
        for ds in set(depth_per_dataset) | set(loss_per_dataset)
    }
    results = _log_val_stats(
        metric_logger,
        per_dataset,
        {**depth_blended, **loss_blended},
        accelerator,
        prefix,
        step,
    )
    _log_val_images(sampler, accelerator, prefix, epoch, step, args.val_log_images)
    # gated by the caller (only the final val pass asks for GLBs -- a quick
    # end-of-run sanity check, not one set per epoch; visualize_depth.py can
    # render any checkpoint, incl. best, on demand)
    if export_glb:
        _export_selected_glbs(sampler, args.output_dir, prefix, glb_clips)
    model.train(True)
    return results


# Recipes whose loss reads point-head output (pts3d_in_other_view). Training one
# with the point head frozen would silently leave that head at its pretrained
# weights while the loss still depends on it.
_POINT_SUPERVISED_RECIPES = (Recipe.FINETUNE_TRAIN, Recipe.DISTILL)


def _check_trainable_heads(cfg: FinetuneDepthCfg) -> None:
    """Refuse to train a point-supervised recipe without the point head.

    train.train_heads defaults to [DEPTH] because the default depth_train loss
    never reads the point head. finetune_test is exempt: it is the eval metric
    (run with --epochs 0), where nothing trains."""
    training = cfg.epochs > cfg.start_epoch
    if (
        training
        and cfg.loss.recipe in _POINT_SUPERVISED_RECIPES
        and HeadType.POINT not in cfg.train.train_heads
    ):
        raise ValueError(
            f"loss.recipe={cfg.loss.recipe.value} supervises the point head, but "
            f"train.train_heads={[h.value for h in cfg.train.train_heads]} leaves "
            "it frozen. Pass --train.train-heads DEPTH POINT (and "
            "--depth-cond.heads DEPTH POINT for head injection)."
        )


def main(cfg: FinetuneDepthCfg) -> None:
    if cfg.resume is None and cfg.start_epoch != 0:
        raise ValueError(
            "start_epoch must be 0 for a fresh run; use --resume to continue"
        )
    _check_trainable_heads(cfg)
    cfg.teacher.validate()
    if (cfg.loss.edge_weight > 0) != (cfg.teacher.model is not TeacherModel.NONE):
        raise ValueError(
            "--loss.edge-weight > 0 and --teacher.model go together: got "
            f"edge_weight={cfg.loss.edge_weight}, teacher={cfg.teacher.model.value}"
        )

    mcfg = MetricCfg(
        depth_cond=cfg.depth_cond,
        lora=cfg.lora,
        encoder_cache=cfg.encoder_cache,
        train=cfg.train,
        scale_token=cfg.scale_token,
        ray_head=cfg.ray_head,
    ).validate()
    if mcfg.train.window is not None and cfg.loss.recipe in _POINT_SUPERVISED_RECIPES:
        raise ValueError(
            "train.window runs the depth head only; the "
            f"{cfg.loss.recipe.value} recipe reads point / track outputs"
        )
    if (
        mcfg.scale_token.enabled
        and mcfg.scale_token.recurrent
        and mcfg.train.window >= cfg.train_dataset.num_views
    ):
        raise ValueError(
            f"train.window {mcfg.train.window} >= {cfg.train_dataset.num_views} "
            "frames per clip: nothing ever leaves the cache, so the recurrence "
            "is never needed in training"
        )

    chunk, clip = mcfg.train.bptt_chunk, cfg.train_dataset.num_views
    if chunk is not None and (chunk >= clip or clip % chunk == 1):
        raise ValueError(
            f"train.bptt_chunk {chunk} must be shorter than the {clip}-frame clips "
            "and not leave a one-frame last chunk (it has no temporal loss)"
        )
    if chunk is not None and not cfg.fixed_length:
        raise ValueError(
            "train.bptt_chunk needs fixed_length: a clip of any other length "
            "could leave a one-frame last chunk"
        )

    manifest = build_manifest(cfg)
    _validate_resume_identity(cfg, manifest)
    run_hash = experiment_hash(manifest)  # full, canonical identity (record + wandb)
    run_id = experiment_id(manifest)  # short display id, single source of truth
    cfg.output_dir = resolve_output_dir(cfg, run_id)
    print(f"Experiment {cfg.exp_group} id {run_id} -> {cfg.output_dir}")

    run(cfg, mcfg, manifest, run_hash, run_id)


if __name__ == "__main__":
    main(tyro.cli(FinetuneDepthCfg))
