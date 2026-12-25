"""A sparse-depth density per training clip (train.depth_density_range)."""

import math

import pytest
import torch

import finetune_depth
from streamvggt.depth_cond.config import (
    DepthCondCfg,
    MetricCfg,
    SparseSimMode,
    TrainCondCfg,
)
from streamvggt.depth_cond.sparse import (
    _patch_mask,
    draw_mask_ratio,
    simulate_sparse_depth,
)

P, H, W = 14, 140, 280  # 10 x 20 patches


def _views(batch: int, frames: int = 3) -> list[dict]:
    return [
        {"img": torch.zeros(batch, 3, H, W), "depthmap": torch.ones(batch, H, W)}
        for _ in range(frames)
    ]


def test_drawn_density_is_log_uniform_over_the_range() -> None:
    torch.manual_seed(0)
    density = 1.0 - draw_mask_ratio(20000, (0.001, 0.9), torch.device("cpu"))
    assert density.min() >= 0.001 and density.max() <= 0.9
    # half of the clips below the geometric middle of the range
    middle = math.sqrt(0.001 * 0.9)
    assert (density < middle).float().mean() == pytest.approx(0.5, abs=0.02)
    # a decade holds the same share wherever it is
    low = ((density > 0.001) & (density < 0.01)).float().mean()
    high = ((density > 0.01) & (density < 0.1)).float().mean()
    assert low == pytest.approx(high, abs=0.02)


def test_patch_mask_takes_one_ratio_per_clip() -> None:
    torch.manual_seed(0)
    ratio = torch.tensor([0.95, 0.5, 0.0, 0.9999])
    mask = _patch_mask(4, H, W, P, ratio, torch.device("cpu"))
    patches = mask[:, ::P, ::P].flatten(1).sum(dim=1)
    # 200 patches: 5%, half, all, and never less than one
    assert patches.tolist() == [10, 100, 200, 1]
    # whole patches only
    cells = mask.reshape(4, H // P, P, W // P, P).float().mean(dim=(2, 4))
    assert set(cells.unique().tolist()) <= {0.0, 1.0}


def test_one_ratio_for_the_batch_draws_what_it_drew_before() -> None:
    """The benchmark's draw must not move: the same patches from the same
    seed as the argsort-and-scatter this replaced."""
    torch.manual_seed(3)
    mask = _patch_mask(2, H, W, P, 0.95, torch.device("cpu"))
    torch.manual_seed(3)
    keep = torch.rand(2, 200).argsort(dim=1)[:, :10]
    grid = torch.zeros(2, 200, dtype=torch.bool).scatter_(1, keep, True)
    assert torch.equal(mask[:, ::P, ::P].flatten(1), grid)


@pytest.mark.parametrize("mode", [SparseSimMode.TUBE_MASK, SparseSimMode.RANDOM])
def test_every_frame_of_a_clip_is_fed_at_the_clip_density(mode) -> None:
    torch.manual_seed(0)
    views = _views(batch=2)
    simulate_sparse_depth(views, mode, P, torch.tensor([0.9, 0.2]))
    for view in views:
        density = view["sparse_depth_mask"].float().flatten(1).mean(dim=1)
        assert density.tolist() == pytest.approx([0.1, 0.8])
    same = torch.equal(views[0]["sparse_depth_mask"], views[1]["sparse_depth_mask"])
    assert same == (mode is SparseSimMode.TUBE_MASK)


def test_training_batches_draw_a_density_and_validation_does_not() -> None:
    mcfg = MetricCfg(
        depth_cond=DepthCondCfg(sim_mode=SparseSimMode.TUBE_MASK),
        train=TrainCondCfg(depth_density_range=(0.05, 0.9)),
    ).validate()
    torch.manual_seed(0)
    views = _views(batch=8)
    ratio = finetune_depth._prepare_batch(
        views, mcfg, density_range=mcfg.train.depth_density_range
    )
    assert ratio.shape == (8,) and ratio.unique().numel() == 8
    stats = finetune_depth.sparse_depth_stats(views, ratio)
    # every frame got what its own clip asked for, to within half a patch of
    # the ten or more it asked for
    assert stats["sparse_density_rel"] == pytest.approx(1.0, abs=0.05)
    assert stats["sparse_starved_frac"] == 0.0
    assert stats["sparse_ratio_requested"] == pytest.approx(float(ratio.mean()))

    views = _views(batch=8)
    assert finetune_depth._prepare_batch(views, mcfg) == 0.95
    density = views[0]["sparse_depth_mask"].float().flatten(1).mean(dim=1)
    assert density.tolist() == pytest.approx([0.05] * 8)


def test_range_is_checked() -> None:
    for bad in [(0.0, 0.5), (0.5, 0.1), (0.1, 1.5), (0.1, 0.2, 0.3)]:
        with pytest.raises(ValueError, match="depth_density_range"):
            TrainCondCfg(depth_density_range=bad).validate()
    cfg = TrainCondCfg(depth_density_range=[0.01, 0.9])
    cfg.validate()
    assert cfg.depth_density_range == (0.01, 0.9)
    with pytest.raises(ValueError, match="random or tube_mask"):
        MetricCfg(
            depth_cond=DepthCondCfg(sim_mode=SparseSimMode.NONE),
            train=TrainCondCfg(depth_density_range=(0.01, 0.9)),
        ).validate()


def test_flag_takes_two_numbers() -> None:
    import tyro

    cfg = tyro.cli(TrainCondCfg, args=["--depth-density-range", "0.001", "0.9"])
    assert cfg.depth_density_range == (0.001, 0.9)
    assert tyro.cli(TrainCondCfg, args=[]).depth_density_range is None


def test_evaluation_loads_a_run_trained_with_a_density_range() -> None:
    """The evaluation loaders rebuild a run's config with the sparse
    simulation off; the density range must go with it or validate() refuses."""
    import dataclasses

    from model_io import rebuild_metric_cfg, without_sparse_simulation

    trained = MetricCfg(
        depth_cond=DepthCondCfg(sim_mode=SparseSimMode.TUBE_MASK),
        train=TrainCondCfg(depth_density_range=(0.001, 0.9)),
    ).validate()
    raw = dataclasses.asdict(trained)
    with pytest.raises(ValueError, match="random or tube_mask"):
        rebuild_metric_cfg(
            {**raw, "depth_cond": {**raw["depth_cond"], "sim_mode": "none"}}
        )
    mcfg = rebuild_metric_cfg(without_sparse_simulation(raw))
    assert mcfg.depth_cond.sim_mode is SparseSimMode.NONE
    assert mcfg.train.depth_density_range is None
    # the saved snapshot is not edited
    assert raw["train"]["depth_density_range"] == (0.001, 0.9)
