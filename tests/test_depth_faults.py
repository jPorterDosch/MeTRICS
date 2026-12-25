"""Sensor faults in the fed depth of a training clip (depth_cond/faults.py).

The scene of these tests: a wall 2 m away with a square object 1 m away in
front of it, seen by a camera that slides sideways over the clip.
"""

import math

import pytest
import torch

from streamvggt.depth_cond.config import (
    DepthFault,
    FaultPlacement,
    FaultRangesCfg,
    TrainCondCfg,
    experiment_manifest,
)
from streamvggt.depth_cond.faults import (
    apply_faults,
    fault_depth,
    surface_regions,
)

S, H, W, FOCAL = 6, 48, 64, 40.0
RANGES = FaultRangesCfg()  # the defaults a call without `ranges` draws from
ONE_REGION = FaultRangesCfg(regions=(1, 1))


def _clip(batch: int = 1, slide: float = 0.05) -> list[dict]:
    """Views of the scene, fed on every GT pixel."""
    v, u = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    views = []
    for t in range(S):
        camera_x = slide * t
        depth = torch.full((H, W), 2.0)
        # the object is fixed in the world, so it moves left in the image
        left = 30 - round(camera_x * FOCAL / 1.0)
        depth[16:32, left : left + 16] = 1.0
        points = torch.stack(
            [
                (u - W / 2) / FOCAL * depth + camera_x,
                (v - H / 2) / FOCAL * depth,
                depth,
            ],
            dim=-1,
        )
        views.append(
            {
                "depthmap": depth.expand(batch, H, W).clone(),
                "pts3d": points.expand(batch, H, W, 3).clone(),
                "sparse_depth": depth.expand(batch, H, W).clone(),
                "sparse_depth_mask": torch.ones(batch, H, W, dtype=torch.bool),
            }
        )
    return views


def _fed(views):
    return torch.stack([v["sparse_depth_mask"][0] for v in views])


def _values(views):
    return torch.stack([v["sparse_depth"][0] for v in views])


def _gt(views):
    return torch.stack([v["depthmap"][0] for v in views])


def test_no_fault_without_a_probability():
    views = _clip()
    before = _values(views).clone()
    assert fault_depth(views, 0.0, list(DepthFault)) == 0
    assert torch.equal(_values(views), before) and bool(_fed(views).all())


def test_faults_only_remove_or_change_fed_depth_and_leave_the_gt():
    torch.manual_seed(0)
    views = _clip(batch=4)
    gt = [v["depthmap"].clone() for v in views]
    points = [v["pts3d"].clone() for v in views]
    assert fault_depth(views, 1.0, list(DepthFault)) == 4
    for view, g, p in zip(views, gt, points, strict=True):
        assert torch.equal(view["depthmap"], g) and torch.equal(view["pts3d"], p)
        # nothing is fed outside the mask
        assert float(view["sparse_depth"][~view["sparse_depth_mask"]].abs().sum()) == 0
        assert bool((view["sparse_depth"][view["sparse_depth_mask"]] > 0).all())
    changed = torch.stack([v["sparse_depth"] for v in views]) != torch.stack(gt)
    assert bool(changed.any())


def test_a_surface_region_stays_on_its_surface_as_the_camera_moves():
    torch.manual_seed(1)
    views = _clip(slide=0.1)
    regions = surface_regions(views, 0)
    assert regions
    limit = 2 * RANGES.radius[1] * 2.0  # a ball's diameter at the largest radius
    moved = False
    for region in regions:
        inside = torch.cat(
            [v["pts3d"][0][m] for v, m in zip(views, region, strict=True)]
        )
        # one ball in the world, whatever the frame
        assert float(torch.cdist(inside, inside).max()) <= limit + 1e-4
        columns = [m.nonzero()[:, 1].float().mean() for m in region if m.any()]
        moved |= len(columns) > 1 and float(columns[0] - columns[-1]) > 1.0
    assert moved  # and so not one place in the image


def test_the_image_placement_keeps_one_frames_mask_on_every_frame():
    torch.manual_seed(1)
    world = surface_regions(_clip(slide=0.1), 0, FaultPlacement.WORLD)
    torch.manual_seed(1)  # the same balls
    image = surface_regions(_clip(slide=0.1), 0, FaultPlacement.IMAGE)
    assert image and len(image) == len(world)
    for fixed, moving in zip(image, world, strict=True):
        assert bool(fixed.any())
        assert bool((fixed == fixed[0]).all())  # one place in the image
        # and it is the world region's mask on the frame the ball is drawn on
        assert any(torch.equal(fixed[0], frame) for frame in moving)


def test_the_frame_placement_draws_a_region_on_every_frame():
    torch.manual_seed(1)
    views = _clip(slide=0.1)
    regions = surface_regions(views, 0, FaultPlacement.FRAME)
    assert regions
    limit = 2 * RANGES.radius[1] * 2.0
    for region in regions:
        assert bool(region.flatten(1).any(dim=1).all())  # one on every frame
        centres = []
        for view, mask in zip(views, region, strict=True):
            inside = view["pts3d"][0][mask]
            # one ball on each frame
            assert float(torch.cdist(inside, inside).max()) <= limit + 1e-4
            centres.append(inside.mean(dim=0))
        # but not the same ball from frame to frame
        assert float(torch.cdist(torch.stack(centres), centres[0][None]).max()) > 0.2


def test_the_placements_remove_a_like_share_of_a_frame():
    # the controls are only controls if one frame looks the same under each
    share = {}
    for placement in FaultPlacement:
        torch.manual_seed(11)
        masks = []
        for _ in range(60):
            masks += surface_regions(_clip(slide=0.02), 0, placement)
        share[placement] = float(torch.stack(masks).float().mean())
    assert max(share.values()) < 1.5 * min(share.values())


def test_a_frame_placed_bias_has_a_factor_for_every_frame():
    torch.manual_seed(3)
    views = _clip()
    apply_faults(views, 0, [DepthFault.SURFACE_BIAS], FaultPlacement.FRAME, ONE_REGION)
    ratio = (_values(views) / _gt(views)).log()
    factors = []
    for t in range(S):
        changed = ratio[t].abs() > 1e-6
        assert float(ratio[t][changed].max() - ratio[t][changed].min()) < 1e-4
        factors.append(float(ratio[t][changed].mean()))
    assert max(factors) - min(factors) > 0.05


def test_a_surface_hole_removes_the_region_and_nothing_else():
    torch.manual_seed(2)
    views = _clip()
    apply_faults(views, 0, [DepthFault.SURFACE_HOLE])
    fed, values, gt = _fed(views), _values(views), _gt(views)
    assert bool((~fed).any()) and bool(fed.any())
    assert torch.equal(values[fed], gt[fed])  # what is left is exact


def test_a_surface_bias_scales_the_region_by_one_factor():
    torch.manual_seed(3)
    views = _clip()
    # one region, so that the changed pixels carry one factor
    apply_faults(views, 0, [DepthFault.SURFACE_BIAS], ranges=ONE_REGION)
    ratio = (_values(views) / _gt(views)).log()
    changed = ratio.abs() > 1e-6
    assert bool(_fed(views).all()) and bool(changed.any())
    lo, hi = RANGES.surface_bias
    assert lo - 1e-4 <= float(ratio[changed].min())
    assert float(ratio[changed].max()) <= hi + 1e-4
    assert float(ratio[changed].max() - ratio[changed].min()) < 1e-4


def test_the_range_limit_removes_the_far_depth_on_every_frame():
    torch.manual_seed(4)
    # a floor that runs from 1 m to 4 m up the image, the same on every frame
    depth = torch.linspace(4.0, 1.0, H)[:, None].expand(H, W)
    views = [
        {
            "depthmap": depth[None].clone(),
            "sparse_depth": depth[None].clone(),
            "sparse_depth_mask": torch.ones(1, H, W, dtype=torch.bool),
        }
        for _ in range(S)
    ]
    apply_faults(views, 0, [DepthFault.RANGE])
    fed, gt = _fed(views), _gt(views)
    removed = float((~fed).float().mean())
    lo, hi = RANGES.range_quantile
    assert 1 - hi - 0.05 <= removed <= 1 - lo + 0.05
    assert float(gt[fed].max()) < float(gt[~fed].min())  # one distance decides
    assert all(torch.equal(m, fed[0]) for m in fed)  # on every frame
    assert torch.equal(_values(views)[fed], gt[fed])  # the near depth is exact
    assert torch.equal(_gt(views)[0], depth)  # and the far GT is still there


def test_boundary_errors_sit_on_both_sides_of_a_depth_edge():
    torch.manual_seed(5)
    views = _clip()
    apply_faults(views, 0, [DepthFault.BOUNDARY])
    values, gt = _values(views), _gt(views)
    changed = values != gt
    assert bool(changed.any()) and bool(_fed(views).all())
    # the object reads the wall on one side, the wall the object on the other
    assert bool((gt[changed] == 1.0).any()) and bool((gt[changed] == 2.0).any())
    assert bool((values[changed] > 1.0).all()) and bool((values[changed] < 2.0).all())
    reach = RANGES.boundary_shift[1]
    for t in range(S):
        rows, columns = changed[t].nonzero().unbind(1)
        for surface in (1.0, 2.0):  # within reach of both surfaces
            near = torch.nn.functional.max_pool2d(
                (gt[t] == surface).float()[None, None], 2 * reach + 1, 1, reach
            )[0, 0]
            assert bool((near[rows, columns] == 1).all())


def test_outliers_are_few_and_from_the_frame():
    torch.manual_seed(6)
    views = _clip()
    apply_faults(views, 0, [DepthFault.OUTLIER])
    values, gt = _values(views), _gt(views)
    changed = values != gt
    assert float(changed.float().mean()) <= RANGES.outlier_fraction[1] + 0.01
    assert bool((values >= 1.0).all()) and bool((values <= 2.0).all())


def test_speckle_grows_with_the_depth():
    torch.manual_seed(7)
    views = _clip()
    apply_faults(views, 0, [DepthFault.SPECKLE])
    error = (_values(views) / _gt(views)).log()
    gt = _gt(views)
    near, far = error[gt == 1.0].std(), error[gt == 2.0].std()
    assert float(far) > 1.5 * float(near) > 0
    assert float(far) <= RANGES.speckle[1] * 1.2
    assert abs(float(error.mean())) < 0.01


def test_speckle_stops_growing_at_the_cap():
    torch.manual_seed(8)
    # mostly 1 m, with a band 16 m away: 16 x the median depth
    depth = torch.ones(H, W)
    depth[:8] = 16.0
    views = [
        {
            "depthmap": depth[None].clone(),
            "sparse_depth": depth[None].clone(),
            "sparse_depth_mask": torch.ones(1, H, W, dtype=torch.bool),
        }
        for _ in range(S)
    ]
    apply_faults(views, 0, [DepthFault.SPECKLE])
    error = (_values(views) / _gt(views)).log()
    gt = _gt(views)
    ratio = float(error[gt == 16.0].std() / error[gt == 1.0].std())
    assert abs(ratio - RANGES.speckle_growth) < 0.4


def test_the_surface_faults_need_world_points():
    views = _clip()
    for view in views:
        del view["pts3d"]
    with pytest.raises(ValueError, match="pts3d"):
        apply_faults(views, 0, [DepthFault.SURFACE_HOLE])
    apply_faults(views, 0, [DepthFault.RANGE, DepthFault.OUTLIER])  # these do not


def test_a_faulty_clip_leaves_the_others_of_its_batch_alone():
    torch.manual_seed(8)
    views = _clip(batch=8)
    clean = [v["sparse_depth"].clone() for v in views]
    count = fault_depth(views, 0.5, list(DepthFault))
    assert 0 < count < 8
    touched = torch.stack(
        [
            (v["sparse_depth"] != c).flatten(1).any(1)
            for v, c in zip(views, clean, strict=True)
        ]
    ).any(0)
    assert int(touched.sum()) <= count


def test_the_fault_ranges_are_settings_of_the_run():
    # read by the faults: a speckle of exactly 0 leaves the values alone
    views = _clip()
    quiet = FaultRangesCfg(speckle=(0.0, 0.0))
    assert fault_depth(views, 1.0, [DepthFault.SPECKLE], ranges=quiet) == 1
    assert torch.equal(_values(views), _gt(views))
    # hashed with the run, one key per range
    wide = TrainCondCfg(depth_fault_ranges=FaultRangesCfg(radius=(0.1, 0.8)))
    wide.validate()
    manifest = experiment_manifest(wide)
    assert manifest["depth_fault_ranges.radius"] == [0.1, 0.8]
    assert manifest != experiment_manifest(TrainCondCfg())
    # a dict of lists after a round trip through a checkpoint; a checkpoint
    # from before the ranges were settings has none and gets the defaults
    saved = {"radius": [0.1, 0.8], "regions": [2, 3]}
    back = TrainCondCfg(depth_fault_ranges=saved)
    back.validate()
    assert back.depth_fault_ranges.radius == (0.1, 0.8)
    assert back.depth_fault_ranges.regions == (2, 3)
    assert back.depth_fault_ranges.speckle == RANGES.speckle
    with pytest.raises(ValueError, match="radius"):
        TrainCondCfg(depth_fault_ranges={"radius": [0.4, 0.1]}).validate()
    with pytest.raises(ValueError, match="regions"):
        TrainCondCfg(depth_fault_ranges={"regions": [0, 2]}).validate()


def test_the_fault_settings_are_checked():
    TrainCondCfg(depth_fault_p=0.5, depth_fault_kinds=["range", "outlier"]).validate()
    with pytest.raises(ValueError):
        TrainCondCfg(depth_fault_p=1.5).validate()
    with pytest.raises(ValueError):
        TrainCondCfg(depth_fault_p=0.5, depth_fault_kinds=[]).validate()
    with pytest.raises(ValueError):
        TrainCondCfg(depth_fault_kinds=["bias"]).validate()
    assert math.isclose(TrainCondCfg().depth_fault_p, 0.0)
    cfg = TrainCondCfg(depth_fault_placement="image")
    cfg.validate()
    assert cfg.depth_fault_placement is FaultPlacement.IMAGE
    assert TrainCondCfg().depth_fault_placement is FaultPlacement.WORLD
    with pytest.raises(ValueError):
        TrainCondCfg(depth_fault_placement="sensor").validate()
