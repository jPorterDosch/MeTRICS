"""The ray direction head (depth_cond RayHeadCfg): targets from intrinsics,
the loss, the head on the model's two forward paths, and its config."""

import math

import pytest
import torch

from streamvggt.depth_cond.config import MetricCfg, RayHeadCfg
from streamvggt.depth_cond.rays import (
    angular_error_deg,
    intrinsics_from_rays,
    patch_centres,
    ray_direction_loss,
    ray_directions,
)
from streamvggt.models.streamvggt import RayDirectionHead
from streamvggt.depth_cond.config import ScaleTokenCfg
from test_scale_token import DIM, H, W, fed_frames, frames, metric_model, tiny

PATCH = 14


def _K(fx=300.0, fy=310.0, cx=None, cy=None, hw=(H, W)):
    K = torch.eye(3)
    K[0, 0], K[1, 1] = fx, fy
    K[0, 2] = (hw[1] - 1) / 2 if cx is None else cx
    K[1, 2] = (hw[0] - 1) / 2 if cy is None else cy
    return K


def test_patch_centres_are_row_major_pixel_centres():
    uv = patch_centres((28, 42), PATCH)
    assert uv.shape == (6, 2)
    assert uv[0].tolist() == [6.5, 6.5] and uv[1].tolist() == [20.5, 6.5]
    assert uv[3].tolist() == [6.5, 20.5]  # second row starts after w_p patches


def test_directions_are_unit_and_follow_the_intrinsics():
    hw = (28, 42)
    K = _K(hw=hw)
    dirs = ray_directions(K[None], hw, PATCH)  # [1, P, 3]
    assert torch.allclose(dirs.norm(dim=-1), torch.ones(6))
    # symmetric about the principal point; all looking forward
    assert torch.allclose(dirs[0, 0, 0], -dirs[0, 2, 0], atol=1e-6)
    assert (dirs[..., 2] > 0).all()
    # a longer focal length narrows the bundle
    narrow = ray_directions(_K(fx=600.0, fy=620.0, hw=hw)[None], hw, PATCH)
    assert narrow[0, 0, 0].abs() < dirs[0, 0, 0].abs()


def test_intrinsics_are_recovered_from_their_own_rays():
    hw = (56, 84)
    K = torch.stack([_K(300.0, 310.0, 40.0, 30.0, hw), _K(520.0, 500.0, hw=hw)])
    fx, fy, cx, cy = intrinsics_from_rays(ray_directions(K, hw, PATCH), hw, PATCH)
    assert torch.allclose(fx, K[:, 0, 0], rtol=1e-4)
    assert torch.allclose(fy, K[:, 1, 1], rtol=1e-4)
    assert torch.allclose(cx, K[:, 0, 2], atol=1e-2)
    assert torch.allclose(cy, K[:, 1, 2], atol=1e-2)


def test_loss_is_zero_on_the_target_and_grows_with_the_focal_error():
    hw = (28, 42)
    views = [
        {"img": torch.zeros(2, 3, *hw), "camera_intrinsics": _K(hw=hw).expand(2, 3, 3)}
        for _ in range(3)
    ]
    exact = [
        {"ray_dirs": ray_directions(v["camera_intrinsics"], hw, PATCH)} for v in views
    ]
    assert float(ray_direction_loss(exact, views, PATCH)) < 1e-6

    def off(scale):
        K = _K(fx=300.0 * scale, fy=310.0 * scale, hw=hw).expand(2, 3, 3)
        return [{"ray_dirs": ray_directions(K, hw, PATCH)} for _ in views]

    near, far = (float(ray_direction_loss(off(s), views, PATCH)) for s in (1.1, 1.5))
    assert 0 < near < far


def test_head_starts_straight_ahead_and_is_unit():
    head = RayDirectionHead(2 * DIM, hidden=8)
    out = head(torch.randn(2, 3, 5, 2 * DIM))
    assert out.shape == (2, 3, 5, 3)
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 1.0]).expand_as(out), atol=1e-6)


@torch.no_grad()
def test_model_returns_rays_on_both_forward_paths_and_only_with_the_head():
    plain = tiny()
    assert "ray_dirs" not in plain(frames(S=2)).ress[0]
    m = tiny()
    m.ray_head = RayDirectionHead(2 * DIM, hidden=8)
    m.ray_head.net[-1].weight.normal_(std=0.1)
    fs = frames(S=3)
    par = torch.stack([r["ray_dirs"] for r in m(fs).ress], 1)  # [B, S, P, 3]
    seq = torch.stack([r["ray_dirs"] for r in m.inference(fs).ress], 1)
    assert par.shape == (1, 3, (H // PATCH) * (W // PATCH), 3)
    assert torch.allclose(par.norm(dim=-1), torch.ones_like(par[..., 0]), atol=1e-5)
    # frame 0 sees the same tokens on both paths; later frames differ by the
    # causal cache only when the parallel forward is not causal
    assert torch.allclose(par[:, 0], seq[:, 0], atol=1e-4)
    # the depth output does not depend on the head
    d0 = torch.stack([r["depth"] for r in plain(fs).ress], 1)
    d1 = torch.stack([r["depth"] for r in m(fs).ress], 1)
    assert torch.equal(d0, d1)


def test_config_is_off_by_default_and_refuses_a_zero_weight():
    assert MetricCfg().validate().ray_head.enabled is False
    RayHeadCfg(enabled=True).validate()
    for bad in (RayHeadCfg(enabled=True, weight=0.0), RayHeadCfg(weight=-1.0)):
        with pytest.raises(ValueError):
            bad.validate()


def test_metric_model_loads_pretrained_weights_and_trains_the_head(
    monkeypatch, tmp_path
):
    path = tmp_path / "pretrained.pth"
    sd = tiny().state_dict()  # a checkpoint from before the head existed
    torch.save(sd, path)
    m = metric_model(monkeypatch, ScaleTokenCfg(), ray=RayHeadCfg(enabled=True))
    m.load_pretrained(str(path))  # the missing ray_head.* keys are expected
    m.freeze_for_finetune()
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert "model.ray_head.net.3.weight" in names
    assert "model.aggregator.camera_token" not in names
    # anything else missing or left over is still refused
    torch.save({**sd, "bogus.weight": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError):
        m.load_pretrained(str(path))
    # without the head, the same checkpoint loads strictly and returns no rays
    plain = metric_model(monkeypatch, ScaleTokenCfg())
    torch.save(sd, path)
    plain.load_pretrained(str(path))
    assert plain.model.ray_head is None


def test_windowed_training_forward_carries_the_rays_and_the_loss_backpropagates(
    monkeypatch,
):
    m = metric_model(
        monkeypatch, ScaleTokenCfg(), window=2, ray=RayHeadCfg(enabled=True)
    )
    m.freeze_for_finetune()
    m.model.ray_head.net[-1].weight.data.normal_(std=0.1)
    views = fed_frames()
    K = _K(hw=(H, W)).expand(1, 3, 3)
    for v in views:
        v["camera_intrinsics"] = K
    out = m(views)
    n_patches = (H // PATCH) * (W // PATCH)
    assert all(r["ray_dirs"].shape == (1, n_patches, 3) for r in out.ress)
    loss = ray_direction_loss(out.ress, out.views, PATCH)
    loss.backward()
    grad = m.model.ray_head.net[1].weight.grad  # the head's first linear layer
    assert grad is not None and grad.abs().sum() > 0


def test_angular_error_sees_what_a_fitted_field_of_view_cannot():
    hw = (56, 84)
    K = _K(300.0, 300.0, hw=hw)
    exact = ray_directions(K[None], hw, PATCH)
    # float32 acos near 1: a few hundredths of a degree
    assert float(angular_error_deg(exact, K[None], hw)) < 0.05
    # every ray backwards: the same x/z and y/z, the opposite direction
    assert float(angular_error_deg(-exact, K[None], hw)) > 179.9
    # mirrored left-right: the same field of view, wrong rays
    mirrored = exact * torch.tensor([-1.0, 1.0, 1.0])
    assert float(angular_error_deg(mirrored, K[None], hw)) > 3.0
    # a known rotation of the whole bundle is its own error
    c, s = math.cos(math.radians(10.0)), math.sin(math.radians(10.0))
    rot = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    assert float(angular_error_deg(exact @ rot.T, K[None], hw)) == pytest.approx(
        10.0, abs=0.05
    )
    # the head at init (straight ahead): the mean off-axis angle, not zero
    ahead = torch.tensor([0.0, 0.0, 1.0]).expand_as(exact)
    want = torch.rad2deg(torch.acos(exact[..., 2].clamp(-1, 1))).mean()
    assert float(angular_error_deg(ahead, K[None], hw)) == pytest.approx(
        float(want), abs=0.05
    )
    # a non-finite direction: NaN for that frame, so the caller leaves it out
    broken = exact.clone()
    broken[0, 3, 1] = float("nan")
    assert torch.isnan(angular_error_deg(broken, K[None], hw)).all()


def test_pinhole_fit_is_not_biased_by_noise_and_refuses_backward_rays():
    hw = (392, 518)
    K = _K(400.0, 400.0, hw=hw)
    exact = ray_directions(K[None], hw, PATCH)  # [1, P, 3]
    g = torch.Generator().manual_seed(0)
    ratio = exact[..., :2] / exact[..., 2:]
    noisy = ratio + 0.2 * torch.randn(ratio.shape, generator=g)  # ~11 degrees per ray
    dirs = torch.nn.functional.normalize(
        torch.cat([noisy, torch.ones_like(noisy[..., :1])], -1), dim=-1
    )
    fx, fy, cx, cy = intrinsics_from_rays(dirs, hw, PATCH)
    # regressing the pixel on the noisy ratio would give ~0.6 * 400 here
    assert float(fx) == pytest.approx(400.0, rel=0.08)
    assert float(fy) == pytest.approx(400.0, rel=0.08)
    assert float(cx) == pytest.approx(float(K[0, 2]), abs=15.0)
    # a ray that does not look forward: no lens to read
    backward = exact.clone()
    backward[0, 0] = -backward[0, 0]
    assert all(torch.isnan(x).all() for x in intrinsics_from_rays(backward, hw, PATCH))
    assert all(torch.isnan(x).all() for x in intrinsics_from_rays(-exact, hw, PATCH))
    # no spread: an infinite focal length
    ahead = torch.tensor([0.0, 0.0, 1.0]).expand_as(exact)
    assert torch.isinf(intrinsics_from_rays(ahead, hw, PATCH)[0]).all()


def test_loss_is_the_angle_and_its_gradient_does_not_vanish_or_blow_up():
    hw = (28, 42)
    K = _K(hw=hw).expand(1, 3, 3)
    views = [{"img": torch.zeros(1, 3, *hw), "camera_intrinsics": K}]
    target = ray_directions(K, hw, PATCH)

    def turned(deg):  # every ray rotated about the y axis
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        R = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return (target @ R.T).requires_grad_()

    grads = {}
    for deg in (0.0, 0.5, 2.0, 20.0):
        dirs = turned(deg)
        loss = ray_direction_loss([{"ray_dirs": dirs}], views, PATCH)
        assert abs(float(loss) - math.radians(deg)) < 1e-4
        (grads[deg],) = torch.autograd.grad(loss, dirs)
        assert torch.isfinite(grads[deg]).all()
    # linear in the angle: as much gradient at half a degree as at twenty
    # (1 - cosine had 40 times less)
    small, large = grads[0.5].norm(), grads[20.0].norm()
    assert 0.8 < float(small / large) < 1.25


def test_off_centre_crop_moves_the_principal_point_with_the_pixels():
    import numpy as np

    from streamvggt.datasets.base.base_multiview_dataset import BaseMultiViewDataset

    W, H, res = 320, 240, (64, 48)
    K = np.array([[250.0, 0, 160.0], [0, 260.0, 120.0], [0, 0, 1]], np.float32)
    image = np.zeros((H, W, 3), np.uint8)
    # each pixel carries its own ray slope x/z: what the output's intrinsics
    # must reproduce at the pixel's new position
    slope = ((np.arange(W, dtype=np.float32) - K[0, 2]) / K[0, 0])[None].repeat(H, 0)

    ds = object.__new__(BaseMultiViewDataset)
    ds.aug_crop, ds.seq_aug_crop = 0, False
    centres = {}
    for shift in ((0.0, 0.0), (0.2, -0.1)):
        ds.principal_shift = np.array(shift)
        img, out, K2 = ds._crop_resize_if_necessary(image, slope.copy(), K.copy(), res)
        assert img.size == res and out.shape == (res[1], res[0])
        centres[shift] = K2[:2, 2]
        u = np.arange(res[0], dtype=np.float32)
        want = (u - K2[0, 2]) / K2[0, 0]
        # nearest-neighbour resampling: within a pixel and a half
        assert np.abs(out[res[1] // 2] - want).max() < 1.5 / K2[0, 0]
    assert np.abs(centres[(0.0, 0.0)] - np.array(res) / 2).max() <= 1.0
    moved = centres[(0.0, 0.0)] - centres[(0.2, -0.1)]
    assert np.abs(moved - np.round(np.array([0.2, -0.1]) * res)).max() <= 1.0
