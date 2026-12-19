"""Per-pixel ray directions as a training target (config.RayHeadCfg): the unit
ray through every patch centre, in the frame's own camera coordinates. It
depends on the intrinsics alone -- no pose, no reference frame -- so it makes
the camera's field of view something the model has to output.

The direction-only half of a depth-ray target (Depth Anything 3 predicts a
dense ray map of origin and direction next to depth; the origins are the
camera motion, which this model does not predict).

Kept out of sparse.py: the benchmark imports that module, and its results
record every file they import (eval.provenance.loaded_code).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def patch_centres(hw: tuple[int, int], patch: int, device=None) -> torch.Tensor:
    """[h_p * w_p, 2] (u, v) pixel coordinates of the patch centres, row-major
    (the patch tokens' order), a pixel's centre at its integer index."""
    h, w = hw
    v = torch.arange(h // patch, device=device, dtype=torch.float32) * patch
    u = torch.arange(w // patch, device=device, dtype=torch.float32) * patch
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], -1).reshape(-1, 2) + (patch - 1) / 2


def ray_directions(K: torch.Tensor, hw: tuple[int, int], patch: int) -> torch.Tensor:
    """[..., P, 3] unit ray directions at the patch centres for intrinsics
    K [..., 3, 3] (pixels, at the resolution `hw`): normalise(K^-1 [u, v, 1])."""
    uv = patch_centres(hw, patch, K.device)
    pix = torch.cat([uv, torch.ones_like(uv[:, :1])], -1)  # [P, 3]
    dirs = torch.einsum("...ij,pj->...pi", torch.linalg.inv(K.float()), pix)
    return F.normalize(dirs, dim=-1)


def ray_direction_loss(
    preds: list[dict], views: list[dict], patch: int
) -> torch.Tensor:
    """Mean angle, in radians, between each frame's predicted directions
    (pred["ray_dirs"], [B, P, 3]) and the ones its intrinsics give.

    The angle itself, not 1 - cosine: that is theta^2 / 2 for a small error,
    so its gradient vanishes as the rays get roughly right (6e-4 at 2 degrees,
    against 0.035 rad here) and the backbone stops hearing about the camera.
    atan2(|d x t|, d . t) and not acos(d . t), whose gradient is infinite at a
    perfect prediction; the clamp keeps the norm's gradient finite there."""
    total = 0.0
    for pred, view in zip(preds, views, strict=True):
        dirs = pred["ray_dirs"]
        hw = tuple(int(x) for x in view["img"].shape[-2:])
        target = ray_directions(view["camera_intrinsics"].to(dirs.device), hw, patch)
        dirs = dirs.float()
        sin = torch.linalg.cross(dirs, target).pow(2).sum(-1).clamp_min(1e-16).sqrt()
        total = total + torch.atan2(sin, (dirs * target).sum(-1)).mean()
    return total / len(preds)


def angular_error_deg(
    dirs: torch.Tensor, K: torch.Tensor, hw: tuple[int, int]
) -> torch.Tensor:
    """[...] mean angle, in degrees, between predicted directions [..., P, 3]
    and the ones the intrinsics K [..., 3, 3] give at the patch centres. The
    patch size follows from P and `hw`. Direct, so it sees what a fitted
    field of view cannot: a backwards bundle scores ~180, a mirrored one its
    full spread. NaN for a frame with any non-finite direction."""
    patch = round((hw[0] * hw[1] / dirs.shape[-2]) ** 0.5)
    target = ray_directions(K.to(dirs.device), hw, patch)
    cos = (F.normalize(dirs.float(), dim=-1) * target).sum(-1).clamp(-1.0, 1.0)
    err = torch.rad2deg(torch.acos(cos)).mean(-1)
    bad = ~torch.isfinite(dirs).all(-1).all(-1)
    return torch.where(bad, torch.full_like(err, float("nan")), err)


def intrinsics_from_rays(dirs: torch.Tensor, hw: tuple[int, int], patch: int):
    """(fx, fy, cx, cy), each [...], of the pinhole camera that best explains
    directions [..., P, 3], for reading a focal length off a trained head.
    Least squares of x/z on u (x/z = (u - cx) / fx) and y/z on v: the pixel
    grid is exact and the predicted ratio carries the noise, so this is the
    direction whose slope the noise does not bias (the other way round
    shortens the focal length). NaN for a frame with a ray that does not
    look forward (z <= 0), where x/z says nothing about the lens; a bundle
    with no spread gives an infinite focal length."""
    uv = patch_centres(hw, patch, dirs.device)
    dirs = dirs.float()
    forward = (dirs[..., 2] > 0).all(-1)
    z = dirs[..., 2].clamp(min=1e-6)

    def fit(pix: torch.Tensor, ratio: torch.Tensor):
        pm, rm = pix.mean(), ratio.mean(-1, keepdim=True)
        slope = ((pix - pm) * (ratio - rm)).sum(-1) / ((pix - pm) ** 2).sum()
        focal = 1.0 / slope
        centre = pm - rm[..., 0] * focal
        nan = torch.full_like(focal, float("nan"))
        return torch.where(forward, focal, nan), torch.where(forward, centre, nan)

    fx, cx = fit(uv[:, 0], dirs[..., 0] / z)
    fy, cy = fit(uv[:, 1], dirs[..., 1] / z)
    return fx, fy, cx, cy
