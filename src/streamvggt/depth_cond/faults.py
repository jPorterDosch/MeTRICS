"""Sensor faults in the fed sparse depth of a training clip.

simulate_sparse_depth feeds exact samples of the GT depth, so nothing in
training ever says that a measurement can be wrong or missing for a reason.
This module corrupts the fed depth (view['sparse_depth'] and its mask) of a
share of the clips. The GT depth, and with it every loss target and the
oracle scale, stays as it was: the model is asked for the true depth from a
faulty input.

A fault is grouped by what it is attached to, which constrains how it
behaves over the frames of a clip:

  the SURFACE   surface-linked: the fault holds on a part of the scene while
                that part is in view, and moves through the image with the
                camera, as on a material the sensor cannot measure (specular,
                dark, transparent). It is not a simulation of materials: a
                region is a ball in WORLD coordinates, one centre (the world
                point view['pts3d'] of a random GT pixel) and one radius for
                the whole clip, and covers the pixels of every frame whose
                world point lies inside it. It does not follow an object
                that moves in the world.
      SURFACE_HOLE   no depth on the region
      SURFACE_BIAS   the region's depth x one factor (a wrong surface, as
                     behind glass)

  the SENSOR    sensor-linked: a limit of the device. Constant over the
                clip, in the sensor's own terms.
      RANGE          no depth beyond a distance; the GT beyond it is still
                     supervised
      BOUNDARY       a pixel beside a depth edge reads the surface across
                     it, nearer or farther, or a depth between the two: the
                     offset between a depth sensor and the camera (far depth
                     on the near surface), a depth map that is misregistered
                     or fattens the foreground (near depth on the far one),
                     and the mixed returns of a time-of-flight pixel. The
                     pixel it reads is one image offset per clip

  the MEASUREMENT  measurement-level: redrawn on every frame.
      OUTLIER        a few fed pixels read a depth from elsewhere in the
                     frame (a wrong match, a multi-path return)
      SPECKLE        every fed pixel x exp(sigma eps), sigma growing with
                     the depth, up to a cap

The strengths are drawn per clip from the ranges of RANGES. They are wide on
purpose and not fitted to a sensor: the point is that the model meets every
kind at many strengths, not that it meets one device.

A whole-clip bias of the fed depth is not a kind: with every measurement off
by the same factor nothing in the input says so, and the target would only
add noise to the scale.

Uses the global torch RNG, like the sparse simulation and the depth dropout.
"""

from __future__ import annotations

import math

import torch

from .config import DepthFault

# What a faulty clip draws its strengths from, uniformly (integers included).
# Only the OUTLIER numbers come from a paper; the rest are chosen wide and
# have no measurement behind them.
RANGES = {
    # odds that a faulty clip carries a given kind (at least one always)
    "kind_odds": 0.5,
    # surface regions per clip, and each one's radius as a share of the median
    # depth of the frame its centre is drawn on
    "regions": (1, 4),
    "radius": (0.05, 0.4),
    # log factor of a SURFACE_BIAS region: half to twice the depth
    "surface_bias": (-0.7, 0.7),
    # RANGE: the quantile of the clip's GT depth the sensor reaches
    "range_quantile": (0.3, 0.9),
    # BOUNDARY: pixels between a pixel and the one it reads, and the log
    # depth ratio from which two neighbours count as two surfaces
    "boundary_shift": (1, 8),
    "boundary_edge": 0.1,
    # OUTLIER: share of the fed pixels (0-5% and the 5th-95th percentile of
    # the frame's depth are OMNI-DC's, arXiv 2411.19278 appendix F.2)
    "outlier_fraction": (0.0, 0.05),
    "outlier_quantiles": (0.05, 0.95),
    # SPECKLE: sigma of the log depth at the frame's median depth. It grows
    # in proportion to the depth, up to speckle_growth x that sigma: without
    # the cap the far pixels of an outdoor frame are fed noise only
    "speckle": (0.005, 0.05),
    "speckle_growth": 4.0,
}


def _uniform(lo: float, hi: float, device) -> float:
    return lo + (hi - lo) * float(torch.rand((), device=device))


def _integer(lo: int, hi: int, device) -> int:  # uniform in [lo, hi]
    return int(torch.randint(lo, hi + 1, (), device=device))


def _quantile(values: torch.Tensor, q) -> torch.Tensor:
    """torch.quantile of a 1-D tensor of any length (it refuses more than
    16M values): an even subsample of at most a million."""
    step = max(1, values.numel() // 1_000_000)
    q = torch.as_tensor(q, dtype=torch.float32, device=values.device)
    return torch.quantile(values[::step].float(), q)


def _depth(view: dict) -> torch.Tensor:
    depth = view["depthmap"]
    return depth[..., 0] if depth.dim() == 4 else depth


def surface_regions(views: list[dict], b: int) -> list[torch.Tensor]:
    """[S, H, W] bool masks, one per region drawn for clip `b`: the pixels of
    every frame whose world point lies in the region. Empty list for a clip
    without a valid GT pixel."""
    device = views[0]["sparse_depth"].device
    regions = []
    for _ in range(_integer(*RANGES["regions"], device)):
        t = _integer(0, len(views) - 1, device)
        valid = _depth(views[t])[b] > 0
        if not valid.any():
            continue
        spots = valid.nonzero()
        y, x = spots[_integer(0, len(spots) - 1, device)]
        centre = views[t]["pts3d"][b, y, x]
        radius = _uniform(*RANGES["radius"], device) * float(
            _depth(views[t])[b][valid].median()
        )
        regions.append(
            torch.stack(
                [
                    ((v["pts3d"][b] - centre).norm(dim=-1) < radius)
                    & (_depth(v)[b] > 0)
                    for v in views
                ]
            )
        )
    return regions


def _across_edge(depth: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """[H, W] depth of the pixel (dy, dx) away, 0 where that is off the
    image."""
    out = torch.roll(depth, shifts=(dy, dx), dims=(0, 1))
    H, W = depth.shape
    if dy > 0:
        out[:dy] = 0
    elif dy < 0:
        out[H + dy :] = 0
    if dx > 0:
        out[:, :dx] = 0
    elif dx < 0:
        out[:, W + dx :] = 0
    return out


def apply_faults(views: list[dict], b: int, kinds: list[DepthFault]) -> None:
    """Every fault of `kinds` on clip `b` of the batch, in place, strengths
    drawn from RANGES. Removal first, then the values of what is left."""
    device = views[0]["sparse_depth"].device
    S = len(views)
    depth = torch.stack([v["sparse_depth"][b] for v in views]).clone()  # [S,H,W]
    fed = torch.stack([v["sparse_depth_mask"][b] for v in views]).clone()
    gt = torch.stack([_depth(v)[b] for v in views]).to(depth)

    surface = [k for k in kinds if k in (DepthFault.SURFACE_HOLE, DepthFault.SURFACE_BIAS)]
    if surface and "pts3d" not in views[0]:
        raise ValueError(
            f"depth faults {[k.value for k in surface]} need view['pts3d'] "
            "(world points), which this batch does not carry"
        )

    if DepthFault.SURFACE_HOLE in kinds:
        for region in surface_regions(views, b):
            fed &= ~region
    if DepthFault.RANGE in kinds and (gt > 0).any():
        reach = _quantile(gt[gt > 0], _uniform(*RANGES["range_quantile"], device))
        fed &= gt <= reach

    if DepthFault.SURFACE_BIAS in kinds:
        for region in surface_regions(views, b):
            log_factor = _uniform(*RANGES["surface_bias"], device)
            depth = torch.where(region, depth * math.exp(log_factor), depth)
    if DepthFault.BOUNDARY in kinds:
        shift = _integer(*RANGES["boundary_shift"], device)
        angle = _uniform(0.0, 2.0 * math.pi, device)
        dy, dx = round(shift * math.sin(angle)), round(shift * math.cos(angle))
        for t in range(S):
            other = _across_edge(gt[t], dy, dx)
            own = gt[t].clamp_min(1e-6)
            # either way across the edge: far depth on the near surface on
            # one side of an object, near depth on the far one on the other
            step = (other.clamp_min(1e-6) / own).log().abs()
            hit = (gt[t] > 0) & (other > 0) & (step > RANGES["boundary_edge"])
            mix = torch.rand(gt[t].shape, device=device)  # 0 own .. 1 the other
            between = own ** (1 - mix) * other.clamp_min(1e-6) ** mix
            depth[t] = torch.where(hit, between, depth[t])
    if DepthFault.OUTLIER in kinds:
        fraction = _uniform(*RANGES["outlier_fraction"], device)
        for t in range(S):
            if not fed[t].any():
                continue
            lo, hi = _quantile(depth[t][fed[t]], RANGES["outlier_quantiles"])
            hit = torch.rand(depth[t].shape, device=device) < fraction
            value = lo + (hi - lo) * torch.rand(depth[t].shape, device=device)
            depth[t] = torch.where(hit, value.to(depth), depth[t])
    if DepthFault.SPECKLE in kinds:
        sigma = _uniform(*RANGES["speckle"], device)
        for t in range(S):
            if not fed[t].any():
                continue
            relative = gt[t] / gt[t][fed[t]].median().clamp_min(1e-6)
            relative = relative.clamp(max=RANGES["speckle_growth"])
            depth[t] = depth[t] * torch.exp(sigma * relative * torch.randn_like(depth[t]))

    depth = depth * fed
    for t, view in enumerate(views):
        view["sparse_depth"][b] = depth[t]
        view["sparse_depth_mask"][b] = fed[t]


def fault_depth(views: list[dict], p: float, kinds: list[DepthFault]) -> int:
    """With probability `p` per clip, corrupt its fed sparse depth with a
    random non-empty subset of `kinds` (each kind in with odds
    RANGES["kind_odds"]). In place; returns the number of clips corrupted. The views' fed
    tensors are replaced by copies first, so nothing shared with the GT is
    written to."""
    kinds = [DepthFault(k) for k in kinds]
    if p <= 0 or not kinds or "sparse_depth" not in views[0]:
        return 0
    B = views[0]["sparse_depth"].shape[0]
    device = views[0]["sparse_depth"].device
    faulty = torch.rand(B, device=device) < p
    if not faulty.any():
        return 0
    for view in views:
        view["sparse_depth"] = view["sparse_depth"].clone()
        view["sparse_depth_mask"] = view["sparse_depth_mask"].clone()
    for b in faulty.nonzero().flatten().tolist():
        odds = RANGES["kind_odds"]
        chosen = [k for k in kinds if float(torch.rand((), device=device)) < odds]
        if not chosen:
            chosen = [kinds[_integer(0, len(kinds) - 1, device)]]
        apply_faults(views, b, chosen)
    return int(faulty.sum())
