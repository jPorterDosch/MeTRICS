"""Corruptions of the fed sparse depth, for scale_drift's --noise: what a
metric sensor gets wrong, applied to the measurements only (the GT and the
scored pixels are untouched).

  frame:SIGMA                 every fed pixel of frame t x exp(SIGMA eps_t),
                              one eps_t per frame, i.i.d. normal: noise ON
                              THE SCALE a frame's measurements carry, the
                              one a scale filter has to reject
  gauss:SIGMA                 every fed pixel x exp(SIGMA eps), eps i.i.d.
                              normal: independent per-pixel noise. A frame
                              feeds thousands of pixels, so its scale moves
                              by about SIGMA / sqrt(pixels): almost nothing
  outlier:FRACTION:SPREAD     a FRACTION of the fed pixels, drawn i.i.d., x
                              exp(u), u uniform in [-SPREAD, SPREAD]
  bias:FACTOR                 every fed pixel x FACTOR on every frame: a
                              miscalibrated sensor. No filter can remove it
  burst:FACTOR:LENGTH:PERIOD  x FACTOR on LENGTH frames in a row out of every
                              PERIOD (the phase drawn per clip): corruption
                              that lasts, then goes
  patch:AREA:FACTOR           x FACTOR inside one rectangle covering AREA of
                              the image (the image's aspect; placed per clip,
                              fixed over it): a surface the sensor misreads

Several are applied in the order given. Everything is drawn from the
generator passed in, so a clip's corruption is the same for every curve.

burst and patch are placed without regard to which frames a curve is fed or
where the fed pixels are, so a clip can come out untouched on the frames a
curve sees: corrupted_share says how much of each frame's fed depth changed.
"""

from __future__ import annotations

import numpy as np

KINDS = {"frame": 1, "gauss": 1, "outlier": 2, "bias": 1, "burst": 3, "patch": 2}


def parse_noise(text: str) -> tuple[str, tuple[float, ...]]:
    """`KIND:PARAM[:PARAM...]` -> (kind, params), refused if malformed."""
    kind, *params = text.split(":")
    if kind not in KINDS:
        raise ValueError(f"--noise {text!r}: kind is one of {sorted(KINDS)}")
    try:
        values = tuple(float(p) for p in params)
    except ValueError:
        raise ValueError(f"--noise {text!r}: parameters must be numbers") from None
    if len(values) != KINDS[kind]:
        raise ValueError(f"--noise {text!r}: {kind} takes {KINDS[kind]} parameter(s)")
    positive = values if kind != "outlier" else values[1:]
    if any(v <= 0 for v in positive) or (kind == "gauss" and values[0] <= 0):
        raise ValueError(f"--noise {text!r}: parameters must be positive")
    if kind == "outlier" and not 0 < values[0] <= 1:
        raise ValueError(f"--noise {text!r}: FRACTION must be in (0, 1]")
    if kind == "patch" and not values[0] <= 1:
        raise ValueError(f"--noise {text!r}: AREA must be in (0, 1]")
    if kind == "burst":
        length, period = values[1:]
        if length != int(length) or period != int(period) or length > period:
            raise ValueError(
                f"--noise {text!r}: LENGTH and PERIOD are frame counts, LENGTH <= PERIOD"
            )
    return kind, values


def corrupt(
    depth: np.ndarray,
    mask: np.ndarray,
    noise: tuple[str, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """[S, h, w] fed depth with every corruption of `noise` applied in order
    to the pixels of `mask` (a copy; pixels outside the mask are untouched)."""
    out = depth.astype(np.float64, copy=True)
    S, h, w = out.shape
    for text in noise:
        kind, p = parse_noise(text)
        factor = np.ones_like(out)
        if kind == "frame":
            factor[:] = np.exp(p[0] * rng.standard_normal((S, 1, 1)))
        elif kind == "gauss":
            factor = np.exp(p[0] * rng.standard_normal(out.shape))
        elif kind == "outlier":
            hit = rng.random(out.shape) < p[0]
            factor = np.where(hit, np.exp(rng.uniform(-p[1], p[1], out.shape)), 1.0)
        elif kind == "bias":
            factor[:] = p[0]
        elif kind == "burst":
            length, period = int(p[1]), int(p[2])
            phase = int(rng.integers(period))
            on = (np.arange(S) + phase) % period < length
            factor[on] = p[0]
        elif kind == "patch":
            side = np.sqrt(p[0])
            ph, pw = max(1, round(side * h)), max(1, round(side * w))
            top, left = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
            factor[:, top : top + ph, left : left + pw] = p[1]
        out = np.where(mask, out * factor, out)
    return out.astype(depth.dtype)


def corrupted_share(
    clean: np.ndarray, noisy: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """[S] share of each frame's fed pixels whose value a corruption changed
    (NaN for a frame with no fed pixel)."""
    fed = mask.reshape(len(mask), -1)
    changed = (noisy != clean).reshape(len(mask), -1) & fed
    with np.errstate(invalid="ignore"):
        return changed.sum(1) / np.where(fed.any(1), fed.sum(1), np.nan)
