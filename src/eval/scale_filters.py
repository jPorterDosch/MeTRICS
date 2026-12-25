"""Classical filters of the global log scale, on a frozen model's per-frame
predictions: the baselines a learned scale belief has to beat.

Every frame's prediction P_t is split, after the fact and without changing
it, into a shape with zero mean log depth and the scale the model gave it:

    P_t = exp(m_t) x shape_t,   m_t = mean_i log P_t(i)

A fed frame carries one measurement of the scale that shape should have,
z_t = mean over the fed pixels of log(sensor / shape_t), with variance R_t
(measurement_variance). A filter turns z_1..t into an estimate of s_t, and
the output would be exp(s_t) x shape_t. Two things can be filtered:

  absolute  the scale itself, s_t ~ z_t. Without a measurement the estimate
            stands still while the scene's scale moves with its content.
  residual  the correction to the model's own scale, c_t = z_t - m_t, the
            estimate being m_t + c_t: the model keeps following the scene
            from the images, the filter only keeps its calibration.

Every filter is causal and takes [S] arrays of one clip, NaN where the frame
has no measurement. Before the first measurement there is no estimate (NaN)
of an absolute scale, and a zero correction of a residual one.
"""

from __future__ import annotations

import math

import numpy as np

PATCH = 14  # side of a model patch, in pixels of the model grid


def occupied_patches(fed: np.ndarray) -> int:
    """How many PATCH x PATCH cells of the [H, W] mask `fed` hold a fed pixel:
    the samples of measurement_variance. A draw of whole patches gives its
    number of patches (pixels / 196); a sensor's isolated points give about
    one each, two points of one patch counting once."""
    rows, cols = np.nonzero(fed)
    # the (patch row, patch column) of every fed pixel, each pair kept once
    patches = np.stack([rows // PATCH, cols // PATCH], axis=1)
    return len(np.unique(patches, axis=0))


def measurement_variance(
    pixel_var: np.ndarray, samples: np.ndarray, scale: float = 1.0, floor: float = 0.0
):
    """R_t of z_t: the variance of the per-pixel log ratios over the number
    of independent samples, taken as the PATCHES with a fed pixel
    (occupied_patches: pixels of one patch share their error). This estimate
    leaves out what pixels cannot show -- patches are not independent of each
    other either -- so two tuned terms correct it: `scale` multiplies it (fed
    patches that do not represent the frame; below 1 for a sensor whose
    points of one patch do not share their error), and `floor` adds a
    variance that no number of pixels averages away (an error shared by the
    whole frame: a sensor bias, a per-frame scale noise)."""
    n = np.maximum(samples, 1.0)
    return scale * np.maximum(pixel_var, 1e-8) / n + floor


def hold(z: np.ndarray) -> np.ndarray:
    """The last measurement."""
    out, last = np.full(len(z), np.nan), np.nan
    for t, v in enumerate(z):
        last = v if np.isfinite(v) else last
        out[t] = last
    return out


def ema(z: np.ndarray, alpha: float) -> np.ndarray:
    """m_t = alpha m_{t-1} + (1 - alpha) z_t, held without a measurement."""
    out, m = np.full(len(z), np.nan), np.nan
    for t, v in enumerate(z):
        if np.isfinite(v):
            m = v if not np.isfinite(m) else alpha * m + (1 - alpha) * v
        out[t] = m
    return out


def kalman(z: np.ndarray, R: np.ndarray, q: float):
    """(mean, variance), [S] each, of a random walk s_t = s_{t-1} + N(0, q)
    observed as z_t = s_t + N(0, R_t). P is the variance of the estimate: it
    grows by q on every frame and shrinks with every measurement. A
    measurement moves the estimate by the share K = P / (P + R) of the
    distance to it (the gain): nearly all the way when the estimate is much
    less certain than the measurement (P >> R, after a long gap), hardly at
    all when it is the more certain of the two (P << R)."""
    mean, var = np.full(len(z), np.nan), np.full(len(z), np.nan)
    m, P = np.nan, np.nan
    for t, v in enumerate(z):
        if np.isfinite(m):
            P += q
        if np.isfinite(v):
            if not np.isfinite(m):
                m, P = v, R[t]
            else:
                K = P / (P + R[t])
                m, P = m + K * (v - m), (1 - K) * P
        mean[t], var[t] = m, P
    return mean, var


def histogram(
    z: np.ndarray,
    R: np.ndarray,
    q: float,
    edges: np.ndarray,
    jump: float = 0.01,
    outlier: float = 0.05,
) -> np.ndarray:
    """[S, K] bin masses of a discrete Bayes filter on the bins `edges`
    ([K + 1], uniform). What a Gaussian filter cannot hold: the transition is
    a random walk of variance q that with probability `jump` lands anywhere
    (a scene change), and a measurement is N(s, R_t) with probability
    1 - `outlier` and uninformative otherwise, so one wild measurement
    splits the belief instead of dragging it. NaN rows before the first
    measurement."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    K = len(centres)
    hops = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :])  # in bins
    steps = q / width**2  # the walk's variance, in bins squared
    if steps < 1 / 3:
        # a Gaussian sampled at the bin centres puts nothing on the next bin
        # once its std is under a bin (the belief would never spread, whatever
        # q): the three-point walk of the same variance instead
        walk = (1 - steps) * (hops == 0) + 0.5 * steps * (hops == 1)
    else:
        walk = np.exp(-0.5 * hops**2 / steps)
    walk /= walk.sum(0, keepdims=True)
    move = (1 - jump) * walk + jump / K
    out = np.full((len(z), K), np.nan)
    belief = None
    for t, v in enumerate(z):
        if belief is not None:
            belief = move @ belief
        if np.isfinite(v):
            # variance of the bin's own width added: a measurement narrower
            # than a bin must still land in one
            var = R[t] + width**2 / 12
            like = np.exp(-0.5 * (v - centres) ** 2 / var) / math.sqrt(
                2 * math.pi * var
            )
            if belief is None:
                # the first measurement is the belief, as in kalman: with the
                # outlier's share spread over the bins its mean would start
                # 5% of the way to their middle
                belief = like
            else:
                span = edges[-1] - edges[0]
                belief = belief * ((1 - outlier) * like + outlier / span)
            belief = belief / belief.sum()
        if belief is not None:
            out[t] = belief
    return out


def histogram_points(probs: np.ndarray, edges: np.ndarray) -> dict[str, np.ndarray]:
    """The three point readouts of [S, K] bin masses on uniform bins: the
    mean (least squared error), the median (least absolute error) and the
    mode (the likeliest hypothesis). NaN where the row is."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    ok = np.isfinite(probs).all(1)
    filled = np.where(ok[:, None], probs, 1.0 / probs.shape[1])
    cdf = np.cumsum(filled, 1)
    median = np.array([np.interp(0.5, np.r_[0.0, row], edges) for row in cdf])
    out = {
        "mean": filled @ centres,
        "median": median,
        "mode": centres[filled.argmax(1)],
    }
    return {k: np.where(ok, v, np.nan) for k, v in out.items()}


def residual(model_scale: np.ndarray, z: np.ndarray) -> np.ndarray:
    """c_t = z_t - m_t: the measurements as corrections of the model's own
    scale (NaN where z is)."""
    return z - model_scale
