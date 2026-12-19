"""Scale belief, measured: how long a stream keeps its metric scale after the
last metric observation, how fast it gets it back, and how well a predicted
distribution over the global log scale s_t is calibrated.

The belief is over one number per frame, s_t in depth = exp(s_t) x shape. Its
spread is the uncertainty about that number, not the spread of the per-pixel
log ratios (a frame can have a poor shape and a certain scale).
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# retention and recovery: from a per-frame error and the frames that were fed
# ---------------------------------------------------------------------------
def frames_since_fed(fed: np.ndarray) -> np.ndarray:
    """[S] frames since the last metric observation: 0 on a fed frame, k on
    the k-th frame after one, NaN before the first."""
    out = np.full(len(fed), np.nan)
    last = None
    for t, f in enumerate(fed):
        if f:
            last = t
        if last is not None:
            out[t] = t - last
    return out


BOOTSTRAP = 1000  # resamples of the clips behind every confidence interval


def clip_bootstrap(values: np.ndarray, level: float = 0.95, seed: int = 0):
    """(low, high) of the `level` interval of the median of a [clips, k] array
    pooled over both axes, resampling CLIPS with replacement: frames of one
    clip are not independent observations, clips are. NaN entries are left
    out of every median."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(values), size=(BOOTSTRAP, len(values)))
    medians = np.nanmedian(values[idx].reshape(BOOTSTRAP, -1), axis=1)
    tail = 100 * (1 - level) / 2
    low, high = np.nanpercentile(medians, [tail, 100 - tail])
    return float(low), float(high)


def retention(err: np.ndarray, fed: np.ndarray) -> dict:
    """A [clips, S] error against the frames since the last metric
    observation: every (clip, frame) at the same gap pooled. Per gap: the
    median, its 95% interval over clips (clip_bootstrap), the interquartile
    range of the pooled frames, the frames `n` and the clips with one. A gap
    only the end of one long dropout reaches rests on few frames."""
    since = frames_since_fed(fed)
    gaps = np.unique(since[np.isfinite(since)]).astype(int)
    keys = ("gap", "median", "ci_low", "ci_high", "q25", "q75", "n", "clips")
    rows: dict = {k: [] for k in keys}
    for gap in gaps:
        values = err[:, since == gap]
        finite = np.isfinite(values)
        if not finite.any():
            continue
        q25, median, q75 = np.percentile(values[finite], [25, 50, 75])
        low, high = clip_bootstrap(values)
        row = (int(gap), median, low, high, q25, q75, int(finite.sum()))
        for k, v in zip(keys, (*row, int(finite.any(1).sum())), strict=True):
            rows[k].append(v if isinstance(v, int) else float(v))
    return rows


RETURN_OFFSETS = (1, 2, 5)  # measurement-bearing frames received since the return


def return_errors(err: np.ndarray, fed: np.ndarray) -> dict:
    """Recovery when depth returns, without a tolerance: for every run of fed
    frames after the first, a [clips, S] error on the last frame before the
    run ("before") and on the frame that receives the run's k-th measurement
    (k in RETURN_OFFSETS). A run shorter than k is left out of that k. Per
    key: the median over clips and runs, its 95% interval over clips, and the
    (clip, run) pairs `n` behind it. Empty: depth never comes back."""
    edges = np.flatnonzero(np.diff(np.r_[False, fed, False].astype(np.int8)))
    runs = list(zip(edges[::2], edges[1::2], strict=True))[1:]
    out = {}
    for key in ("before", *RETURN_OFFSETS):
        frames = [
            start - 1 if key == "before" else start + key - 1
            for start, end in runs
            if key == "before" or end - start >= key
        ]
        if not frames:
            continue
        values = err[:, frames]
        low, high = clip_bootstrap(values)
        out[str(key)] = {
            "median": float(np.nanmedian(values)),
            "ci_low": low,
            "ci_high": high,
            "n": int(np.isfinite(values).sum()),
        }
    return out


# ---------------------------------------------------------------------------
# calibration of a predicted distribution over s_t against the oracle s*_t.
# Arrays broadcast; every function returns per-element values to average.
# ---------------------------------------------------------------------------
def _phi(z):
    return np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)


def _Phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def gaussian_nll(mu, sigma, x):
    """-log N(x; mu, sigma^2)."""
    return 0.5 * np.log(2 * math.pi * sigma**2) + 0.5 * ((x - mu) / sigma) ** 2


def gaussian_crps(mu, sigma, x):
    """Continuous ranked probability score of N(mu, sigma^2) at x (closed
    form): the absolute error when sigma -> 0, in the units of s."""
    z = (x - mu) / sigma
    return sigma * (z * (2 * _Phi(z) - 1) + 2 * _phi(z) - 1 / math.sqrt(math.pi))


def gaussian_interval(mu, sigma, level: float):
    """(low, high) of the central interval holding `level` of the mass."""
    # inverse normal CDF by bisection on the scalar quantile
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _Phi(mid) < 0.5 + level / 2 else (lo, mid)
    return mu - hi * sigma, mu + hi * sigma


def histogram_nll(edges: np.ndarray, probs: np.ndarray, x: float) -> float:
    """-log density at x of a piecewise-constant density: [K + 1] increasing
    bin edges, [K] bin masses summing to 1. x outside the edges has density 0
    (inf): the histogram's support has to cover the target."""
    if not edges[0] <= x <= edges[-1]:
        return math.inf
    k = min(int(np.searchsorted(edges, x, side="right")) - 1, len(probs) - 1)
    density = probs[k] / (edges[k + 1] - edges[k])
    return math.inf if density <= 0 else -math.log(density)


def histogram_cdf(edges: np.ndarray, probs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CDF of the piecewise-constant density at x (piecewise linear)."""
    return np.interp(x, edges, np.r_[0.0, np.cumsum(probs)], left=0.0, right=1.0)


def histogram_crps(edges: np.ndarray, probs: np.ndarray, x: float) -> float:
    """CRPS = integral of (CDF(y) - 1[y >= x])^2 dy, exact for the piecewise
    linear CDF: each segment (split at x) integrates a squared line."""
    knots = np.unique(np.r_[edges, np.clip(x, edges[0], edges[-1])])
    cdf = histogram_cdf(edges, probs, knots)
    total = abs(x - np.clip(x, edges[0], edges[-1]))  # the CDF is 0 or 1 out there
    for a, b, fa, fb in zip(knots[:-1], knots[1:], cdf[:-1], cdf[1:], strict=True):
        step = 1.0 if a >= x else 0.0
        ga, gb = fa - step, fb - step
        total += (b - a) * (ga * ga + ga * gb + gb * gb) / 3
    return float(total)


def histogram_interval(edges: np.ndarray, probs: np.ndarray, level: float):
    """(low, high) of the central interval holding `level` of the mass."""
    cdf = np.r_[0.0, np.cumsum(probs)]
    tail = (1 - level) / 2
    return float(np.interp(tail, cdf, edges)), float(np.interp(1 - tail, cdf, edges))


def coverage(low, high, x) -> float:
    """Share of targets inside their intervals: `level` when calibrated."""
    return float(np.mean((np.asarray(x) >= low) & (np.asarray(x) <= high)))
