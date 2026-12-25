"""eval.scale_belief (retention, relock, calibration) and eval.depth_noise."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from eval import depth_noise as DN  # noqa: E402
from eval import scale_belief as SB  # noqa: E402


def test_frames_since_fed_counts_from_the_last_fed_frame():
    fed = np.array([0, 1, 1, 0, 0, 0, 1, 0], bool)
    want = [np.nan, 0, 0, 1, 2, 3, 0, 1]
    np.testing.assert_array_equal(SB.frames_since_fed(fed), want)


def test_retention_pools_frames_at_the_same_gap():
    fed = np.array([1, 0, 0, 1, 0, 0], bool)
    # the error is the gap itself in clip 0 and twice it in clip 1
    since = SB.frames_since_fed(fed)
    err = np.stack([since, 2 * since])
    err[1, 5] = np.nan  # a frame without a score is left out, not counted
    r = SB.retention(err, fed)
    assert r["gap"] == [0, 1, 2]
    assert r["n"] == [4, 4, 3] and r["clips"] == [2, 2, 2]
    assert r["median"] == [0.0, 1.5, 2.0]


def test_retention_interval_resamples_clips_not_frames():
    fed = np.array([1] + [0] * 40, bool)
    rng = np.random.default_rng(0)
    # every clip has its own level, its frames barely differ: 41 frames a
    # clip are one observation each, and the interval has to say so
    level = rng.normal(size=(30, 1))
    err = level + 0.01 * rng.normal(size=(30, 41))
    r = SB.retention(err, fed)
    width = r["ci_high"][5] - r["ci_low"][5]
    assert r["clips"][5] == 30 and r["n"][5] == 30
    assert 0.3 < width < 1.2  # ~ 2 x 1.96 x 1.25 / sqrt(30) for a median
    assert r["ci_low"][5] <= r["median"][5] <= r["ci_high"][5]


def test_return_errors_read_fixed_offsets_and_skip_short_runs():
    fed = np.zeros(30, bool)
    fed[0:5] = fed[10:20] = fed[25:27] = True
    err = np.tile(np.arange(30.0), (4, 1))  # the error is the frame index
    r = SB.return_errors(err, fed)
    # runs at 10 (10 frames) and 25 (2 frames): the 5th measurement only in one
    assert r["before"]["median"] == np.median([9, 24]) and r["before"]["n"] == 8
    assert r["1"]["median"] == np.median([10, 25])
    assert r["2"]["median"] == np.median([11, 26])
    assert r["5"]["median"] == 14 and r["5"]["n"] == 4
    assert SB.return_errors(err, np.arange(30) < 5) == {}


def test_gaussian_scores_against_numerical_integrals():
    mu, sigma, x = 0.3, 0.2, 0.55
    y = np.linspace(mu - 12 * sigma, mu + 12 * sigma, 400001)
    pdf = np.exp(-0.5 * ((y - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    cdf = np.cumsum(pdf) * (y[1] - y[0])
    crps = np.sum((cdf - (y >= x)) ** 2) * (y[1] - y[0])
    assert abs(SB.gaussian_crps(mu, sigma, x) - crps) < 1e-4
    assert abs(SB.gaussian_nll(mu, sigma, x) + math.log(np.interp(x, y, pdf))) < 1e-6
    # a sharp belief scores its absolute error
    assert abs(SB.gaussian_crps(mu, 1e-9, x) - abs(x - mu)) < 1e-6
    lo, hi = SB.gaussian_interval(mu, sigma, 0.9)
    assert abs((hi - mu) / sigma - 1.6449) < 1e-3 and abs(mu - lo - (hi - mu)) < 1e-12


def test_histogram_scores_against_numerical_integrals():
    edges = np.array([-1.0, -0.2, 0.1, 0.4, 1.5])
    probs = np.array([0.1, 0.5, 0.3, 0.1])
    y = np.linspace(-3, 3, 600001)
    cdf = SB.histogram_cdf(edges, probs, y)
    for x in (-2.0, -0.5, 0.1, 0.25, 2.2):
        crps = np.sum((cdf - (y >= x)) ** 2) * (y[1] - y[0])
        assert abs(SB.histogram_crps(edges, probs, x) - crps) < 1e-4
    assert abs(SB.histogram_nll(edges, probs, 0.0) + math.log(0.5 / 0.3)) < 1e-12
    assert SB.histogram_nll(edges, probs, 2.0) == math.inf  # outside the support
    lo, hi = SB.histogram_interval(edges, probs, 0.8)
    assert abs(lo + 0.2) < 1e-12 and abs(hi - 0.4) < 1e-12


def test_coverage_of_a_calibrated_gaussian_is_its_level():
    rng = np.random.default_rng(0)
    mu, sigma = rng.normal(size=20000), rng.uniform(0.1, 2.0, 20000)
    x = mu + sigma * rng.standard_normal(20000)
    lo, hi = SB.gaussian_interval(mu, sigma, 0.9)
    assert abs(SB.coverage(lo, hi, x) - 0.9) < 0.01
    lo, hi = SB.gaussian_interval(mu, 0.5 * sigma, 0.9)  # overconfident
    assert SB.coverage(lo, hi, x) < 0.65


def _fed(shape=(12, 20, 30), seed=1):
    rng = np.random.default_rng(seed)
    depth = rng.uniform(1.0, 4.0, shape).astype(np.float32)
    mask = rng.random(shape) < 0.3
    return np.where(mask, depth, 0).astype(np.float32), mask


def test_noise_touches_the_fed_pixels_only_and_is_seeded():
    depth, mask = _fed()
    for spec in (
        "frame:0.1",
        "gauss:0.1",
        "outlier:0.2:1.0",
        "bias:1.2",
        "burst:1.3:3:6",
        "patch:0.25:1.5",
    ):
        a = DN.corrupt(depth, mask, (spec,), np.random.default_rng(7))
        b = DN.corrupt(depth, mask, (spec,), np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[~mask], depth[~mask])
        assert a.dtype == depth.dtype and (a[mask] > 0).all()
        assert not np.array_equal(a, depth)


def test_each_noise_kind_does_what_it_says():
    depth, mask = _fed((12, 40, 60))
    ratio = lambda spec: np.log(  # noqa: E731
        DN.corrupt(depth, mask, (spec,), np.random.default_rng(3))[mask] / depth[mask]
    )
    assert abs(ratio("gauss:0.1").std() - 0.1) < 0.01

    # per-pixel noise leaves a frame's scale alone; per-frame noise IS that scale
    def frame_scale(spec):
        out = DN.corrupt(depth, mask, (spec,), np.random.default_rng(3))
        return np.array(
            [np.log(out[t][mask[t]] / depth[t][mask[t]]).mean() for t in range(12)]
        )

    assert np.abs(frame_scale("gauss:0.1")).max() < 0.02
    assert 0.03 < frame_scale("frame:0.1").std() < 0.25
    one = DN.corrupt(depth, mask, ("frame:0.1",), np.random.default_rng(3))
    assert np.log(one[0][mask[0]] / depth[0][mask[0]]).std() < 1e-6  # one factor
    hit = np.abs(ratio("outlier:0.2:1.0")) > 1e-6
    assert abs(hit.mean() - 0.2) < 0.02
    np.testing.assert_allclose(ratio("bias:1.2"), math.log(1.2), atol=1e-6)

    def frames_hit(spec):
        out = DN.corrupt(depth, mask, (spec,), np.random.default_rng(3))
        return np.array(
            [not np.allclose(out[t][mask[t]], depth[t][mask[t]]) for t in range(12)]
        )

    burst = frames_hit("burst:1.3:2:6")
    assert burst.sum() == 4 and burst[:6].sum() == 2  # 2 of every 6
    noisy = DN.corrupt(depth, mask, ("burst:1.3:2:6",), np.random.default_rng(3))
    share = DN.corrupted_share(depth, noisy, mask)
    np.testing.assert_array_equal(share, burst.astype(float))  # all of a frame or none
    empty = mask.copy()
    empty[0] = False
    assert np.isnan(DN.corrupted_share(depth, noisy, empty)[0])
    patch = DN.corrupt(depth, mask, ("patch:0.25:1.5",), np.random.default_rng(3))
    changed = ~np.isclose(patch, depth) & mask
    assert frames_hit("patch:0.25:1.5").all()
    rows, cols = (
        np.flatnonzero(changed.any((0, 2))),
        np.flatnonzero(changed.any((0, 1))),
    )
    # one rectangle of a quarter of the image, the same on every frame
    assert rows.max() - rows.min() < 20 and cols.max() - cols.min() < 30
    # in order: a bias on top of a bias multiplies
    np.testing.assert_allclose(
        np.log(
            DN.corrupt(depth, mask, ("bias:1.2", "bias:1.5"), np.random.default_rng(0))[
                mask
            ]
            / depth[mask]
        ),
        math.log(1.8),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "blur:1",
        "gauss",
        "gauss:x",
        "gauss:0",
        "outlier:1.5:1",
        "burst:1.2:8:4",
        "patch:2:1.5",
    ],
)
def test_malformed_noise_is_refused(bad):
    with pytest.raises(ValueError):
        DN.parse_noise(bad)


def test_feed_summary_reports_what_scheduled_frames_were_given():
    import scale_drift as SD

    fed = np.array([1, 1, 0, 0, 1], bool)
    share = np.array([[0.05, 0.05, 0.0, 0.0, 0.05], [0.04, 0.0, 0.0, 0.0, 0.04]])
    corrupted = np.array(
        [[1.0, 0.0, np.nan, np.nan, 0.0], [0.0, np.nan, np.nan, np.nan, 0.0]]
    )
    r = SD.feed_summary(share, corrupted, fed)
    assert abs(r["fed_share_mean"] - (0.05 * 3 + 0.04 * 2) / 6) < 1e-12
    assert r["scheduled_frames_without_measurement"] == 1
    assert abs(r["corrupted_share_mean"] - 1 / 6) < 1e-12
    assert r["clips_untouched"] == 0.5
    assert SD.feed_summary(np.full((2, 5), np.nan), corrupted, fed) is None
