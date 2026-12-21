"""eval.scale_filters, scale_drift.scale_measurements and scale_filters_eval."""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import scale_drift as SD  # noqa: E402
import scale_filters_eval as FE  # noqa: E402
from eval import scale_filters as SF  # noqa: E402

NAN = np.nan


def test_hold_and_ema_keep_their_estimate_without_a_measurement():
    z = np.array([NAN, 1.0, NAN, 3.0, NAN])
    np.testing.assert_array_equal(SF.hold(z), [NAN, 1.0, 1.0, 3.0, 3.0])
    np.testing.assert_allclose(SF.ema(z, 0.5), [NAN, 1.0, 1.0, 2.0, 2.0])


def test_kalman_trusts_a_measurement_by_how_uncertain_it_has_become():
    R = np.full(60, 0.01)
    z = np.full(60, NAN)
    z[:10] = 0.0
    z[10], z[59] = 1.0, 1.0  # the same surprise right away, and after 48 blind frames
    mean, var = SF.kalman(z, R, q=1e-3)
    assert np.isnan(mean[:0]).all() and mean[0] == 0.0 and var[0] == 0.01
    assert (np.diff(var[:10]) < 0).all()  # every measurement sharpens it
    np.testing.assert_allclose(np.diff(var[11:59]), 1e-3)  # every blind frame blurs it
    gain_now = mean[10] - mean[9]
    gain_late = mean[59] - mean[58]
    assert 0.1 < gain_now < 0.5 < gain_late < 1.0


def test_histogram_filter_matches_kalman_when_everything_is_gaussian():
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(0, 0.01, 80))
    R = np.full(80, 0.02**2)
    z = truth + rng.normal(0, 0.02, 80)
    z[30:50] = NAN
    edges = np.linspace(-1, 1, 801)
    mean, var = SF.kalman(z, R, q=1e-4)
    probs = SF.histogram(z, R, 1e-4, edges, jump=0.0, outlier=0.0)
    points = SF.histogram_points(probs, edges)
    np.testing.assert_allclose(points["mean"], mean, atol=3e-3)
    centres = 0.5 * (edges[:-1] + edges[1:])
    spread = (probs * (centres - points["mean"][:, None]) ** 2).sum(1)
    np.testing.assert_allclose(spread[45], var[45], rtol=0.15)  # blurred by the gap


def test_histogram_filter_is_not_dragged_by_one_wild_measurement():
    R = np.full(30, 0.02**2)
    z = np.zeros(30)
    z[20] = 0.6
    edges = np.linspace(-1, 1, 401)
    mean, _ = SF.kalman(z, R, q=1e-4)
    points = SF.histogram_points(SF.histogram(z, R, 1e-4, edges), edges)
    assert mean[20] > 0.1  # the Gaussian filter averages it in
    assert abs(points["mode"][20]) < 0.01 and abs(points["median"][20]) < 0.01
    # but when it stays, it is a new scene, and the belief moves there
    z[20:] = 0.6
    points = SF.histogram_points(SF.histogram(z, R, 1e-4, edges), edges)
    assert abs(points["mode"][29] - 0.6) < 0.01


def test_histogram_starts_on_its_first_measurement():
    edges = np.linspace(-2, 4, 301)
    z, R = np.array([0.5]), np.array([1e-3])
    mean = SF.histogram_points(SF.histogram(z, R, 1e-4, edges), edges)["mean"]
    assert abs(mean[0] - 0.5) < 2e-3  # not pulled to the bins' middle (1.0)


def test_histogram_points_differ_on_two_hypotheses():
    edges = np.linspace(0, 1, 11)
    probs = np.zeros((2, 10))
    probs[0, 1], probs[0, 8] = 0.6, 0.4
    probs[1] = NAN
    p = SF.histogram_points(probs, edges)
    assert abs(p["mean"][0] - (0.6 * 0.15 + 0.4 * 0.85)) < 1e-12  # between the two
    assert abs(p["mode"][0] - 0.15) < 1e-12 and 0.1 < p["median"][0] < 0.2
    assert all(np.isnan(v[1]) for v in p.values())


def test_measurement_variance_counts_patches_not_pixels():
    R = SF.measurement_variance(np.array([0.04, 0.04]), np.array([196 * 4, 10]))
    np.testing.assert_allclose(
        R, [0.01, 0.04]
    )  # 4 patches; under one patch = one sample
    assert SF.measurement_variance(np.array([0.04]), np.array([196]), 3.0)[0] == 0.12
    # the floor is not divided by the number of patches
    floored = SF.measurement_variance(np.array([0.04]), np.array([196 * 4]), 1.0, 0.5)
    assert floored[0] == 0.51


def test_scale_measurements_split_a_prediction_into_shape_and_scale():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1.0, 5.0, (3, 8, 10))
    pred = 0.8 * gt  # the right shape, 20% short
    scored = np.ones_like(gt, bool)
    mask = np.zeros_like(gt, bool)
    mask[0, :4], mask[1, :2] = True, True  # frame 2: nothing fed
    views = [
        {
            "sparse_depth": torch.from_numpy(np.where(m, g, 0.0))[None],
            "sparse_depth_mask": torch.from_numpy(m)[None],
        }
        for g, m in zip(gt, mask, strict=True)
    ]
    r = SD.scale_measurements(pred, pred, gt, scored, views)
    np.testing.assert_allclose(r["log_gm"], np.log(pred).mean((1, 2)))
    # the scale this shape should have is the GT's own mean log depth
    np.testing.assert_allclose(r["oracle_log"], np.log(gt).mean((1, 2)))
    np.testing.assert_allclose(r["oracle_log"] - r["log_gm"], -math.log(0.8))
    # a clean sensor on a right shape measures exactly that, with no spread
    np.testing.assert_allclose(r["z_log"][:2], r["oracle_log"][:2])
    np.testing.assert_allclose(r["z_var"][:2], 0.0, atol=1e-12)
    np.testing.assert_array_equal(r["z_n"], [40, 20, 0])
    assert np.isnan(r["z_log"][2]) and np.isnan(r["z_var"][2])


def _clips(n=12, S=60, bias=0.15, seed=0):
    """A model whose shape is right and whose scale is `bias` short once the
    depth stops (fed on 0-20 and 40-50), with noisy measurements."""
    rng = np.random.default_rng(seed)
    fed = np.zeros(S, bool)
    fed[0:20] = fed[40:50] = True
    clips = []
    for _ in range(n):
        oracle = 1.0 + np.cumsum(rng.normal(0, 0.02, S))  # the scene's scale moves
        m = oracle - np.where(fed, 0.0, bias) + rng.normal(0, 0.005, S)
        z = np.where(fed, oracle + rng.normal(0, 0.01, S), NAN)
        clips.append(
            {
                "m": m,
                "z": z,
                "z_var": np.where(fed, 0.01**2 * 4, NAN),
                "z_n": np.where(fed, 196.0 * 4, 0.0),
                "oracle": oracle,
            }
        )
    return clips, fed


def test_evaluate_scores_every_filter_and_tunes_on_other_clips():
    clips, fed = _clips()
    res = FE.evaluate(clips, fed, tune_clips=4)
    assert res["clips_reported"] == 8 and res["clips_tuned"] == 4
    assert set(res["filters"]) == {
        f"{m}/{k}" for m in ("absolute", "residual") for k in FE.GRIDS
    }
    assert 0.5 < res["r_check"]["ratio"] < 2.0  # R is the measurements' own variance
    model = res["model"]["after_first_fed"]
    for name, entry in res["filters"].items():
        assert np.isfinite(entry["after_first_fed"]), name
        assert entry["since_fed"]["gap"][0] == 0 and "1" in entry["on_return"]
    # with depth, every filter is on the measurement; the model was already right
    for kind in FE.GRIDS:
        assert res["filters"][f"residual/{kind}"]["since_fed"]["median"][0] < 0.02
    # a filter cannot know the scale the model loses when depth stops: the
    # correction it holds is the fed frames' (zero), so residual ~ the model
    assert abs(res["filters"]["residual/hold"]["after_first_fed"] - model) < 0.05
    cal = res["filters"]["residual/kalman"]["calibration"]
    assert cal["frames"] > 0 and 0.0 <= cal["coverage_90"] <= 1.0
    assert res["filters"]["residual/hold"]["calibration"] is None
    assert res["filters"]["residual/histogram_mode"]["calibration"] is None
    # a belief is also scored under the parameters that suit it as a belief
    tuned = res["filters"]["residual/kalman"]["crps_tuned"]
    assert tuned["calibration"]["crps_mean"] <= cal["crps_mean"] * 1.5
    assert set(tuned["params"]) == {"q", "r_scale", "r_floor"}
    assert "jump" in res["filters"]["absolute/histogram_median"]["params"]


def test_histogram_walk_spreads_by_q_below_a_bin_width():
    edges = np.linspace(-1, 1, 201)  # bins 0.01 wide
    centres = 0.5 * (edges[:-1] + edges[1:])
    z = np.full(41, NAN)
    z[0] = 0.0
    for q in (1e-6, 1e-5, 1e-3):
        probs = SF.histogram(z, np.full(41, 1e-4), q, edges, jump=0.0, outlier=0.0)
        var = (probs * centres**2).sum(1) - (probs * centres).sum(1) ** 2
        np.testing.assert_allclose((var[40] - var[0]) / 40, q, rtol=0.05)
