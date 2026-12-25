"""eval.scale_filters, scale_drift.scale_measurements and scale_filters_eval."""

import math
import os
import sys

import numpy as np
import pytest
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
    R = SF.measurement_variance(np.array([0.04, 0.04]), np.array([4, 0]))
    np.testing.assert_allclose(R, [0.01, 0.04])  # 4 patches; never under one sample
    assert SF.measurement_variance(np.array([0.04]), np.array([1]), 3.0)[0] == 0.12
    # the floor is not divided by the number of patches
    floored = SF.measurement_variance(np.array([0.04]), np.array([4]), 1.0, 0.5)
    assert floored[0] == 0.51


def test_occupied_patches_count_a_patch_draw_and_isolated_points_alike():
    fed = np.zeros((42, 58), bool)  # 3 x 4 whole patches and a 2-pixel edge
    assert SF.occupied_patches(fed) == 0
    fed[14:28, 0:28] = True  # two whole patches: pixels / 196
    assert SF.occupied_patches(fed) == fed.sum() / 196 == 2
    points = np.zeros_like(fed)
    points[0, 0] = points[13, 13] = True  # two points of one patch: one sample
    points[0, 14] = points[41, 57] = True  # two more patches, one at the edge
    assert SF.occupied_patches(points) == 3
    # the last column of one row is not the first patch of the next row
    wrap = np.zeros_like(fed)
    wrap[0, 57] = wrap[14, 0] = True
    assert SF.occupied_patches(wrap) == 2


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
    # 8 x 10 pixels are inside one model patch
    np.testing.assert_array_equal(r["z_patches"], [1, 1, 0])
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
                "z_samples": np.where(fed, 4.0, 0.0),
                "oracle": oracle,
                "sigma": np.full(S, NAN),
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


# --- chunk 4b: the model's own belief, and the sigma intervention ---
def test_model_belief_is_scored_like_a_filter_belief():
    clips, fed = _clips()
    assert FE.evaluate(clips, fed, tune_clips=4)["model_belief"] is None  # no sigma
    # a sigma that is the model's real error: small with depth, `bias` without
    for c in clips:
        c["sigma"] = np.where(fed, 0.005, 0.15)
    honest = FE.model_belief(clips, fed)
    cal = honest["calibration"]
    assert cal["frames"] == 12 * 60 and 0.5 < cal["coverage_90"] <= 1.0
    since = honest["sigma_since_fed"]
    assert since["median"][since["gap"].index(0)] == 0.005
    assert since["median"][since["gap"].index(5)] == 0.15
    # one sigma for every frame, sure of itself where the model is 0.15 off
    for c in clips:
        c["sigma"] = np.full(60, 0.005)
    blind = FE.model_belief(clips, fed)["calibration"]
    assert blind["coverage_90"] < cal["coverage_90"]
    assert blind["crps_mean"] > cal["crps_mean"]
    # depth that starts late: a filter has no belief before its first
    # measurement, so the model's is not scored there either
    for c in clips:
        c["z"][:5] = NAN
    late = FE.model_belief(clips, fed)["calibration"]
    assert late["frames"] == 12 * 55
    kalman = FE.calibration("kalman", "absolute", {"q": 1e-4}, clips)
    assert kalman["frames"] == late["frames"]


# --- chunk 5b: a histogram readout scored as a histogram ---
def test_histograms_of_a_run_come_back_as_written(tmp_path):
    rng = np.random.default_rng(0)

    def probs(S, K):
        p = rng.random((S, K))
        return p / p.sum(1, keepdims=True)

    beliefs = {
        "hist (dropout @20)": {
            "centers": np.linspace(-4.0, 4.0, 16),
            "clips": {"scene0/a": probs(5, 16), "scene1/b": probs(5, 16)},
        },
        "other": {"centers": np.linspace(-4.0, 4.0, 8), "clips": {"s": probs(5, 8)}},
    }
    SD.write_histograms(tmp_path / "readout_hist.npz", beliefs)
    back = SD.read_histograms(tmp_path / "readout_hist.npz")
    assert list(back) == list(beliefs)
    for label, entry in beliefs.items():
        np.testing.assert_array_equal(back[label]["centers"], entry["centers"])
        assert list(back[label]["clips"]) == list(entry["clips"])
        for name, p in entry["clips"].items():
            np.testing.assert_allclose(back[label]["clips"][name], p, atol=1e-7)
    assert SD.read_histograms(tmp_path / "none.npz") == {}


def test_model_histogram_is_scored_as_a_histogram_and_as_its_gaussian():
    rng = np.random.default_rng(0)
    S, K = 40, 257
    centers = np.linspace(-4.0, 4.0, K)
    fed = np.zeros(S, bool)
    fed[:10] = True
    clips = []
    for n in range(8):
        m = 1.0 + 0.01 * rng.normal(size=S)
        # without depth the scale is one of two, 0.2 either side of the mean,
        # and the histogram says so: a peak on each
        side = np.where(fed, 0.0, 0.2)
        oracle = m + side * rng.choice([-1.0, 1.0], S) + rng.normal(0, 0.02, S)
        peaks = sum(
            np.exp(-0.5 * ((centers[None] - (m + sign * side)[:, None]) / 0.04) ** 2)
            for sign in (-1.0, 1.0)
        )
        probs = peaks / peaks.sum(1, keepdims=True)
        mean = probs @ centers
        var = (probs * (centers[None] - mean[:, None]) ** 2).sum(1)
        clips.append(
            {
                "m": m,
                "z": oracle,  # measured on every frame
                "oracle": oracle,
                "sigma": np.sqrt(var + (centers[1] - centers[0]) ** 2 / 6),
                "probs": probs,
                "centers": centers,
            }
        )
    belief = FE.model_belief(clips, fed)
    assert belief["kind"] == "histogram"
    hist, gauss = belief["calibration"], belief["calibration_gaussian"]
    assert hist["frames"] == gauss["frames"] == 8 * S
    assert hist["nll_infinite"] == 0.0
    # two peaks are a better belief than the Gaussian with their mean and sigma
    assert hist["crps_mean"] < gauss["crps_mean"]
    assert 0.8 < hist["coverage_90"] <= 1.0
    readouts = belief["readouts"]
    assert set(readouts) == {"mean", "median", "mode"}
    # the mean sits between the two scales: 0.2 off on the frames without depth
    assert readouts["mean"]["after_first_fed"] == pytest.approx(0.2, abs=0.03)
    gap = readouts["mode"]["since_fed"]["gap"]
    assert readouts["mode"]["since_fed"]["median"][gap.index(0)] < 0.05
    # the bins are read around the output's scale m_t: a histogram whose own
    # mean is half a unit off scores the same
    for c in clips:
        c["probs"] = np.roll(c["probs"], 16, axis=1)
    moved = FE.model_belief(clips, fed)
    assert moved["calibration"]["crps_mean"] == pytest.approx(hist["crps_mean"])
    assert moved["readouts"]["mean"]["after_first_fed"] == pytest.approx(
        readouts["mean"]["after_first_fed"]
    )
    # a Gaussian readout has no bins: its own Gaussian is its belief
    for c in clips:
        c["probs"] = None
    plain = FE.model_belief(clips, fed)
    assert plain["kind"] == "gaussian" and "readouts" not in plain
    assert plain["calibration"] == plain["calibration_gaussian"]
    # all the mass in one bin: the Gaussian beside it is as wide as the bin is
    # scored (width / sqrt(12)), not as the readout's own sigma (1.4 of it)
    width = centers[1] - centers[0]
    for c in clips:
        c["probs"] = np.zeros((S, K))
        c["probs"][:, 160] = 1.0
        c["sigma"] = np.full(S, width / math.sqrt(6))
        c["oracle"] = c["m"] + width / 4
    one = FE.model_belief(clips, fed)
    expected = 0.5 * math.log(2 * math.pi * width**2 / 12) + 0.5 * (0.25**2 * 12)
    assert one["calibration_gaussian"]["nll_median"] == pytest.approx(expected)
    assert one["calibration"]["nll_median"] == pytest.approx(math.log(width))


def _probe(gain_of, deltas=(-1.0, 0.0, 1.0), clips=("a", "b", "c"), prior=1.0):
    """sigma_probe.csv rows of a model whose gain at `delta` is gain_of(delta),
    its measurements at other distances from the prior on every frame."""
    rows, held = [], {}
    for n, name in enumerate(clips):
        z = (
            prior
            + np.array([0.3, -0.2, 0.0, 0.1, 0.05, 0.4])[np.arange(12) % 6]
            + 0.01 * n
        )
        z[7] = prior  # a measurement that agrees with the model
        for frame in (5, 7, 9):
            for delta in deltas:
                for fed in (0, 1):
                    readout = prior + fed * gain_of(delta) * (z[frame] - prior)
                    rows.append(
                        {
                            "clip": name,
                            "frame": frame,
                            "delta": delta,
                            "fed": float(fed),
                            "readout_log": readout,
                            "carried_log": prior,
                            "carried_log_sigma": math.log(0.02),
                            "probed_log_sigma": math.log(0.02) + delta,
                        }
                    )
        held[name] = {
            "z": z,
            "z_var": np.full(12, 0.02**2 * 4),
            "z_samples": np.full(12, 4.0),
        }
    return rows, held


def test_sigma_gain_recovers_the_gain_and_whether_it_follows_sigma():
    # a Kalman filter: K = P / (P + R), P the carried variance times e^(2 delta)
    R = 0.02**2

    def kalman(delta):
        P = 0.02**2 * math.exp(2 * delta)
        return P / (P + R)

    out = FE.sigma_gain(*_probe(kalman), draws=50)
    assert out["deltas"] == [-1.0, 0.0, 1.0] and out["clips"] == 3
    got = [g["gain"] for g in out["gain"]]
    np.testing.assert_allclose(got, [kalman(d) for d in out["deltas"]], rtol=1e-9)
    np.testing.assert_allclose(got, out["kalman_gain"], rtol=1e-9)
    assert abs(got[1] - 0.5) < 1e-9 and out["rising"] == 1.0
    # the frame whose measurement agrees with the model is counted, and weighs nothing
    assert out["gain"][0]["frames"] == 9
    assert out["gain"][0]["ci_low"] <= got[0] <= out["gain"][0]["ci_high"]
    # the reference is the TUNED filter: a wider R and a walk change its gain
    tuned = {"q": 1e-4, "r_scale": 2.0, "r_floor": 1e-3}
    ref = FE.sigma_gain(*_probe(kalman), tuned, draws=10)
    P0 = 0.02**2 + 1e-4
    assert ref["kalman_gain"][1] == pytest.approx(P0 / (P0 + 2.0 * R + 1e-3))
    assert [g["gain"] for g in ref["gain"]] == got and ref["kalman_params"] == tuned
    # frames of unequal R: the reference is pooled as the model's gain is,
    # by what each measurement asked for
    rows, held = _probe(kalman, clips=("a",))
    held["a"]["z_samples"][5] = 1.0  # frame 5: a quarter of the patches, R x 4
    mixed = FE.sigma_gain(rows, held, draws=10)
    asked = (held["a"]["z"][[5, 7, 9]] - 1.0) ** 2
    P = 0.02**2
    gains = np.array([P / (P + 4 * R), P / (P + R), P / (P + R)])
    assert mixed["kalman_gain"][1] == pytest.approx((gains * asked).sum() / asked.sum())
    # a model that reports a sigma and does not use it: the same gain at every delta
    flat = FE.sigma_gain(*_probe(lambda delta: 0.4), draws=50)
    np.testing.assert_allclose([g["gain"] for g in flat["gain"]], 0.4)
    assert flat["rising"] == 0.0


def test_sigma_gain_needs_a_measurement_that_asks_for_a_move():
    rows, held = _probe(lambda d: 0.5, clips=("a",))
    for c in held.values():
        c["z"][:] = 1.0  # every measurement on the prior: no slope to fit
    assert FE.sigma_gain(rows, held, draws=10) is None


def test_grid_search_over_workers_chooses_what_one_process_does(monkeypatch):
    import multiprocessing

    clips, fed = _clips(n=4, S=40)
    grid = [
        {"q": q, "r_scale": 1.0, "r_floor": f}
        for q in (1e-5, 1e-3)
        for f in (0.0, 1e-3)
    ]
    monkeypatch.setitem(FE.GRIDS, "kalman", grid)
    alone = (
        FE.tune("kalman", "absolute", clips, fed),
        FE.tune_crps("kalman", "residual", clips),
    )
    with multiprocessing.get_context("fork").Pool(2) as pool:
        monkeypatch.setattr(FE, "POOL", pool)
        shared = (
            FE.tune("kalman", "absolute", clips, fed),
            FE.tune_crps("kalman", "residual", clips),
        )
    assert shared == alone
    assert FE._least([math.nan, 2.0, 1.0, 1.0]) == 2
