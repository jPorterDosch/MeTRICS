"""VOID as benchmark sets with its odometry points as the feed: the export
script on a synthetic archive (CPU, no model)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "datasets_preprocess"))

import export_void_bench as E  # noqa: E402
from eval import vda_benchmark as VB  # noqa: E402

H, W = 480, 640
RELEASE = "void_1500"
POINTS = [(100, 200), (300, 500), (10, 10)]  # the last one where the GT has none


def _png(image) -> bytes:
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def _sequence(archive, seq: str, frames: int, listed: list[str] | None) -> None:
    root = f"void_release/{RELEASE}/data/{seq}"
    K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]])
    archive.writestr(f"{root}/K.txt", "\n".join(" ".join(map(str, r)) for r in K))
    gt = np.full((H, W), 2 * 256, np.uint16)  # 2 m
    gt[:20] = 0
    for i in range(frames):
        time = f"{1552000000 + i / 30:.4f}"
        points = np.zeros((H, W), np.uint16)
        for row, col in POINTS:
            points[row, col] = 2 * 256
        points[POINTS[1]] = 3 * 256  # one point half again too far
        pose = np.hstack([np.eye(3), [[0.01 * i], [0.0], [0.0]]])
        archive.writestr(
            f"{root}/image/{time}.png", _png(np.full((H, W, 3), i, np.uint8))
        )
        archive.writestr(f"{root}/ground_truth/{time}.png", _png(gt))
        archive.writestr(f"{root}/sparse_depth/{time}.png", _png(points))
        archive.writestr(
            f"{root}/absolute_pose/{time}.txt",
            "\n".join(" ".join(map(str, r)) for r in pose),
        )
        if listed is not None:
            listed.append(f"{RELEASE}/data/{seq}/image/{time}.png")


@pytest.fixture
def bench(tmp_path, monkeypatch) -> Path:
    path, out = tmp_path / "void_release.zip", tmp_path / "bench"
    listed: list[str] = []
    with zipfile.ZipFile(path, "w") as archive:
        _sequence(archive, "long0", 10, None)  # a clip of 3 at stride 3
        _sequence(archive, "short0", 5, None)  # two frames at stride 3
        _sequence(archive, "test0", 4, listed)
        # the release lists its test frames shuffled
        archive.writestr(
            f"void_release/{RELEASE}/test_image.txt", "\n".join(reversed(listed))
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "--archive",
            str(path),
            "--out",
            str(out),
            "--points",
            "1500",
            "--clip",
            "3",
            "--stride",
            "3",
        ],
    )
    E.main()
    return out


def test_clips_come_from_training_sequences_at_the_stride(bench: Path) -> None:
    with open(bench / RELEASE / f"{RELEASE}_video.json") as f:
        clips = json.load(f)[RELEASE]
    assert [next(iter(c)) for c in clips] == ["long0"]
    frames = clips[0]["long0"]
    assert [fr["image"] for fr in frames] == [
        f"long0/rgb/{i:06d}.png" for i in range(3)
    ]
    assert frames[1]["sensors"] == {"points": "long0/points/000001.png"}
    # frames 0, 3 and 6 of the sequence: the image value and the pose say so
    for i, fr in enumerate(frames):
        image = cv2.imread(str(bench / RELEASE / fr["image"]))
        assert image[0, 0, 0] == 3 * i
        assert np.array(fr["pose"])[0, 3] == pytest.approx(0.03 * i)
        assert np.array(fr["pose"]).shape == (4, 4)


def test_test_split_is_whole_sequences_in_time_order(bench: Path) -> None:
    with open(bench / RELEASE / f"{RELEASE}_test.json") as f:
        test = json.load(f)[RELEASE]
    assert [next(iter(s)) for s in test] == ["test0"]
    frames = test[0]["test0"]
    assert len(frames) == 4
    assert [np.array(fr["pose"])[0, 3] for fr in frames] == pytest.approx(
        [0.0, 0.01, 0.02, 0.03]
    )


def test_statistics_of_the_points(bench: Path) -> None:
    with open(bench / RELEASE / "sensor_stats.json") as f:
        record = json.load(f)
    assert record["left_out_shorter_than_a_clip"] == {"short0": 5}
    assert record["clips"]["sequences"] == 1 and record["clips"]["frames"] == 3
    assert record["test"]["sequences"] == 1 and record["test"]["frames"] == 4
    points = record["clips"]["points"]
    assert points["points"] == 3.0
    assert points["on_gt"] == pytest.approx(2 / 3)
    # of the two points on the GT, one reads 3 m for 2 m
    assert points["beyond_0.25"] == pytest.approx(0.5)
    assert points["seconds_between_frames"] == pytest.approx(0.1, abs=1e-3)


def test_shrinking_keeps_the_measurement_nearest_each_pixel_centre() -> None:
    # 10 x 10 onto 2 x 2: grid pixel (0, 0) covers rows and columns 0-4, and
    # the resize reads its centre, source pixel (2, 2)
    depth = np.zeros((10, 10), np.float32)
    depth[0, 0], depth[2, 2] = 4.0, 7.0  # the centre is measured: it stays
    depth[0, 9], depth[1, 6] = 5.0, 6.0  # the centre (2, 7) is not: the nearer
    depth[9, 5] = 9.0  # alone in its grid pixel
    grid = VB.sensor_to_grid(depth, depth > 0, 2, 2)
    assert grid.tolist() == [[7.0, 6.0], [0.0, 9.0]]
    # a dense map: what the nearest-exact resize of the GT gives
    dense = np.arange(1, 37, dtype=np.float32).reshape(6, 6)
    expected = cv2.resize(dense, (2, 2), interpolation=cv2.INTER_NEAREST_EXACT)
    assert np.array_equal(VB.sensor_to_grid(dense, dense > 0, 2, 2), expected)
    dense = np.arange(1, 480 * 640 + 1, dtype=np.float32).reshape(480, 640)
    expected = cv2.resize(dense, (518, 392), interpolation=cv2.INTER_NEAREST_EXACT)
    assert np.array_equal(VB.sensor_to_grid(dense, dense > 0, 392, 518), expected)


def test_points_are_fed_and_both_sets_load(bench: Path) -> None:
    spec = VB.SPECS[RELEASE]
    seq = VB.load_manifest(bench, spec, tae=True, tae_slice=False)[0]
    assert len(seq) == 3
    gt = VB.gt_stack(seq, spec)
    assert gt.shape == (3, H, W)
    views = VB.build_views(seq, spec, gt, 518, torch.device("cpu"))
    VB.attach_sensor_depth(views, seq, spec, "points")
    depth, mask = views[0]["sparse_depth"][0], views[0]["sparse_depth_mask"][0]
    # the frame shrinks to 518 wide and every point is still fed, each on
    # one pixel, where the GT has none too
    assert depth.shape[1] == 518 and int(mask.sum()) == len(POINTS)
    assert sorted(depth[mask].tolist()) == [2.0, 2.0, 3.0]
    row, col = POINTS[0]
    assert mask[int((row + 0.5) * depth.shape[0] / H), int((col + 0.5) * 518 / W)]

    test = VB.load_manifest(bench, VB.SPECS[f"{RELEASE}_test"])
    assert len(test) == 1 and len(test[0]) == 4


def test_completion_row_is_mae_and_rmse_in_millimetres() -> None:
    from eval import protocols as P

    gt = np.full((3, 4, 4), 2.0, np.float32)
    gt[0, 0, 0] = 0.1  # nearer than the range: not scored
    gt[0, 0, 1] = 9.0  # farther than the range: not scored
    gt[2] = 0.0  # a frame with no GT: dropped
    pred = gt.copy()
    pred[0] = 2.1  # 100 mm off on the 14 scored pixels
    pred[1, 0, :2] = 2.4, 1.6  # two pixels 400 mm off, fourteen exact
    out = P.completion_metrics(pred, gt, 0.2, 5.0)
    assert out["frames"] == 2.0
    assert out["mae_mm"] == pytest.approx((100.0 + 2 * 400.0 / 16) / 2, rel=1e-4)
    assert out["rmse_mm"] == pytest.approx(
        (100.0 + (2 * 400.0**2 / 16) ** 0.5) / 2, rel=1e-4
    )
    empty = P.completion_metrics(pred[2:], gt[2:], 0.2, 5.0)
    assert empty["frames"] == 0.0 and np.isnan(empty["mae_mm"])


def test_completion_is_pooled_over_frames_not_sequences() -> None:
    import bench_eval as BE
    from eval import protocols as P

    def row(mae: float, frames: float) -> dict:
        blank = {p: P.EMPTY.as_dict() for p in BE.PROTOCOLS}
        scored = {"mae_mm": mae, "rmse_mm": 2 * mae, "frames": frames}
        none = {"mae_mm": float("nan"), "rmse_mm": float("nan"), "frames": 0.0}
        completion = {"published": scored, "sparse_aligned": scored, "metric": none}
        return {
            "dataset": "void_1500_test",
            "mode": "stream",
            "density": 1.0,
            "realized_density": 0.002,
            "completion": completion,
            **blank,
        }

    out = BE.aggregate([row(10.0, 30), row(50.0, 10)], [])
    base = "void_1500_test/stream/d100"
    for proto in ("published", "sparse_aligned"):
        assert out[f"{base}/completion_{proto}_mae_mm"] == pytest.approx(20.0)
        assert out[f"{base}/completion_{proto}_rmse_mm"] == pytest.approx(40.0)
        assert out[f"{base}/completion_{proto}_frames"] == 40.0
    # a model with no metric scale (a disparity baseline) has no metric row
    assert np.isnan(out[f"{base}/completion_metric_mae_mm"])
    assert out[f"{base}/completion_metric_frames"] == 0.0


def test_completion_scores_only_the_pixels_a_protocol_scores() -> None:
    from eval import protocols as P

    gt = np.full((2, 4, 4), 2.0, np.float32)
    pred = gt.copy()
    pred[0, 0, 0] = 2.8  # the one wrong pixel
    scored = np.ones_like(gt, dtype=bool)
    scored[0, 0, 0] = False  # ...is one the protocol holds out
    scored[1] = False  # and frame 1 could not be aligned
    out = P.completion_metrics(pred, gt, 0.2, 5.0, scored=scored)
    assert out == {"mae_mm": 0.0, "rmse_mm": 0.0, "frames": 1.0}
    assert P.completion_metrics(pred, gt, 0.2, 5.0)["mae_mm"] == pytest.approx(25.0)


def test_benchmark_feeds_the_sensor_when_asked(bench: Path) -> None:
    import bench_eval as BE

    spec = VB.SPECS[f"{RELEASE}_test"]
    assert spec.min_depth == 0.2 and VB.SPECS["scannet"].min_depth == 1e-3
    seq = VB.load_manifest(bench, spec)[0]
    device = torch.device("cpu")
    views = VB.build_views(seq, spec, VB.gt_stack(seq, spec), 518, device)
    cfg = BE.BenchmarkCfg(sensor="points", densities=(1.0,), clouds_per_dataset=0)
    cfg.validate()
    realized = BE.feed_depth(cfg, views, seq, spec, 1.0, "t", device)
    mask = views[0]["sparse_depth_mask"][0]
    assert int(mask.sum()) == len(POINTS)
    assert realized == pytest.approx(len(POINTS) / mask.numel())
    # without a sensor: the draw from the GT, as before
    drawn = BE.feed_depth(BE.BenchmarkCfg(), views, seq, spec, 0.05, "t", device)
    assert 0.03 < drawn < 0.06
    # below density 1 the sensor's map is thinned to the patch draw
    thinned = BE.feed_depth(cfg, views, seq, spec, 0.05, "t", device)
    assert thinned <= realized
