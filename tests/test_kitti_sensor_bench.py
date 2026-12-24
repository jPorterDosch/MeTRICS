"""The KITTI depth-completion drives as a benchmark set with the LiDAR scan as
the feed: the export script on a synthetic raw tree (CPU, no model)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "datasets_preprocess"))

import export_kitti_sensor_bench as E  # noqa: E402
from eval import vda_benchmark as VB  # noqa: E402

H, W = 30, 41  # an odd width, as the 2011_10_03 drives have
DATE = "2011_09_26"
LONG, SHORT = f"{DATE}_drive_0001_sync", f"{DATE}_drive_0002_sync"


def _matrix(values) -> str:
    return " ".join(f"{v:.6e}" for v in np.asarray(values, float).ravel())


def _drive(raw: Path, velodyne: Path, drive: str, frames: int) -> None:
    date = raw / "kitti" / DATE
    date.mkdir(parents=True, exist_ok=True)
    P = np.array([[40.0, 0, 20.0, 0], [0, 40.0, 15.0, 0], [0, 0, 1, 0]])
    (date / "calib_cam_to_cam.txt").write_text(
        f"P_rect_02: {_matrix(P)}\nR_rect_00: {_matrix(np.eye(3))}\n"
    )
    for name in ("calib_velo_to_cam.txt", "calib_imu_to_velo.txt"):
        (date / name).write_text(
            f"R: {_matrix(np.eye(3))}\nT: {_matrix(np.zeros(3))}\n"
        )
    folders = {
        "rgb": date / drive / "image_02" / "data",
        "oxts": date / drive / "oxts" / "data",
        "gt": raw / "kitti" / "val" / drive / "proj_depth" / "groundtruth" / "image_02",
        "scan": velodyne / "val" / drive / "proj_depth" / "velodyne_raw" / "image_02",
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    for i in range(frames):
        name = f"{i + 5:010d}"  # the annotated frames start at 5
        cv2.imwrite(
            str(folders["rgb"] / f"{name}.png"), np.full((H, W, 3), 90, np.uint8)
        )
        gt = np.zeros((H, W), np.uint16)
        gt[H // 3 :] = 10 * 256  # 10 m, nothing in the upper third
        cv2.imwrite(str(folders["gt"] / f"{name}.png"), gt)
        scan = np.zeros((H, W), np.uint16)
        scan[H // 3 :: 2, ::4] = 10 * 256  # scan lines
        scan[0, 0] = 5 * 256  # a return where the GT has none
        cv2.imwrite(str(folders["scan"] / f"{name}.png"), scan)
        # lat lon alt roll pitch yaw: north by 1e-5 degrees (1.1 m) a frame
        packet = np.zeros(30)
        packet[:3] = 49.0 + 1e-5 * i, 8.4, 110.0
        np.savetxt(folders["oxts"] / f"{name}.txt", packet[None])


@pytest.fixture
def bench(tmp_path, monkeypatch) -> Path:
    raw, velodyne, out = tmp_path / "raw", tmp_path / "velodyne", tmp_path / "bench"
    _drive(raw, velodyne, LONG, 5)  # two clips of 2, one frame over
    _drive(raw, velodyne, SHORT, 1)  # shorter than a clip
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "--raw",
            str(raw),
            "--velodyne",
            str(velodyne),
            "--out",
            str(out),
            "--clip",
            "2",
        ],
    )
    E.main()
    return out


def test_export_cuts_whole_clips_with_poses_from_the_clip_start(bench: Path) -> None:
    with open(bench / "kitti_sensor" / "kitti_sensor_video.json") as f:
        clips = json.load(f)["kitti_sensor"]
    assert [next(iter(c)) for c in clips] == [f"{LONG}_w0", f"{LONG}_w1"]
    second = clips[1][f"{LONG}_w1"]
    assert second[0]["image"] == f"{LONG}/rgb/0000000007.png"
    assert second[0]["sensors"] == {"velodyne": f"{LONG}/velodyne/0000000007.png"}
    # each clip starts at the origin and moves about 1.1 m a frame
    for clip in (clips[0][f"{LONG}_w0"], second):
        first, last = (np.array(fr["pose"])[:3, 3] for fr in clip)
        assert np.allclose(first, 0.0)
        assert np.linalg.norm(last) == pytest.approx(1.11, abs=0.02)
    with open(bench / "kitti_sensor" / "sensor_stats.json") as f:
        record = json.load(f)
    assert record["clips"] == 2 and record["drives"] == 1
    assert record["left_out_shorter_than_a_clip"] == {SHORT: 1}
    scan = record["sensors"]["velodyne"]
    assert scan["coverage"] == pytest.approx(
        11 / 41 * 0.5
    )  # every 4th column, every 2nd row
    assert scan["bias"] == pytest.approx(0.0) and scan["beyond_0.1"] == 0.0


def test_scan_is_fed_on_the_whole_frame(bench: Path) -> None:
    spec = VB.SPECS["kitti_sensor"]
    seq = VB.load_manifest(bench, spec, tae=True, tae_slice=False)[0]
    assert len(seq) == 2
    gt = VB.gt_stack(seq, spec)
    assert gt.shape == (2, H, W)  # the crop keeps every row and column
    views = VB.build_views(seq, spec, gt, 518, torch.device("cpu"))
    VB.attach_sensor_depth(views, seq, spec, "velodyne")
    depth, mask = views[0]["sparse_depth"][0], views[0]["sparse_depth_mask"][0]
    assert 0.05 < float(mask.float().mean()) < 0.2
    assert set(depth[mask].unique().tolist()) == {5.0, 10.0}
    # the lone 5 m return is at the top-left; the scan lines are below a third
    lines = (depth == 10.0).any(1).nonzero().flatten()
    assert depth[0, 0] == 5.0 and lines[0] >= mask.shape[0] // 3 - 1
