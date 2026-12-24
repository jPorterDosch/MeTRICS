"""HAMMER as a benchmark set with real sensor depth: the export script and the
sensor feed, on a synthetic tree (CPU, no model)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "datasets_preprocess"))

import export_hammer_bench as E  # noqa: E402
from eval import vda_benchmark as VB  # noqa: E402

H, W = 28, 42
GT_MM = 2000  # 2 m everywhere
SPEC = VB.BenchSpec(
    "hammer",
    "hammer/hammer_video.json",
    10.0,
    (0, H, 0, W),
    2,
    True,
    tae_json="hammer/hammer_video.json",
    tae_scenes=1000,
    tae_range=(0, 2),
)


def _sequence(hammer: Path, sensors: Path, seq: str, frames: int) -> None:
    pol = hammer / seq / "polarization"
    for sub in ("rgb", "_gt", "_pose"):
        (pol / sub).mkdir(parents=True)
    np.savetxt(
        pol / "intrinsics.txt", np.array([[40.0, 0, 21], [0, 40.0, 14], [0, 0, 1]])
    )
    for folder in E.SENSORS.values():
        (sensors / seq / "polarization" / folder).mkdir(parents=True)
    for i in range(frames):
        name = f"{i:06d}"
        cv2.imwrite(str(pol / "rgb" / f"{name}.png"), np.full((H, W, 3), 90, np.uint8))
        cv2.imwrite(str(pol / "_gt" / f"{name}.png"), np.full((H, W), GT_MM, np.uint16))
        pose = np.eye(4)
        pose[0, 3] = 0.01 * i
        np.savetxt(pol / "_pose" / f"{name}.txt", pose)
        # d435: 10% too far, nothing in the left half; l515: exact, one pixel
        # past the valid range; tof: nothing at all
        d435 = np.full((H, W), int(GT_MM * 1.1), np.uint16)
        d435[:, : W // 2] = 0
        l515 = np.full((H, W), GT_MM, np.uint16)
        l515[0, 0] = 20000
        maps = {
            "depth_d435": d435,
            "depth_l515": l515,
            "depth_tof": np.zeros((H, W), np.uint16),
        }
        for folder, depth in maps.items():
            cv2.imwrite(
                str(sensors / seq / "polarization" / folder / f"{name}.png"), depth
            )


@pytest.fixture
def bench(tmp_path, monkeypatch) -> Path:
    hammer, sensors, out = tmp_path / "hammer", tmp_path / "sensors", tmp_path / "bench"
    _sequence(hammer, sensors, "scene2_traj1_1", 5)  # two clips of 2, one frame over
    _sequence(hammer, sensors, "scene2_traj1_naked_1", 5)  # the twin: left out
    _sequence(hammer, sensors, "scene3_traj1_1", 1)  # shorter than a clip
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "--hammer_dir",
            str(hammer),
            "--sensors_dir",
            str(sensors),
            "--out",
            str(out),
            "--clip",
            "2",
        ],
    )
    E.main()
    return out


def test_export_cuts_whole_clips_and_leaves_twins_out(bench: Path) -> None:
    with open(bench / "hammer" / "hammer_video.json") as f:
        clips = json.load(f)["hammer"]
    assert [next(iter(c)) for c in clips] == ["scene2_traj1_1_w0", "scene2_traj1_1_w1"]
    assert all(len(next(iter(c.values()))) == 2 for c in clips)
    second = clips[1]["scene2_traj1_1_w1"]
    assert second[0]["image"] == "scene2_traj1_1/rgb/000002.png"
    assert second[0]["pose"][0][3] == pytest.approx(0.02)
    # the frame left over and the twin are not written
    assert not (bench / "hammer" / "scene2_traj1_1" / "rgb" / "000004.png").exists()
    assert not (bench / "hammer" / "scene2_traj1_naked_1").exists()
    with open(bench / "hammer" / "sensor_stats.json") as f:
        record = json.load(f)
    assert record["clips"] == 2 and record["sequences"] == 1
    assert record["left_out_shorter_than_a_clip"] == {"scene3_traj1_1": 1}
    assert record["frames_used"] == 4 and record["frames_in_object_sequences"] == 6


def test_sensor_statistics_against_the_ground_truth(bench: Path) -> None:
    with open(bench / "hammer" / "sensor_stats.json") as f:
        sensors = json.load(f)["sensors"]
    assert sensors["d435"]["coverage"] == pytest.approx(0.5)
    assert sensors["d435"]["bias"] == pytest.approx(np.log(1.1), abs=1e-6)
    assert sensors["d435"]["spread"] == pytest.approx(0.0, abs=1e-9)
    assert sensors["d435"]["beyond_0.1"] == pytest.approx(0.0)  # log 1.1 = 0.095
    assert sensors["l515"]["coverage"] == pytest.approx(1.0)
    assert sensors["l515"]["beyond_0.25"] == pytest.approx(1 / (H * W))
    assert sensors["tof"]["coverage"] == 0.0


@pytest.mark.parametrize("whole_frame", [False, True])
def test_sensor_depth_is_fed_as_recorded(bench: Path, whole_frame: bool) -> None:
    seq = VB.load_manifest(bench, SPEC, tae=whole_frame, tae_slice=False)[0]
    assert sorted(seq.frames[0].sensors) == ["d435", "l515", "tof"]
    gt = VB.gt_stack(seq, SPEC)
    views = VB.build_views(seq, SPEC, gt, 518, torch.device("cpu"))
    assert ("gt_box" in views[0]) == whole_frame

    VB.attach_sensor_depth(views, seq, SPEC, "d435")
    depth, mask = views[0]["sparse_depth"][0], views[0]["sparse_depth_mask"][0]
    assert depth.shape == views[0]["depthmap"].shape[-2:] and mask.dtype == torch.bool
    w = mask.shape[1]
    assert not mask[:, : w // 2 - 1].any() and mask[:, w // 2 + 1 :].all()
    # the sensor's value, not the GT's
    assert torch.allclose(depth[mask], torch.tensor(2.2))
    assert (depth[~mask] == 0).all()

    VB.attach_sensor_depth(views, seq, SPEC, "l515")
    mask = views[0]["sparse_depth_mask"][0]
    assert not mask[0, 0] and mask[-1, -1]  # 20 m is past the valid range
    VB.attach_sensor_depth(views, seq, SPEC, "tof")
    assert not views[0]["sparse_depth_mask"].any()


def test_unknown_sensor_is_refused(bench: Path) -> None:
    seq = VB.load_manifest(bench, SPEC)[0]
    views = VB.build_views(seq, SPEC, VB.gt_stack(seq, SPEC), 518, torch.device("cpu"))
    with pytest.raises(KeyError, match="kinect"):
        VB.attach_sensor_depth(views, seq, SPEC, "kinect")


def test_hammer_is_a_benchmark_set() -> None:
    spec = VB.SPECS["hammer"]
    assert spec.tae_json == spec.json and spec.max_len == 128
    assert os.path.basename(spec.json) == "hammer_video.json"


def test_sensor_map_is_thinned_to_one_patch_draw(bench: Path) -> None:
    import bench_eval

    seq = VB.load_manifest(bench, SPEC)[0]
    cpu = torch.device("cpu")

    def fed(tag: str) -> torch.Tensor:
        views = VB.build_views(seq, SPEC, VB.gt_stack(seq, SPEC), 518, cpu)
        VB.attach_sensor_depth(views, seq, SPEC, "l515")
        whole = [v["sparse_depth_mask"].clone() for v in views]
        bench_eval.thin_sensor_depth(views, 0.25, tag, 14, 0, cpu)
        masks = torch.stack([v["sparse_depth_mask"][0] for v in views])
        for v, before in zip(views, whole, strict=True):
            assert not (v["sparse_depth_mask"] & ~before).any()  # nothing added
            assert (v["sparse_depth"][~v["sparse_depth_mask"]] == 0).all()
            assert torch.allclose(
                v["sparse_depth"][v["sparse_depth_mask"]], torch.tensor(2.0)
            )
        return masks

    masks = fed("clip")
    assert float(masks.float().mean()) == pytest.approx(0.25, abs=0.02)
    # the same patches in every frame, and the same draw for a tag
    assert (masks[0] == masks[1]).all()
    assert (fed("clip") == masks).all() and not (fed("other") == masks).all()
