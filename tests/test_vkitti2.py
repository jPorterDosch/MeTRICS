"""Virtual KITTI 2 loader (streamvggt/datasets/vkitti2.py), on a small tree
written in CUT3R's preprocessed layout."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from streamvggt.datasets import DatasetConfig, DatasetName, Split, VirtualKITTI2_Multi
from streamvggt.datasets.vkitti2 import MAX_DEPTH

FRAMES, H, W = 8, 60, 160


def _tree(root: Path, frames: int = FRAMES) -> Path:
    """Two scenes, one variant, the stereo pair. Each frame: sky on top, a
    band 90 m away under it, the road 10 m away below; the camera 1 m further
    along x on every frame."""
    depth = np.full((H, W), 1000, dtype=np.uint16)  # centimetres
    depth[:20] = 65535
    depth[20:30] = 9000
    for scene in ("Scene01", "Scene02"):
        for camera in ("Camera_0", "Camera_1"):
            folder = root / scene / "clone" / camera
            folder.mkdir(parents=True)
            for t in range(frames):
                name = f"{t:05d}"
                cv2.imwrite(
                    str(folder / f"{name}_rgb.jpg"), np.full((H, W, 3), 90, np.uint8)
                )
                cv2.imwrite(str(folder / f"{name}_depth.png"), depth)
                pose = np.eye(4, dtype=np.float32)
                pose[0, 3] = t
                intrinsics = np.array(
                    [[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]], dtype=np.float32
                )
                np.savez(
                    folder / f"{name}_cam.npz",
                    camera_pose=pose,
                    camera_intrinsics=intrinsics,
                )
    return root


def _dataset(root: Path, num_views: int = 4, **kwargs):
    return DatasetConfig(
        root=root,
        dataset="vkitti2",
        num_views=num_views,
        stride_range=(1, 1),
        resolution=((64, 48),),
        seed=1,
        **kwargs,
    ).build()


def test_every_drive_of_the_tree_gives_clips(tmp_path):
    dataset = _dataset(_tree(tmp_path))
    assert isinstance(dataset, VirtualKITTI2_Multi)
    # 2 scenes x 2 cameras, and a 4-frame clip starts on 5 of the 8 frames
    assert len(dataset) == 4 * (FRAMES - 4 + 1)
    assert dataset.get_image_num() == 4 * FRAMES


def test_a_clip_is_consecutive_metric_frames_of_one_drive(tmp_path):
    dataset = _dataset(_tree(tmp_path))
    views = dataset[(7, 0, 4)]
    assert len(views) == 4
    assert len({view["label"] for view in views}) == 1
    steps = np.diff([view["camera_pose"][0, 3] for view in views])
    assert np.allclose(steps, 1.0)  # stride 1, a metre a frame
    for view in views:
        depth = np.asarray(view["depthmap"])
        assert depth.shape == (48, 64) and depth.dtype == np.float32
        assert np.allclose(depth[depth > 0], 10.0)  # centimetres to metres
        assert bool((depth > 0).any())


def test_sky_and_depth_past_the_cap_are_not_ground_truth(tmp_path):
    dataset = _dataset(_tree(tmp_path))
    view = dataset[(0, 0, 4)][0]
    depth, sky = np.asarray(view["depthmap"]), np.asarray(view["sky_mask"])
    assert float(depth.max()) <= MAX_DEPTH
    assert bool(sky.any()) and not bool((depth[sky] > 0).any())
    # the 90 m band: no depth, and not sky either
    assert bool(((depth <= 0) & ~sky).any())
    assert not bool(np.asarray(view["valid_mask"])[depth <= 0].any())


def test_drives_shorter_than_a_clip_are_left_out(tmp_path):
    _tree(tmp_path / "data")
    short = tmp_path / "data" / "Scene01" / "clone" / "Camera_1"
    for path in sorted(short.iterdir())[9:]:  # keep 3 frames (3 files each)
        path.unlink()
    assert len(_dataset(tmp_path / "data")) == 3 * (FRAMES - 4 + 1)


def test_there_is_no_test_split(tmp_path):
    with pytest.raises(ValueError, match="test partition"):
        _dataset(_tree(tmp_path), split=Split.TEST)
    assert DatasetName("vkitti2") is DatasetName.VKITTI2
