#!/usr/bin/env python3
"""
The KITTI depth-completion validation drives as a benchmark set for
src/scale_drift.py, with the depth the LiDAR measured as the feed.

For every frame of the 13 validation drives it takes

    <raw>/kitti/<date>/<drive>/image_02/data/X.png                  the RGB
    <raw>/kitti/val/<drive>/proj_depth/groundtruth/image_02/X.png   the GT
    <velodyne>/val/<drive>/proj_depth/velodyne_raw/image_02/X.png   the sensor

(the raw drives, data_depth_annotated, and download_kitti_velodyne.py) and
writes the layout eval/vda_benchmark.py reads (SPECS["kitti_sensor"]):

    <out>/kitti_sensor/<drive>/{rgb,gt,velodyne}/X.png
    <out>/kitti_sensor/kitti_sensor_video.json   the clips, with K and pose per frame
    <out>/kitti_sensor/sensor_stats.json         the sensor against the GT; what was left out

All three are copied as they are, so they share one pixel grid (the frames of
the benchmark's own `kitti` set have an odd last row or column cut off the
RGB only). Depths are uint16, metres = value / 256.

What the two depths are. The sensor map is one LiDAR scan projected into the
frame, about 4% of the pixels. The GT is the benchmark's: 11 scans
accumulated and checked against stereo, about 24% of the pixels where the
scan reaches (nothing in the upper third). Both come from the same LiDAR, so
this set tests a real sensor's sampling pattern and occlusion errors against
a cleaned reference, not one sensor against an independent one.

Which frames. Clips must all have the same length for scale_drift, so each
drive is cut into consecutive windows of --clip frames from its start
(default 128, as HAMMER) and what is left over is dropped. At 128 that is 22
clips from 8 drives; the other 5 drives (67 to 90 frames) give none, and two
drives give 12 of the 22. sensor_stats.json lists both.

Poses are the oxts poses of benchmark_cameras.py, moved so that a clip's
first camera is at the origin: the Mercator coordinates are 6e5 m, where
float32 resolves 6 cm.

Usage:
    python export_kitti_sensor_bench.py --out <benchmark root>
"""

import argparse
import json
import os
import os.path as osp
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from benchmark_cameras import kitti_cam2_calibration, kitti_cam2_poses  # noqa: E402
from export_hammer_bench import frame_stats  # noqa: E402

DEPTH_FACTOR = 256.0
NAME = "kitti_sensor"


def read_depth(path):
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f"unreadable or non-uint16 depth {path}")
    return depth


def export_drive(drive, raw, velodyne, out_dir, clip):
    """Write the frames of every whole clip of `drive`; return (clips, stats,
    frames in the drive)."""
    date = drive[:10]
    gt_dir = raw / "kitti" / "val" / drive / "proj_depth" / "groundtruth" / "image_02"
    names = sorted(p.stem for p in gt_dir.glob("*.png"))
    used = names[: len(names) // clip * clip]
    if not used:
        return [], None, len(names)
    K, T_cam2_imu = kitti_cam2_calibration(raw / "kitti" / date)
    poses = kitti_cam2_poses(raw / "kitti" / date / drive, used, T_cam2_imu)

    frames, rows = [], []
    for name in used:
        sources = {
            "rgb": raw / "kitti" / date / drive / "image_02" / "data" / f"{name}.png",
            "gt": gt_dir / f"{name}.png",
            "velodyne": velodyne
            / "val"
            / drive
            / "proj_depth"
            / "velodyne_raw"
            / "image_02"
            / f"{name}.png",
        }
        for kind, src in sources.items():
            if not src.is_file():
                raise FileNotFoundError(f"{drive}: missing {kind} frame {src}")
        gt, scan = read_depth(sources["gt"]), read_depth(sources["velodyne"])
        rgb = cv2.imread(str(sources["rgb"]))
        if rgb is None or not (rgb.shape[:2] == gt.shape == scan.shape):
            raise ValueError(
                f"{drive}/{name}: RGB, GT and sensor are not one grid: "
                f"{None if rgb is None else rgb.shape[:2]}, {gt.shape}, {scan.shape}"
            )
        rows.append(frame_stats(scan, gt))
        for kind, src in sources.items():
            dst = out_dir / drive / kind / f"{name}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        frames.append(
            {
                "image": f"{drive}/rgb/{name}.png",
                "gt_depth": f"{drive}/gt/{name}.png",
                "factor": DEPTH_FACTOR,
                "K": K.tolist(),
                "sensors": {"velodyne": f"{drive}/velodyne/{name}.png"},
            }
        )
    clips = []
    for k in range(len(frames) // clip):
        window = [dict(fr) for fr in frames[k * clip : (k + 1) * clip]]
        origin = poses[k * clip][:3, 3].copy()
        for fr, pose in zip(window, poses[k * clip : (k + 1) * clip], strict=True):
            pose = pose.copy()
            pose[:3, 3] -= origin
            fr["pose"] = pose.tolist()
        clips.append({f"{drive}_w{k}": window})
    stats = {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}
    return clips, stats, len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/raw"),
        help="holds kitti/<date>/<drive> and kitti/val/<drive>",
    )
    parser.add_argument(
        "--velodyne",
        type=Path,
        default=Path(
            "/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/raw/kitti_velodyne_raw"
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="benchmark root")
    parser.add_argument("--clip", type=int, default=128, help="frames per clip")
    args = parser.parse_args()
    if args.clip < 2:
        raise ValueError(f"--clip must be at least 2, got {args.clip}")

    drives = sorted(os.listdir(args.raw / "kitti" / "val"))
    if not drives:
        raise FileNotFoundError(f"no drives in {args.raw / 'kitti' / 'val'}")
    out_dir = args.out / NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, stats, left_out, lengths = [], {}, {}, {}
    for drive in tqdm(drives, desc="KITTI"):
        clips, drive_stats, length = export_drive(
            drive, args.raw, args.velodyne, out_dir, args.clip
        )
        lengths[drive] = length
        if not clips:
            left_out[drive] = length
            continue
        manifest.extend(clips)
        stats[drive] = {"clips": len(clips), "velodyne": drive_stats}
    if not manifest:
        raise ValueError(f"no drive has {args.clip} frames")

    pooled = {
        key: float(np.nanmean([s["velodyne"][key] for s in stats.values()]))
        for key in next(iter(stats.values()))["velodyne"]
    }
    with open(out_dir / f"{NAME}_video.json", "w") as f:
        json.dump({NAME: manifest}, f)
    record = {
        "clip": args.clip,
        "clips": len(manifest),
        "drives": len(stats),
        "frames_used": len(manifest) * args.clip,
        "frames_in_drives": int(sum(lengths.values())),
        "left_out_shorter_than_a_clip": left_out,
        "sensors": {"velodyne": pooled},  # mean over drives of the per-drive means
        "per_drive": stats,
    }
    with open(out_dir / "sensor_stats.json", "w") as f:
        json.dump(record, f, indent=1)
    print(
        f"{len(manifest)} clips of {args.clip} frames from {len(stats)} drives; "
        f"{len(left_out)} left out as shorter: {left_out}"
    )
    print("velodyne", {k: round(v, 4) for k, v in pooled.items()})


if __name__ == "__main__":
    main()
