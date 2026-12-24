#!/usr/bin/env python3
"""
HAMMER as a benchmark set for src/scale_drift.py: the polarization (RGB)
camera's frames with the rendered ground truth and the depth each of the
three real sensors recorded for the same pixels.

Reads the two downloads of datasets_download/download_hammer.py

    <hammer_dir>/<sequence>/frames.zip     rgb, _gt, _pose, intrinsics
    <sensors_dir>/<sequence>/sensors.zip   depth_d435, depth_l515, depth_tof

and writes the layout eval/vda_benchmark.py reads (SPECS["hammer"]):

    <out>/hammer/<sequence>/{rgb,gt,d435,l515,tof}/XXXXXX.png
    <out>/hammer/hammer_video.json     the clips, with K and pose per frame
    <out>/hammer/sensor_stats.json     each sensor against the GT; what was left out

Every png is the archive's own bytes (uint16 millimetres for the depths, all
on the RGB camera's 1088x832 grid).

Which frames. HAMMER has 64 sequences: 32 with the objects on the table and,
for each, a "naked" twin, the same trajectory recorded again with the objects
taken away. The twins are left out, so no trajectory is there twice. Clips
must all have the same length for scale_drift, so each object sequence is
cut into consecutive windows of --clip frames from its start (default 128,
the training clip length) and what is left over is dropped. At 128 that is
44 clips from 25 sequences (19 of them give two); 7 sequences are shorter
than one clip and give none. Two clips of one sequence are not independent.
sensor_stats.json lists the clips and the sequences left out.

Sensor statistics. For every exported frame and sensor, over the pixels with
ground truth: the share the sensor has a value for, and for those the log
ratio log(sensor / GT) -- its median (bias), its median absolute deviation
(spread) and the share beyond 10% and 25% (outliers). Pooled over a
sequence's frames by the mean of the per-frame numbers.

Usage:
    python export_hammer_bench.py --out <benchmark root>
"""

import argparse
import json
import os
import os.path as osp
import sys

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "..", "src"))
from dust3r.utils.zipio import frames_root, read_bytes  # noqa: E402

from preprocess_hammer import (  # noqa: E402
    SEQUENCE_RE,
    list_frames,
    load_intrinsics,
    load_pose,
)

# sensor name in the benchmark -> its folder in the archive
SENSORS = {"d435": "depth_d435", "l515": "depth_l515", "tof": "depth_tof"}
DEPTH_FACTOR = 1000.0  # uint16 millimetres
OUTLIER_LOGS = (0.1, 0.25)


def sensor_root(sensors_dir, seq):
    """Where a sequence's sensor depth lives: its sensors.zip, or the
    sequence directory itself (--extracted download)."""
    zip_path = osp.join(sensors_dir, seq, "sensors.zip")
    root = zip_path if osp.isfile(zip_path) else osp.join(sensors_dir, seq)
    return osp.join(root, "polarization")


def decode_depth(raw, path):
    depth = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f"unreadable or non-uint16 depth {path}")
    return depth


def frame_stats(sensor, gt):
    """One frame of one sensor against the GT (both uint16 mm): coverage of
    the GT pixels, and the log-ratio statistics of the covered ones (NaN when
    there are none)."""
    truth = gt > 0
    both = truth & (sensor > 0)
    stats = {"coverage": float(both.sum() / max(truth.sum(), 1))}
    if not both.any():
        return {
            **stats,
            "bias": np.nan,
            "spread": np.nan,
            **{f"beyond_{t}": np.nan for t in OUTLIER_LOGS},
        }
    ratio = np.log(sensor[both].astype(np.float64) / gt[both])
    bias = float(np.median(ratio))
    stats["bias"] = bias
    stats["spread"] = float(np.median(np.abs(ratio - bias)))
    for t in OUTLIER_LOGS:
        stats[f"beyond_{t}"] = float((np.abs(ratio) > t).mean())
    return stats


def export_sequence(seq, hammer_dir, sensors_dir, out_dir, clip):
    """Write the frames of every whole clip of `seq`; return (clips, stats):
    the manifest entries and the per-sensor statistics of the frames written."""
    pol = osp.join(frames_root(osp.join(hammer_dir, seq)), "polarization")
    names = list_frames(osp.join(pol, "rgb"), ".png", seq)
    K = load_intrinsics(pol, seq)
    used = names[: len(names) // clip * clip]
    sens = sensor_root(sensors_dir, seq)

    frames, per_frame = [], {name: [] for name in SENSORS}
    shape = None
    for base in used:
        gt_raw = read_bytes(osp.join(pol, "_gt", f"{base}.png"))
        gt = decode_depth(gt_raw, f"{seq}/_gt/{base}.png")
        if shape is None:
            shape = gt.shape
        files = {
            f"rgb/{base}.png": read_bytes(osp.join(pol, "rgb", f"{base}.png")),
            f"gt/{base}.png": gt_raw,
        }
        for name, folder in SENSORS.items():
            raw = read_bytes(osp.join(sens, folder, f"{base}.png"))
            depth = decode_depth(raw, f"{seq}/{folder}/{base}.png")
            if depth.shape != shape or gt.shape != shape:
                raise ValueError(
                    f"{seq}: {folder}/{base}.png is {depth.shape}, GT {gt.shape}, "
                    f"first frame {shape}"
                )
            per_frame[name].append(frame_stats(depth, gt))
            files[f"{name}/{base}.png"] = raw
        for rel, data in files.items():
            path = osp.join(out_dir, seq, rel)
            os.makedirs(osp.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
        pose = load_pose(osp.join(pol, "_pose", f"{base}.txt"), seq)
        frames.append(
            {
                "image": f"{seq}/rgb/{base}.png",
                "gt_depth": f"{seq}/gt/{base}.png",
                "factor": DEPTH_FACTOR,
                "K": K.astype(np.float64).tolist(),
                "pose": pose.astype(np.float64).tolist(),
                "sensors": {name: f"{seq}/{name}/{base}.png" for name in SENSORS},
            }
        )
    clips = [
        {f"{seq}_w{k}": frames[k * clip : (k + 1) * clip]}
        for k in range(len(frames) // clip)
    ]
    stats = {
        name: {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}
        for name, rows in per_frame.items()
        if rows
    }
    return clips, stats, len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--hammer_dir", default="/lustre/isaac24/proj/UTK0516/metrics_data/hammer"
    )
    parser.add_argument(
        "--sensors_dir",
        default="/lustre/isaac24/proj/UTK0516/metrics_data/hammer_sensors",
    )
    parser.add_argument("--out", required=True, help="benchmark root (bench.root)")
    parser.add_argument("--clip", type=int, default=128, help="frames per clip")
    args = parser.parse_args()
    if args.clip < 2:
        raise ValueError(f"--clip must be at least 2, got {args.clip}")

    sequences = sorted(
        d
        for d in os.listdir(args.hammer_dir)
        if SEQUENCE_RE.match(d) and "_naked_" not in d
    )
    if not sequences:
        raise FileNotFoundError(f"no HAMMER object sequences in {args.hammer_dir}")
    out_dir = osp.join(args.out, "hammer")
    os.makedirs(out_dir, exist_ok=True)

    manifest, stats, left_out, lengths = [], {}, {}, {}
    for seq in tqdm(sequences, desc="HAMMER"):
        clips, seq_stats, length = export_sequence(
            seq, args.hammer_dir, args.sensors_dir, out_dir, args.clip
        )
        lengths[seq] = length
        if not clips:
            left_out[seq] = length
            continue
        manifest.extend(clips)
        stats[seq] = seq_stats
    if not manifest:
        raise ValueError(f"no sequence has {args.clip} frames")

    pooled = {
        name: {
            key: float(np.nanmean([stats[seq][name][key] for seq in stats]))
            for key in next(iter(stats.values()))[name]
        }
        for name in SENSORS
    }
    with open(osp.join(out_dir, "hammer_video.json"), "w") as f:
        json.dump({"hammer": manifest}, f)
    record = {
        "clip": args.clip,
        "clips": len(manifest),
        "sequences": len(stats),
        "frames_used": len(manifest) * args.clip,
        "frames_in_object_sequences": int(sum(lengths.values())),
        "left_out_shorter_than_a_clip": left_out,
        "sensors": pooled,  # mean over sequences of the per-sequence means
        "per_sequence": stats,
    }
    with open(osp.join(out_dir, "sensor_stats.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(
        f"{len(manifest)} clips of {args.clip} frames from {len(stats)} sequences; "
        f"{len(left_out)} left out as shorter: {left_out}"
    )
    for name, row in pooled.items():
        print(name, {k: round(v, 4) for k, v in row.items()})


if __name__ == "__main__":
    main()
