#!/usr/bin/env python3
"""
VOID as two benchmark sets per point density, with the points its
visual-inertial odometry tracked as the feed. Reads void_release.zip as it
is; nothing is unpacked.

VOID (Wong et al., 2020) is 56 indoor sequences of an Intel D435i: the RGB,
the camera's active-stereo depth as ground truth (dense), and a sparse depth
map of the points the odometry (XIVO) tracked, released three times with
about 150, 500 and 1500 points a frame (void_150, void_500, void_1500: the
frames of a sequence differ a little between them). For one density it
writes the layout eval/vda_benchmark.py reads:

    <out>/void_<n>/<sequence>/{rgb,gt,points}/XXXXXX.png
    <out>/void_<n>/void_<n>_video.json   the clips (SPECS["void_<n>"])
    <out>/void_<n>/void_<n>_test.json    the test split (SPECS["void_<n>_test"])
    <out>/void_<n>/sensor_stats.json     the points against the GT; what was left out

Files are copied as they are, renamed to their place in time order. Depths
are uint16, metres = value / 256. Poses are the release's absolute_pose
(camera to world, checked by reprojecting the GT between frames).

The two sets:

  the test split  what the depth-completion literature reports: the 800 test
      frames, which are all frames of 8 sequences of 44 to 170 frames at
      about 5 frames a second. One sequence each, whole, in time order
      (test_image.txt lists them shuffled).
  the clips       for scale_drift, which needs clips of one length, and the
      test sequences are too short for it (two reach 128 frames). Nothing
      here is trained on VOID, so the clips come from the 48 training
      sequences: --clip frames (default 128) from the start of each, every
      --stride-th frame (default 3: they are recorded at 30 frames a second,
      so 10 a second, as the ScanNet clips). NOT VOID's test split.

What the feed is. The points are where the odometry tracked a feature, a
few isolated pixels (0.05% to 0.5% of the frame). sensor_stats.json records
how their depth compares with the GT.

Usage:
    python export_void_bench.py --out <benchmark root> [--points 1500 150]
"""

import argparse
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from export_hammer_bench import frame_stats

DEPTH_FACTOR = 256.0
SENSOR = "points"
# folder in the archive -> folder in the benchmark
KINDS = {"image": "rgb", "ground_truth": "gt", "sparse_depth": SENSOR}


def index_archive(archive, release):
    """{sequence: [timestamp name, ...] in time order} for one release, from
    the archive's image folders, and the set of every member name."""
    members = set(archive.namelist())
    frames = defaultdict(list)
    prefix = f"void_release/{release}/data/"
    for name in members:
        if not name.startswith(prefix) or not name.endswith(".png"):
            continue
        parts = name[len(prefix) :].split("/")
        if len(parts) == 3 and parts[1] == "image":
            frames[parts[0]].append(parts[2][: -len(".png")])
    if not frames:
        raise FileNotFoundError(f"no frames under {prefix} in the archive")
    return {s: sorted(t, key=float) for s, t in sorted(frames.items())}, members


def test_sequences(archive, release):
    """The sequences of the test split, with the frames it lists of each."""
    listed = defaultdict(set)
    text = archive.read(f"void_release/{release}/test_image.txt").decode()
    for line in text.split():
        parts = line.split("/")  # void_<n>/data/<sequence>/image/<time>.png
        listed[parts[-3]].add(parts[-1][: -len(".png")])
    return listed


def decode_depth(raw, what):
    depth = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f"unreadable or non-uint16 depth {what}")
    return depth


def export_frames(archive, members, release, seq, times, out_dir):
    """Write the given frames of `seq` (numbered in the order given) and
    return (manifest frames, per-frame statistics of the points)."""
    root = f"void_release/{release}/data/{seq}"
    K = np.loadtxt(io.BytesIO(archive.read(f"{root}/K.txt")))
    if K.shape != (3, 3):
        raise ValueError(f"{seq}/K.txt: expected 3x3, got {K.shape}")
    frames, rows = [], []
    for i, time in enumerate(times):
        raw = {}
        for kind in KINDS:
            member = f"{root}/{kind}/{time}.png"
            if member not in members:
                raise FileNotFoundError(f"{release}: missing {member}")
            raw[kind] = archive.read(member)
        gt = decode_depth(raw["ground_truth"], f"{seq}/ground_truth/{time}")
        points = decode_depth(raw["sparse_depth"], f"{seq}/sparse_depth/{time}")
        if gt.shape != points.shape:
            raise ValueError(f"{seq}/{time}: GT {gt.shape}, points {points.shape}")
        stats = frame_stats(points, gt)
        # frame_stats counts the points on GT pixels; these two are of the frame
        stats["points"] = float((points > 0).sum())
        stats["on_gt"] = float(
            ((points > 0) & (gt > 0)).sum() / max((points > 0).sum(), 1)
        )
        rows.append(stats)
        pose = np.loadtxt(io.BytesIO(archive.read(f"{root}/absolute_pose/{time}.txt")))
        if pose.shape != (3, 4):
            raise ValueError(f"{seq}/absolute_pose/{time}.txt: got {pose.shape}")
        frame = {"factor": DEPTH_FACTOR, "K": K.tolist(), "sensors": {}}
        frame["pose"] = np.vstack([pose, [0.0, 0.0, 0.0, 1.0]]).tolist()
        for kind, folder in KINDS.items():
            rel = f"{seq}/{folder}/{i:06d}.png"
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw[kind])
            if folder == "rgb":
                frame["image"] = rel
            elif folder == "gt":
                frame["gt_depth"] = rel
            else:
                frame["sensors"][SENSOR] = rel
        frames.append(frame)
    return frames, rows


def pooled(rows):
    return {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}


def export_release(archive, release, out_root, clip, stride):
    out_dir = out_root / release
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, members = index_archive(archive, release)
    listed = test_sequences(archive, release)

    test, clips, per_seq, left_out = [], [], {}, {}
    for seq, times in tqdm(frames.items(), desc=release):
        if seq in listed:
            if set(times) != listed[seq]:
                raise ValueError(
                    f"{release}/{seq}: the test split lists {len(listed[seq])} "
                    f"frames, the archive holds {len(times)}"
                )
            entry, rows = export_frames(archive, members, release, seq, times, out_dir)
            test.append({seq: entry})
            per_seq[seq] = {"split": "test", "frames": len(times), **pooled(rows)}
            continue
        used = times[::stride][:clip]
        if len(used) < clip:
            left_out[seq] = len(times)
            continue
        entry, rows = export_frames(archive, members, release, seq, used, out_dir)
        clips.append({seq: entry})
        gaps = np.diff([float(t) for t in used])
        per_seq[seq] = {
            "split": "clips",
            "frames": clip,
            "frames_in_sequence": len(times),
            "seconds_between_frames": float(np.median(gaps)),
            "longest_gap_seconds": float(gaps.max()),
            **pooled(rows),
        }
    if not test or not clips:
        raise ValueError(f"{release}: {len(test)} test sequences, {len(clips)} clips")

    for name, manifest in (("video", clips), ("test", test)):
        with open(out_dir / f"{release}_{name}.json", "w") as f:
            json.dump({release: manifest}, f)
    record = {"clip": clip, "stride": stride}
    for split in ("clips", "test"):
        rows = [s for s in per_seq.values() if s["split"] == split]
        keys = [k for k in rows[0] if k not in ("split", "frames_in_sequence")]
        record[split] = {
            "sequences": len(rows),
            "frames": int(sum(s["frames"] for s in rows)),
            # mean over sequences of the per-sequence means
            SENSOR: {
                k: float(np.nanmean([s[k] for s in rows]))
                for k in keys
                if k != "frames"
            },
        }
    record["left_out_shorter_than_a_clip"] = left_out
    record["per_sequence"] = per_seq
    with open(out_dir / "sensor_stats.json", "w") as f:
        json.dump(record, f, indent=1)
    print(
        f"{release}: {len(clips)} clips of {clip} frames (every {stride}th), "
        f"{len(left_out)} sequences left out as shorter: {left_out}; test split "
        f"{len(test)} sequences, {record['test']['frames']} frames"
    )
    for split in ("clips", "test"):
        print(" ", split, {k: round(v, 4) for k, v in record[split][SENSOR].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("/lustre/isaac24/proj/UTK0516/metrics_data/void/void_release.zip"),
    )
    parser.add_argument("--out", type=Path, required=True, help="benchmark root")
    parser.add_argument(
        "--points",
        type=int,
        nargs="+",
        default=[1500, 150],
        choices=[150, 500, 1500],
        help="the releases to export, by their points a frame",
    )
    parser.add_argument("--clip", type=int, default=128, help="frames per clip")
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="every how many frames of a training sequence go into its clip",
    )
    args = parser.parse_args()
    if args.clip < 2 or args.stride < 1:
        raise ValueError(
            f"--clip >= 2 and --stride >= 1, got {args.clip}, {args.stride}"
        )
    with zipfile.ZipFile(args.archive) as archive:
        for points in args.points:
            export_release(archive, f"void_{points}", args.out, args.clip, args.stride)


if __name__ == "__main__":
    main()
