#!/usr/bin/env python3
"""
Download the raw LiDAR depth maps of the KITTI depth-completion validation
drives: the left colour camera's (image_02) velodyne_raw, one sparse scan
projected into each frame (about 4% of the pixels), which is the measured
input of the KITTI depth-completion benchmark.

The official archive

    https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_velodyne.zip

is 5.2 GB for every drive and both cameras; the 13 validation drives' left
camera is 3,426 files and 0.19 GB. The server takes range requests, so only
those are fetched, with the machinery of download_hammer.py (central directory
read remotely, members CRC-checked and written atomically, a rerun skips what
is already there at the right size).

Output, the archive's own layout:

    <out>/val/<drive>/proj_depth/velodyne_raw/image_02/XXXXXXXXXX.png

uint16, depth in metres = value / 256, 0 = no return; the same pixel grid and
frame names as data_depth_annotated's groundtruth.

Usage:
    python download_kitti_velodyne.py --out /path/to/kitti_velodyne_raw
"""

import argparse
import os
import os.path as osp
import re

from tqdm import tqdm

from download_hammer import (
    build_groups,
    extract_member,
    fetch_range,
    read_central_directory,
)

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_velodyne.zip"
NEEDED_RE = re.compile(r"^val/[^/]+/proj_depth/velodyne_raw/image_02/\d+\.png$")
EXPECTED_DRIVES = 13
EXPECTED_FILES = 3426


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out",
        default="/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/raw/kitti_velodyne_raw",
    )
    parser.add_argument("--url", default=URL)
    parser.add_argument("--chunk_mb", type=int, default=64)
    args = parser.parse_args()

    members, archive_end = read_central_directory(args.url)
    needed = [m for m in members if NEEDED_RE.match(m.name)]
    drives = {m.name.split("/")[1] for m in needed}
    if len(drives) != EXPECTED_DRIVES or len(needed) != EXPECTED_FILES:
        raise RuntimeError(
            f"expected {EXPECTED_FILES} files of {EXPECTED_DRIVES} validation "
            f"drives, found {len(needed)} of {len(drives)}; changed upstream archive?"
        )

    def on_disk(m):
        path = osp.join(args.out, m.name)
        return osp.isfile(path) and os.path.getsize(path) == m.usize

    todo = [m for m in needed if not on_disk(m)]
    print(f"{len(needed)} files, {len(needed) - len(todo)} already there")
    groups = build_groups(todo, archive_end, args.chunk_mb << 20)
    total = sum(g["fetch_end"] - g["start"] + 1 for g in groups)
    with tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as bar:
        for g in groups:
            buf = fetch_range(args.url, g["start"], g["fetch_end"])
            for m in g["members"]:
                extract_member(buf, g["start"], m, args.out)
            bar.update(len(buf))

    missing = [m.name for m in needed if not on_disk(m)]
    if missing:
        raise RuntimeError(
            f"{len(missing)} files missing after download, e.g. {missing[:3]}"
        )
    print(
        f"KITTI velodyne_raw: {len(needed)} files of {len(drives)} drives in {args.out}"
    )


if __name__ == "__main__":
    main()
