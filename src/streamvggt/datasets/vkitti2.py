import os
import os.path as osp

import cv2
import numpy as np

from .base.base_multiview_dataset import BaseMultiViewDataset, EmptyDatasetError
from .base.segments import segment_frame_ids
from .types import Split
from .utils.image import imread_cv2

# the DUSt3R/CUT3R Virtual KITTI stride cap (max_interval=5): a car at 10 Hz
# moves about a metre a frame, so a wider stride leaves little overlap
DEFAULT_STRIDE_RANGE = (1, 5)

# Largest frame-index step still treated as one continuous drive. Every frame
# of a drive is rendered, so nothing splits today; this guards a partial copy.
MAX_FRAME_GAP = 1

# The depth PNGs are uint16 centimetres; 65535 (655.35 m) is the sky.
DEPTH_UNIT = 100.0
SKY_DEPTH = 655.0

# Depth past this is not ground truth (invalid, as the sky): the KITTI
# benchmarks score up to 80 m, the range of the lidar the scenes are cloned
# from, and what lies beyond is a few pixels of road and buildings at the
# vanishing point whose log-depth error would dominate an outdoor frame.
MAX_DEPTH = 80.0

CAMERAS = ("Camera_0", "Camera_1")


class VirtualKITTI2_Multi(BaseMultiViewDataset):
    """Virtual KITTI 2: five KITTI drives re-rendered in a game engine, with
    metric depth and per-frame cam2world poses, in CUT3R's preprocessed layout
    (loose files; 127,560 of them, so no zips):
        ROOT/<scene>/<variant>/<Camera_0|Camera_1>/<frame>_{rgb.jpg,depth.png,cam.npz}

    Each of the 5 scenes comes in 10 variants (weather, time of day, camera
    yaw) of the same drive, each as a stereo pair: 100 drives of 233 to 837
    frames, but only 5 distinct routes. Frames are 1242 x 375 (3.3 : 1): a
    4 : 3 training resolution keeps the central 40% of the width, the widest
    one (518 x 154) nearly all of it.

    The other cars move. The dataset's world points (view['pts3d']) are the
    scene at each frame's own time, so a point on a moving car is not at the
    same world position from frame to frame.

    The dataset ships no train/test split and all five drives are used for
    training, so Split.TEST is rejected. None is held out because outdoor
    results are reported on real data, not on a synthetic drive.
    """

    def __init__(
        self,
        *args,
        ROOT,
        stride_range=DEFAULT_STRIDE_RANGE,
        regular_stride=True,
        is_metric=True,
        **kwargs,
    ):
        if is_metric is not True:
            raise ValueError(
                f"Virtual KITTI 2 is_metric must be True, got {is_metric!r}"
            )
        self.ROOT = ROOT
        self.video = True
        self.is_metric = is_metric
        super().__init__(
            *args, stride_range=stride_range, regular_stride=regular_stride, **kwargs
        )
        if self.split is not Split.TRAIN:
            raise ValueError(
                f"Virtual KITTI 2 has no test partition; split must be "
                f"Split.TRAIN, got {self.split!r}"
            )
        self._load_data()

    def _load_data(self):
        if not osp.isdir(self.ROOT):
            raise FileNotFoundError(f"Virtual KITTI 2 root not found: {self.ROOT}")

        def subdirs(path):
            return sorted(d for d in os.listdir(path) if osp.isdir(osp.join(path, d)))

        offset = 0
        scenes = []
        sceneids = []
        images = []
        seq_img_list = []
        seqids = []
        start_img_ids = []
        cut_off = self.min_views()

        for scene in subdirs(self.ROOT):
            for variant in subdirs(osp.join(self.ROOT, scene)):
                for camera in CAMERAS:
                    seq_dir = osp.join(self.ROOT, scene, variant, camera)
                    if not osp.isdir(seq_dir):
                        continue
                    basenames = sorted(
                        f[: -len("_rgb.jpg")]
                        for f in os.listdir(seq_dir)
                        if f.endswith("_rgb.jpg")
                    )
                    num_imgs = len(basenames)
                    if num_imgs < cut_off:
                        print(f"Skipping {seq_dir}")
                        continue
                    img_ids = list(np.arange(num_imgs) + offset)
                    frame_idx = np.array([int(name) for name in basenames])
                    sequences = segment_frame_ids(
                        img_ids, frame_idx, MAX_FRAME_GAP, cut_off
                    )
                    if not sequences:
                        print(
                            f"Skipping {seq_dir}: no run of {cut_off} "
                            f"consecutive frames"
                        )
                        continue

                    for img_ids_seq in sequences:
                        seq_img_list.append(img_ids_seq)
                        start_img_ids.extend(
                            img_ids_seq[: len(img_ids_seq) - cut_off + 1]
                        )
                        # seqids is indexed by GLOBAL image id
                        for gid in img_ids_seq:
                            seqids.append((gid, len(seq_img_list) - 1))

                    sceneids.extend([len(scenes)] * num_imgs)
                    scenes.append(seq_dir)
                    images.extend(basenames)
                    offset += num_imgs

        if not scenes:
            raise EmptyDatasetError(
                f"Virtual KITTI 2 found no usable drives under {self.ROOT} "
                f"(need at least {cut_off} frames each)"
            )
        self.scenes = scenes
        self.sceneids = sceneids
        self.images = images
        self.start_img_ids = start_img_ids
        # one entry per contiguous run: indexed by seqids[start_id], never by
        # sceneids[start_id] (the path lookup)
        self.seq_img_list = seq_img_list
        self.seqids = np.full(offset, -1, dtype=np.int64)
        for gid, seq_idx in seqids:
            self.seqids[gid] = seq_idx

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def get_stats(self):
        return f"{len(self)} groups of views"

    def _get_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        all_image_ids = self.seq_img_list[self.seqids[start_id]]
        pos, ordered_video = self.get_seq_from_start_id(
            num_views,
            start_id,
            all_image_ids,
            rng,  # stride/order policy: self.stride_range + base defaults
        )
        image_idxs = np.array(all_image_ids)[pos]

        views = []
        for v, view_idx in enumerate(image_idxs):
            scene_dir = self.scenes[self.sceneids[view_idx]]
            basename = self.images[view_idx]

            img = basename + "_rgb.jpg"
            image = imread_cv2(osp.join(scene_dir, img))
            depth_path = osp.join(scene_dir, basename + "_depth.png")
            depthmap = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            if depthmap is None:
                raise FileNotFoundError(f"unreadable depth map: {depth_path}")
            depthmap = depthmap.astype(np.float32) / DEPTH_UNIT
            camera_params = np.load(osp.join(scene_dir, basename + "_cam.npz"))

            intrinsics = camera_params["camera_intrinsics"].astype(np.float32)
            camera_pose = camera_params["camera_pose"].astype(np.float32)

            sky_mask = depthmap >= SKY_DEPTH
            depthmap[depthmap > MAX_DEPTH] = 0.0
            depthmap[sky_mask] = -1.0  # sky

            image, depthmap, intrinsics = self._crop_resize_if_necessary(
                image, depthmap, intrinsics, resolution, rng, info=(scene_dir, img)
            )

            # generate img mask and raymap mask
            img_mask, ray_mask = self.get_img_and_ray_masks(
                self.is_metric, v, rng, p=[0.85, 0.1, 0.05]
            )

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,  # cam2world
                    camera_intrinsics=intrinsics,
                    dataset="VirtualKITTI2",
                    label=scene_dir,
                    is_metric=self.is_metric,
                    instance=scene_dir + "_" + img,
                    is_video=ordered_video,
                    quantile=np.array(1.0, dtype=np.float32),
                    img_mask=img_mask,
                    ray_mask=ray_mask,
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            )
        if len(views) != num_views:
            raise RuntimeError(
                f"Virtual KITTI 2 produced {len(views)} views but {num_views} "
                f"were requested"
            )
        return views
