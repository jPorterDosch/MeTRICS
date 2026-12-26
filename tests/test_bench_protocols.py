"""Benchmark scoring protocols on synthetic sequences (CPU, no model).

    LD_LIBRARY_PATH=~/.local/lib \\
      ~/.pyenv/versions/3.11.13/envs/metrics/bin/python -m unittest tests/test_bench_protocols.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from eval import protocols as P  # noqa: E402
from eval import vda_benchmark as VB  # noqa: E402
import bench_eval  # noqa: E402


def _gt(seed=0, S=3, H=12, W=16, holes=0.1):
    rng = np.random.default_rng(seed)
    gt = rng.uniform(1.0, 5.0, size=(S, H, W)).astype(np.float32)
    gt[rng.uniform(size=gt.shape) < holes] = 0.0  # sensor holes
    return gt


class PublishedProtocolTest(unittest.TestCase):
    def test_disparity_affine_prediction_scores_perfectly(self):
        gt = _gt()
        # a relative-disparity model: disparity off by scale AND shift
        pred_disp = 3.0 * (1.0 / np.where(gt > 0, gt, 1.0)) + 0.2
        m, aligned = P.published_metrics(pred_disp, gt, max_depth=10.0)
        self.assertLess(m.abs_rel, 1e-5)
        self.assertGreater(m.delta1, 0.999)
        self.assertEqual(m.frames, 3)
        self.assertTrue(np.allclose(aligned[gt > 0], gt[gt > 0], rtol=1e-4))

    def test_depth_model_enters_as_inverse_depth(self):
        gt = _gt()
        pred_depth = np.where(gt > 0, gt, 2.0) * 1.5  # metric depth off by scale
        m, _ = P.published_metrics(P.depth_to_disparity(pred_depth), gt, 10.0)
        self.assertLess(m.abs_rel, 1e-5)

    def test_frames_without_valid_gt_are_dropped(self):
        gt = _gt()
        gt[1] = 0.0
        m, _ = P.published_metrics(P.depth_to_disparity(np.ones_like(gt) * 2), gt, 10.0)
        self.assertEqual(m.frames, 2)

    def test_max_depth_masks_scoring(self):
        gt = _gt(holes=0.0)
        gt[0, 0, 0] = 50.0  # beyond max_depth: excluded, not an outlier
        pred = gt.copy()
        pred[0, 0, 0] = 1.0
        m = P.metric_metrics(pred, gt, max_depth=10.0)
        self.assertLess(m.abs_rel, 1e-6)


class NonFinitePredictionTest(unittest.TestCase):
    def test_nan_pixel_is_scored_as_error_not_crash(self):
        gt = _gt(holes=0.0)
        pred = gt.copy()
        pred[0, 3, 3] = np.nan
        pred[1, 2, 2] = np.inf
        pub, aligned = P.published_metrics(P.depth_to_disparity(pred), gt, 10.0)
        self.assertTrue(np.isfinite(aligned).all())
        self.assertTrue(np.isfinite(pub.abs_rel))
        self.assertGreater(pub.abs_rel, 0.0)  # the bad pixels count against it
        self.assertLess(pub.abs_rel, 0.05)  # but do not poison the fit
        met = P.metric_metrics(pred, gt, 10.0)
        self.assertTrue(np.isfinite(met.abs_rel))
        sparse = np.zeros_like(gt, dtype=bool)
        sparse[:, ::3, ::3] = True
        sparse[0, 3, 3] = (
            True  # a NaN pixel inside the sparse depth is dropped from the fit
        )
        spa = P.sparse_aligned_metrics(
            pred, np.where(sparse, gt, 0), sparse, pred, sparse, gt, 10.0
        )
        self.assertTrue(np.isfinite(spa.abs_rel))
        self.assertLess(spa.abs_rel, 0.05)


class MetricProtocolTest(unittest.TestCase):
    def test_scale_error_is_reported_not_aligned_away(self):
        gt = _gt(holes=0.0)
        m = P.metric_metrics(gt * 1.1, gt, 10.0)
        self.assertAlmostEqual(m.abs_rel, 0.1, places=5)
        self.assertAlmostEqual(m.delta1, 1.0, places=6)
        m2 = P.metric_metrics(gt * 1.3, gt, 10.0)
        self.assertAlmostEqual(m2.delta1, 0.0, places=6)


class SparseAlignedProtocolTest(unittest.TestCase):
    def _case(self, s=2.0, t=-0.05, seed=1):
        gt = _gt(seed=seed, holes=0.0)
        S, H, W = gt.shape
        rng = np.random.default_rng(seed)
        sparse_mask = rng.uniform(size=gt.shape) < 0.1
        sparse_depth = np.where(sparse_mask, gt, 0.0)
        # the fit is in disparity: s / pred + t == 1 / gt exactly
        pred = s / (1.0 / gt - t)
        return gt, pred, sparse_depth, sparse_mask

    def test_sparse_fit_recovers_the_affine(self):
        gt, pred, pd, pm = self._case()
        m = P.sparse_aligned_metrics(pred, pd, pm, pred, pm, gt, 10.0)
        self.assertLess(m.abs_rel, 1e-6)
        self.assertEqual(m.frames, gt.shape[0])

    def test_sparse_pixels_are_held_out(self):
        gt, pred, pd, pm = self._case()
        # corrupt the prediction ONLY on the sparse-depth pixels: a scored sparse depth
        # would show it, a held-out one cannot
        bad = pred.copy()
        bad[pm] = 100.0
        # the fit itself uses the sparse-depth pixels, so keep those honest by
        # passing the clean native prediction for the fit and the corrupted
        # one at GT resolution
        m = P.sparse_aligned_metrics(pred, pd, pm, bad, pm, gt, 10.0)
        self.assertLess(m.abs_rel, 1e-6)

    def test_out_of_range_sparse_pixels_do_not_drive_the_fit(self):
        gt, pred, pd, pm = self._case()
        # one "sky" sample far beyond max_depth, where the model is way off
        pm[0, 0, 0] = True
        pd[0, 0, 0] = 650.0
        pred = pred.copy()
        pred[0, 0, 0] = 1.0
        m = P.sparse_aligned_metrics(pred, pd, pm, pred, pm, gt, 10.0)
        self.assertLess(m.abs_rel, 1e-6)

    def test_frame_without_sparse_depth_is_dropped(self):
        gt, pred, pd, pm = self._case()
        pm[2] = False
        pd[2] = 0.0
        m = P.sparse_aligned_metrics(pred, pd, pm, pred, pm, gt, 10.0)
        self.assertEqual(m.frames, 2)

    def test_native_and_gt_resolution_may_differ(self):
        gt, pred, pd, pm = self._case()
        S, H, W = gt.shape
        # native at half resolution: fit there, score at full
        pred_n = np.stack(
            [
                cv2.resize(p, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
                for p in pred
            ]
        )
        pd_n = np.stack(
            [
                cv2.resize(p, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
                for p in pd
            ]
        )
        pm_n = (
            np.stack(
                [
                    cv2.resize(
                        p.astype(np.float32),
                        (W // 2, H // 2),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    for p in pm
                ]
            )
            > 0.5
        )
        pm_gt = VB.resize_to_gt(pm_n.astype(np.float32), (H, W), nearest=True) > 0.5
        m = P.sparse_aligned_metrics(pred_n, pd_n, pm_n, pred, pm_gt, gt, 10.0)
        self.assertLess(m.abs_rel, 1e-6)


class AffineFitTest(unittest.TestCase):
    def test_constant_prediction_falls_back_to_shift(self):
        s, t = P.affine_fit(np.full(10, 2.0), np.full(10, 5.0))
        self.assertEqual(s, 1.0)
        self.assertAlmostEqual(t, 3.0)

    def test_too_few_samples_raise(self):
        with self.assertRaises(ValueError):
            P.affine_fit(np.array([1.0]), np.array([2.0]))


class TAETest(unittest.TestCase):
    def _static(self, S=3, H=16, W=20):
        depth = np.full((S, H, W), 2.0, dtype=np.float32)
        K = np.array([[20.0, 0, W / 2], [0, 20.0, H / 2], [0, 0, 1]])
        poses = [np.eye(4) for _ in range(S)]
        return depth, [K] * S, poses

    def test_static_camera_identical_depth_is_zero_error_both_definitions(self):
        depth, Ks, poses = self._static()
        self.assertAlmostEqual(P.tae_vda(depth, Ks, poses), 0.0, places=6)
        a, sq = P.tae_ours(depth, np.ones_like(depth, dtype=bool), Ks, poses)
        self.assertAlmostEqual(a, 0.0, places=6)
        self.assertAlmostEqual(sq, 0.0, places=6)

    def test_flicker_is_measured_and_vda_is_percent(self):
        depth, Ks, poses = self._static()
        depth[1] *= 1.1  # a 10% pop on the middle frame
        vda = P.tae_vda(depth, Ks, poses)
        ours, _ = P.tae_ours(depth, np.ones_like(depth, dtype=bool), Ks, poses)
        # both pairs see a ~10% relative jump; VDA reports it x100
        self.assertGreater(vda, 8.0)
        self.assertLess(vda, 12.0)
        self.assertGreater(ours, 0.08)
        self.assertLess(ours, 0.12)

    def test_nonfinite_pose_pair_scored_zero_by_vda_and_dropped_by_ours(self):
        depth, Ks, poses = self._static(S=3)
        depth[1] *= 1.1  # both real pairs see a 10% jump
        bad = np.eye(4)
        bad[0, 3] = -np.inf
        poses = [poses[0], poses[1], bad]  # pair (1,2) touches a bad pose
        vda = P.tae_vda(depth, Ks, poses, device="cpu")
        ours, _ = P.tae_ours(depth, np.ones_like(depth, dtype=bool), Ks, poses)
        # vda: pair (0,1) ~10, pair (1,2) scored 0, averaged over both pairs
        self.assertGreater(vda, 4.0)
        self.assertLess(vda, 6.0)
        # ours: only pair (0,1) counts
        self.assertGreater(ours, 0.08)
        self.assertLess(ours, 0.12)

    def test_single_frame_has_no_tae(self):
        depth, Ks, poses = self._static(S=1)
        self.assertTrue(np.isnan(P.tae_vda(depth, Ks, poses)))

    def test_length_mismatch_raises(self):
        depth, Ks, poses = self._static()
        with self.assertRaises(ValueError):
            P.tae_vda(depth, Ks[:-1], poses)


class ManifestTest(unittest.TestCase):
    def test_manifest_gt_factor_crop_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = VB.BenchSpec(
                "bonn", "bonn/bonn_video.json", 10.0, (1, 5, 2, 8), 2, True
            )
            seq_dir = root / "bonn" / "seq_a"
            (seq_dir / "rgb").mkdir(parents=True)
            (seq_dir / "depth").mkdir(parents=True)
            frames = []
            for i in range(3):
                rgb = np.zeros((6, 10, 3), np.uint8)
                cv2.imwrite(str(seq_dir / "rgb" / f"{i}.png"), rgb)
                depth = np.full(
                    (6, 10), 5000 * (i + 1), np.uint16
                )  # (i+1) metres at factor 5000
                depth[0, 0] = 0
                cv2.imwrite(str(seq_dir / "depth" / f"{i}.png"), depth)
                frames.append(
                    {
                        "image": f"seq_a/rgb/{i}.png",
                        "gt_depth": f"seq_a/depth/{i}.png",
                        "factor": 5000.0,
                    }
                )
            with open(root / "bonn" / "bonn_video.json", "w") as f:
                json.dump({"bonn": [{"seq_a": frames}]}, f)
            seqs = VB.load_manifest(root, spec)
            self.assertEqual(len(seqs), 1)
            self.assertEqual(len(seqs[0]), 2)  # max_len truncation
            gt = VB.gt_stack(seqs[0], spec)
            self.assertEqual(gt.shape, (2, 4, 6))  # crop [1:5, 2:8]
            self.assertAlmostEqual(float(gt[1].mean()), 2.0, places=6)
            self.assertEqual(VB.bench_root_ok(root, ("bonn",)), [])
            self.assertEqual(VB.bench_root_ok(root, ("sintel",)), ["sintel"])

    def test_500_variant_reads_base_tree_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = VB.SPECS["bonn_500"]
            self.assertEqual(spec.dirname, "bonn")
            self.assertEqual(spec.max_len, 500)
            (root / "bonn").mkdir()
            frames = [
                {
                    "image": f"s/rgb/{i}.png",
                    "gt_depth": f"s/depth/{i}.png",
                    "factor": 5000.0,
                }
                for i in range(3)
            ]
            with open(root / "bonn" / "bonn_video_500.json", "w") as f:
                json.dump(
                    {"bonn": [{"s": frames}]}, f
                )  # keyed by the base dataset, as VDA writes it
            seqs = VB.load_manifest(root, spec)
            self.assertEqual(seqs[0].dataset, "bonn_500")
            self.assertEqual(
                str(seqs[0].frames[0].image), str(root / "bonn" / "s/rgb/0.png")
            )
            self.assertEqual(VB.bench_root_ok(root, ("bonn_500",)), [])
            self.assertEqual(VB.bench_root_ok(root, ("kitti_500",)), ["kitti_500"])

    def test_bench_root_ok_checks_tae_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scannet").mkdir()
            (root / "scannet" / "scannet_video.json").write_text("{}")
            self.assertEqual(VB.bench_root_ok(root, ("scannet",)), [])
            self.assertEqual(
                VB.bench_root_ok(root, ("scannet",), ("scannet",)), ["scannet/tae"]
            )
            (root / "scannet" / "scannet_video_tae.json").write_text("{}")
            self.assertEqual(VB.bench_root_ok(root, ("scannet",), ("scannet",)), [])

    def test_sparse_mask_to_gt_covers_every_fed_gt_pixel(self):
        # build_views' sparse source: GT nearest-downsampled to model size
        H, W, h, w = 436, 1024, 224, 518
        rng = np.random.default_rng(0)
        idx = np.arange(H * W, dtype=np.float32).reshape(H, W)
        src = cv2.resize(idx, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        src = src.astype(int)
        cells = rng.random((2, -(-h // 14), -(-w // 14))) < 0.4
        mask = np.repeat(np.repeat(cells, 14, 1), 14, 2)[:, :h, :w]
        out = VB.sparse_mask_to_gt(mask, (H, W))
        self.assertEqual(out.shape, (2, H, W))
        for i in range(2):
            fed = np.zeros(H * W, bool)
            fed[src[mask[i]]] = True
            self.assertTrue(out[i].reshape(-1)[fed].all())
            # (with floor-based INTER_NEAREST the plain upsample missed some
            # fed pixels; centre-aligned NEAREST_EXACT happens not to here, and
            # the index map keeps the guarantee either way)
            up = VB.resize_to_gt(mask[i : i + 1].astype(np.float32), (H, W), True)
            # and nothing outside fed pixels or fed patches is excluded
            self.assertTrue(((up[0] > 0.5) | fed.reshape(H, W))[out[i]].all())

    def test_scaled_intrinsics_shifts_then_scales(self):
        K = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]])
        out = VB.scaled_intrinsics(K, (8, -8, 11, -11), (80, 100), (40, 50))
        self.assertAlmostEqual(out[0, 2], (50.0 - 11) * 0.5)
        self.assertAlmostEqual(out[1, 2], (40.0 - 8) * 0.5)
        self.assertAlmostEqual(out[0, 0], 50.0)


class BenchmarkCfgAndAggregateTest(unittest.TestCase):
    def test_cfg_validation(self):
        bench_eval.BenchmarkCfg().validate()
        with self.assertRaises(ValueError):
            bench_eval.BenchmarkCfg(datasets=("nope",)).validate()
        with self.assertRaises(ValueError):
            bench_eval.BenchmarkCfg(densities=(0.05,), cloud_density=0.4).validate()
        with self.assertRaises(ValueError):
            bench_eval.BenchmarkCfg(image_size=500).validate()

    def test_has_cameras_needs_only_intrinsics(self):
        K = np.eye(3)
        good = VB.Frame(Path("a"), Path("b"), 1.0, K, np.eye(4))
        bad_pose = np.eye(4)
        bad_pose[0, 3] = -np.inf
        bad = VB.Frame(Path("a"), Path("b"), 1.0, K, bad_pose)
        none = VB.Frame(Path("a"), Path("b"), 1.0, K, None)
        no_k = VB.Frame(Path("a"), Path("b"), 1.0, None, np.eye(4))
        # bad / missing poses are handled per pair by the TAE functions
        self.assertTrue(bench_eval.has_cameras(VB.Sequence("x", "s", [good, bad])))
        self.assertTrue(bench_eval.has_cameras(VB.Sequence("x", "s", [good, none])))
        self.assertFalse(bench_eval.has_cameras(VB.Sequence("x", "s", [good, no_k])))
        self.assertFalse(bench_eval.has_cameras(VB.Sequence("x", "s", [good])))

    def test_viewer_payload_and_density_match(self):
        import cloud_viewer

        safe = cloud_viewer._json_safe({"a": [1.0, float("nan")], "b": float("inf")})
        self.assertEqual(safe, {"a": [1.0, None], "b": None})
        json.dumps(safe, allow_nan=False)  # raises on any NaN left behind
        # snapshots store density as float32; 0.4 must still find its row
        row = {
            "dataset": "bonn",
            "sequence": "a",
            "mode": "stream",
            "density": 0.4,
            "published": {"abs_rel": 0.1},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bench_results.json"
            p.write_text(json.dumps({"rows": [row], "tae_rows": [], "aggregate": {}}))
            m = cloud_viewer.load_metrics(p, "bonn", "a", float(np.float32(0.4)))
        self.assertIsNotNone(m)
        self.assertTrue(m["sequence"])

    def test_density_key(self):
        self.assertEqual(bench_eval.density_key(0.05), "d5")
        self.assertEqual(bench_eval.density_key(0.4), "d40")
        self.assertEqual(bench_eval.density_key(0.01), "d1")

    def test_aggregate_means_over_sequences_and_skips_nan(self):
        def row(seq, mode, d, absrel):
            m = {"abs_rel": absrel, "rmse": 1.0, "delta1": 0.5, "frames": 10.0}
            mm = {"mae_mm": 5.0, "rmse_mm": 9.0, "frames": 10.0}
            return {
                "dataset": "bonn",
                "sequence": seq,
                "mode": mode,
                "density": d,
                "realized_density": d * 0.9,
                "frames": 10,
                "published": dict(m),
                "sparse_aligned": dict(m),
                "metric": dict(m),
                "completion": {p: dict(mm) for p in bench_eval.PROTOCOLS},
            }

        rows = [
            row("a", "stream", 0.05, 0.1),
            row("b", "stream", 0.05, 0.3),
            row("a", "stream", 0.4, float("nan")),
        ]
        tae = [
            {
                "dataset": "bonn",
                "sequence": "a",
                "mode": "stream",
                "density": 0.05,
                "realized_density": 0.04,
                "frames": 10,
                "tae_vda": 2.0,
                "tae_ours": 0.02,
                "tae_ours_sq": 0.001,
            }
        ]
        out = bench_eval.aggregate(rows, tae)
        self.assertAlmostEqual(out["bonn/stream/d5/published_abs_rel"], 0.2)
        self.assertEqual(out["bonn/stream/d5/n_sequences"], 2.0)
        self.assertTrue(np.isnan(out["bonn/stream/d40/published_abs_rel"]))
        self.assertEqual(out["bonn/stream/d5/published_n_scored"], 2.0)
        self.assertEqual(out["bonn/stream/d40/n_sequences"], 1.0)
        self.assertEqual(out["bonn/stream/d40/published_n_scored"], 0.0)
        self.assertAlmostEqual(out["bonn/stream/d5/tae_vda"], 2.0)
        self.assertAlmostEqual(out["bonn/stream/d5/realized_density"], 0.045)


class SparseFitPositiveScaleTest(unittest.TestCase):
    def test_negative_slope_fit_clips_scale_to_zero(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        target = np.array([4.0, 3.0, 2.0, 1.0])  # anti-correlated: lstsq s < 0
        self.assertLess(P.affine_fit(pred, target)[0], 0)
        s, t = P.positive_affine_fit(pred, target)
        # constrained optimum: s clipped to 0, t the target mean
        self.assertEqual(s, 0.0)
        self.assertAlmostEqual(t, float(target.mean()))

    def test_clipped_frames_are_counted(self):
        gt = _gt(seed=4, holes=0.0)
        pm = np.zeros_like(gt, dtype=bool)
        pm[:, ::4, ::4] = True
        pd = np.where(pm, gt, 0.0)
        pred = gt.copy()
        pred[1] = 1.0 / (
            1.0 / gt[1].max() + 1.0 / gt[1].min() - 1.0 / gt[1]
        )  # inverted
        m = P.sparse_aligned_metrics(pred, pd, pm, pred, pm, gt, 10.0)
        self.assertEqual(m.clipped, 1)

    def test_nonpositive_depth_stays_out_of_the_fit(self):
        gt = _gt(seed=5, holes=0.0)
        pm = np.zeros_like(gt, dtype=bool)
        pm[:, ::3, ::3] = True
        pd = np.where(pm, gt, 0.0)
        pred = 1.3 * gt
        clean = P.sparse_aligned_metrics(pred, pd, pm, pred, pm, gt, 10.0)
        bad = pred.copy()
        bad[0, 0, 0] = 0.0  # a ReLU head's exact zero, on a fed pixel
        m = P.sparse_aligned_metrics(bad, pd, pm, bad, pm, gt, 10.0)
        self.assertAlmostEqual(m.abs_rel, clean.abs_rel, places=6)

    def test_positive_fit_unchanged(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        target = 2.0 * pred + 0.5
        self.assertEqual(
            P.positive_affine_fit(pred, target), P.affine_fit(pred, target)
        )


class NearestResizeCentreTest(unittest.TestCase):
    def test_sparse_source_index_is_centre_aligned(self):
        from eval.vda_benchmark import sparse_mask_to_gt

        mask = np.zeros((1, 1, 5), dtype=bool)
        mask[0, 0, 0] = True
        out = sparse_mask_to_gt(mask, (1, 12))
        # target pixel 0's centre maps to source x = 0.7 -> pixel 1, not 0
        self.assertTrue(out[0, 0, 1])


class SparseFitDisparitySpaceTest(unittest.TestCase):
    def test_depth_and_disparity_models_get_the_same_fit(self):
        gt = _gt(seed=3, holes=0.0)
        rng = np.random.default_rng(3)
        pm = rng.uniform(size=gt.shape) < 0.1
        pd = np.where(pm, gt, 0.0)
        # one prediction, handed over once as depth and once as disparity
        depth = 1.7 * gt * (1 + 0.05 * rng.standard_normal(gt.shape))
        a = P.sparse_aligned_metrics(depth, pd, pm, depth, pm, gt, 10.0)
        b = P.sparse_aligned_metrics(
            1.0 / depth, pd, pm, 1.0 / depth, pm, gt, 10.0, native_disparity=True
        )
        self.assertAlmostEqual(a.abs_rel, b.abs_rel, places=5)
        self.assertAlmostEqual(a.delta1, b.delta1, places=6)


if __name__ == "__main__":
    unittest.main()


def test_a_windowed_scoring_does_not_replace_an_unbounded_one(tmp_path) -> None:
    import json

    import pytest

    from bench_eval import refuse_other_window

    refuse_other_window(str(tmp_path), 8)  # nothing scored yet
    # results older than bench.window have no such key: the unbounded cache
    (tmp_path / "bench_results.json").write_text(json.dumps({"config": {}}))
    refuse_other_window(str(tmp_path), None)
    with pytest.raises(FileExistsError):
        refuse_other_window(str(tmp_path), 8)
    (tmp_path / "bench_results.json").write_text(json.dumps({"config": {"window": 8}}))
    refuse_other_window(str(tmp_path), 8)
    with pytest.raises(FileExistsError):
        refuse_other_window(str(tmp_path), None)
