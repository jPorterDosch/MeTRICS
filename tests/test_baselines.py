"""Baseline arms: the reproduction gate, the adapter contract and the
reproduction runner's plumbing, on CPU with fake models (no weights).

    export PYTHONPATH=/lustre/isaac24/proj/UTK0516/metrics_data/envs_jd/baselines_pydeps  # easydict
    LD_LIBRARY_PATH=~/.local/lib \\
      ~/.pyenv/versions/3.11.13/envs/metrics/bin/python -m unittest tests/test_baselines.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import bench_baselines as BB  # noqa: E402
from eval import arkit_upsampling as ARKIT  # noqa: E402
from eval import protocols as P  # noqa: E402
from eval import vda_benchmark as VB  # noqa: E402
from eval.baselines import arms as A  # noqa: E402
from eval.baselines import record as R  # noqa: E402

TOL = {"relative": 0.02, "last_digit_units": 2}


def _target(
    published="0.100", scale=1, gate=True, dataset="bonn", protocol="published"
):
    return {
        "id": f"{dataset}_{protocol}_{published}",
        "source": "test",
        "published": published,
        "scale": scale,
        "dataset": dataset,
        "protocol": protocol,
        "metric": "abs_rel",
        "gate": gate,
    }


def _record(*targets, status=R.PENDING):
    return {
        "tolerance": TOL,
        "arms": {
            "fake": {
                "status": status,
                "status_note": "",
                "targets": list(targets),
                "runs": [],
            }
        },
    }


def _verified_entry():
    """An arm entry the gate accepts: one gating target, measured within
    tolerance by one identifiable code state (status is recomputed, never
    trusted)."""
    t = {
        **_target("0.100"),
        "measured": 0.1,
        "within_tolerance": True,
        "measured_commit": "abc1234",
    }
    return {"status": R.VERIFIED, "status_note": "", "targets": [t], "runs": []}


class ToleranceTest(unittest.TestCase):
    def test_larger_of_relative_and_last_digit(self):
        # 2% of 0.944 beats two units of the third decimal
        self.assertAlmostEqual(R.tolerance("0.944", TOL), 0.01888)
        # two units of the third decimal beat 2% of 0.053
        self.assertAlmostEqual(R.tolerance("0.053", TOL), 0.002)
        # the last digit is read off the string: "0.570" has three decimals
        self.assertAlmostEqual(R.tolerance("0.570", TOL), 0.0114)
        self.assertAlmostEqual(R.tolerance("5.1", TOL), 0.2)

    def test_within_converts_our_unit_to_the_printed_one(self):
        pct = _target("5.1", scale=100)
        self.assertTrue(R.within(pct, 0.0529, TOL))  # 5.29 vs 5.1 +- 0.2
        self.assertFalse(R.within(pct, 0.0535, TOL))
        self.assertFalse(R.within(pct, float("nan"), TOL))

    def test_boundary_is_inside(self):
        self.assertTrue(R.within(_target("0.053"), 0.055, TOL))


class GateTest(unittest.TestCase):
    def test_unverified_arm_runs_only_its_paper_settings(self):
        rec = _record(_target(dataset="sintel", protocol="published"))
        R.require_allowed(rec, "fake", [("sintel", "published")])
        for use in [
            ("sintel", "sparse_aligned"),
            ("sintel", "metric"),
            ("kitti", "published"),
            ("spot", "metric"),
        ]:
            with self.assertRaises(R.GateError):
                R.require_allowed(rec, "fake", [("sintel", "published"), use])

    def test_failed_arm_is_as_closed_as_a_pending_one(self):
        rec = _record(_target(dataset="sintel"), status=R.FAILED)
        with self.assertRaises(R.GateError):
            R.require_allowed(rec, "fake", [("kitti", "published")])

    def test_verified_arm_is_open(self):
        rec = {"tolerance": TOL, "arms": {"fake": _verified_entry()}}
        R.require_allowed(
            rec, "fake", [("kitti", "sparse_aligned"), ("spot", "metric")]
        )

    def test_target_without_dataset_authorises_nothing(self):
        rec = _record(_target(dataset=None, gate=False))
        self.assertEqual(R.paper_uses(rec["arms"]["fake"]), set())

    def test_build_arm_raises_before_any_model_is_built(self):
        # every arm of the real record is unverified; no weights are touched
        rec = R.load()
        for name in A.ARMS:
            if rec["arms"][name]["status"] == R.VERIFIED:
                continue
            with self.assertRaises(R.GateError):
                A.build_arm(
                    name, torch.device("cpu"), [("kitti", "sparse_aligned")], rec
                )
        with self.assertRaises(KeyError):
            A.build_arm("nope", torch.device("cpu"), [("kitti", "published")], rec)
        with self.assertRaises(ValueError):
            A.build_arm("vda", torch.device("cpu"), [], rec)


class StatusTest(unittest.TestCase):
    def setUp(self):
        self.a = _target("0.100")
        self.b = _target("0.900")
        self.info = _target("0.500", gate=False)
        self.rec = _record(self.a, self.b, self.info)

    def _apply(self, **measured):
        ids = {"a": self.a["id"], "b": self.b["id"], "info": self.info["id"]}
        return R.apply_measurements(
            self.rec,
            "fake",
            {ids[k]: v for k, v in measured.items()},
            {"job_id": "1", "commit": "abc1234"},
        )

    def test_verified_needs_every_gating_target(self):
        self.assertEqual(self._apply(a=0.1005), R.PENDING)
        self.assertEqual(self._apply(b=0.899), R.VERIFIED)
        self.assertEqual(len(self.rec["arms"]["fake"]["runs"]), 2)

    def test_one_gating_miss_fails_the_arm(self):
        self.assertEqual(self._apply(a=0.1005, b=0.80), R.FAILED)
        # and a later run that fixes it verifies
        self.assertEqual(self._apply(b=0.90), R.VERIFIED)

    def test_non_gating_miss_does_not_fail(self):
        self.assertEqual(self._apply(a=0.1, b=0.9, info=0.1), R.VERIFIED)
        self.assertFalse(self.info["within_tolerance"])

    def test_verified_needs_all_gating_targets_from_the_same_code(self):
        ids = {"a": self.a["id"], "b": self.b["id"]}
        R.apply_measurements(self.rec, "fake", {ids["a"]: 0.1}, {"commit": "c1"})
        # the other half measured by different code: not verified
        self.assertEqual(
            R.apply_measurements(self.rec, "fake", {ids["b"]: 0.9}, {"commit": "c2"}),
            R.PENDING,
        )
        # re-measured by the same code: verified
        self.assertEqual(
            R.apply_measurements(self.rec, "fake", {ids["a"]: 0.1}, {"commit": "c2"}),
            R.VERIFIED,
        )

    def test_unknown_target_id_raises(self):
        with self.assertRaises(KeyError):
            R.apply_measurements(self.rec, "fake", {"typo": 1.0}, {})


class RecordFileTest(unittest.TestCase):
    """The checked-in record is well-formed and claims nothing unmeasured."""

    def test_schema_and_no_unmeasured_verification(self):
        rec = R.load()
        self.assertEqual(set(rec["arms"]), set(A.ARMS))
        for name, entry in rec["arms"].items():
            self.assertIn(entry["status"], (R.PENDING, R.VERIFIED, R.FAILED), name)
            ids = [t["id"] for t in entry["targets"]]
            self.assertEqual(len(ids), len(set(ids)), name)
            gating = [t for t in entry["targets"] if t["gate"]]
            self.assertTrue(gating, f"{name} has no gating target")
            for t in entry["targets"]:
                float(t["published"])
                self.assertTrue(t["source"], t["id"])
                if t["gate"]:
                    self.assertIsNotNone(t["dataset"], f"{name}/{t['id']}")
                else:
                    self.assertTrue(t["why_not_gating"], f"{name}/{t['id']}")
            if entry["status"] == R.VERIFIED:
                self.assertTrue(entry["runs"], name)
                self.assertTrue(all(t.get("within_tolerance") for t in gating), name)
            # the stored status is what the stored measurements support
            # the stored status is what a recompute from `measured` gives
            self.assertEqual(
                R.computed_status(entry, rec["tolerance"]), entry["status"], name
            )
            for t in entry["targets"]:
                if t.get("measured") is not None:
                    self.assertEqual(
                        R.within(t, t["measured"], rec["tolerance"]),
                        t["within_tolerance"],
                        f"{name}/{t['id']}",
                    )


def _gt(S=4, H=12, W=16, seed=0):
    rng = np.random.default_rng(seed)
    gt = rng.uniform(1.0, 5.0, size=(S, H, W)).astype(np.float32)
    gt[rng.uniform(size=gt.shape) < 0.1] = 0.0
    return gt


class _FakeArm:
    """Returns an affine function of the true disparity at half resolution,
    so `published` must score ~0 after registration and alignment."""

    def __init__(self, gt_of, output="disparity"):
        self.info = A.ArmInfo("fake", output, causal=False, prompted=False)
        self.gt_of = gt_of
        self.calls = []

    def predict(self, frames, prompt=None):
        self.calls.append(frames.shape)
        depth = self.gt_of(frames)
        out = 2.0 / depth + 0.1 if self.info.output == "disparity" else depth
        return np.stack(
            [
                cv2.resize(o, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
                for o in out
            ]
        ).astype(np.float32)


def _fake_bonn_tree(root: Path, n_seq=2, S=3):
    """A Bonn-shaped tree (480x640, depth factor 5000) whose RGB red channel
    encodes the depth plane, so a fake arm can 'predict' from the frames."""
    H, W = 480, 640
    entries = []
    for q in range(n_seq):
        frames = []
        for i in range(S):
            level = 40 + 30 * q + 10 * i  # red value; depth = level / 40 m
            rgb = np.zeros((H, W, 3), np.uint8)
            rgb[..., 0] = level
            rgb[: H // 2, :, 0] += 40  # two depth planes per frame
            depth = (rgb[..., 0].astype(np.float32) / 40.0 * 5000).astype(np.uint16)
            d = root / "bonn" / f"seq{q}"
            (d / "rgb").mkdir(parents=True, exist_ok=True)
            (d / "depth").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / "rgb" / f"{i}.png"), rgb[..., ::-1])
            cv2.imwrite(str(d / "depth" / f"{i}.png"), depth)
            frames.append(
                {
                    "image": f"seq{q}/rgb/{i}.png",
                    "gt_depth": f"seq{q}/depth/{i}.png",
                    "factor": 5000.0,
                }
            )
        entries.append({f"seq{q}": frames})
    with open(root / "bonn" / "bonn_video.json", "w") as f:
        json.dump({"bonn": entries}, f)


def _depth_from_red(frames):
    return frames[..., 0].astype(np.float32) / 40.0


class RunnerPlumbingTest(unittest.TestCase):
    def test_video_dataset_reaches_every_target_through_our_scoring(self):
        targets = [
            {
                **_target(dataset="bonn", protocol="published"),
                "id": "pub",
                "metric": "abs_rel",
            },
            {
                **_target(dataset="bonn", protocol="published"),
                "id": "pub80",
                "metric": "abs_rel",
                "max_depth": 80.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            arm = _FakeArm(_depth_from_red)
            measured, rows = BB.run_video_dataset(arm, "bonn", targets, Path(tmp), 0)
        self.assertEqual(arm.calls, [(3, 480, 640, 3)] * 2)  # raw frames, one pass
        self.assertEqual(len(rows), 2)
        self.assertLess(measured["pub"], 1e-3)
        self.assertLess(measured["pub80"], 1e-3)
        self.assertEqual(
            set(rows[0]),
            {
                "dataset",
                "sequence",
                "frames",
                "published@10",
                "published@80",
            },
        )

    def test_max_sequences_caps_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            arm = _FakeArm(_depth_from_red)
            _, rows = BB.run_video_dataset(
                arm, "bonn", [{**_target(), "id": "pub"}], Path(tmp), 1
            )
        self.assertEqual(len(rows), 1)

    def test_metric_protocol_needs_a_metric_arm(self):
        gt = _gt()
        rel = _FakeArm(None, "disparity")
        with self.assertRaises(ValueError):
            BB.score_main(rel, gt, gt, {("metric", 10.0)})
        met = _FakeArm(None, "depth")
        out = BB.score_main(met, np.where(gt > 0, gt, 1.0), gt, {("metric", 10.0)})
        self.assertLess(out[("metric", 10.0)]["abs_rel"], 1e-6)

    def test_uncropped_frames_must_match_the_uncropped_gt_size(self):
        seq = VB.Sequence("scannet", "s", [], rgb_uncropped=True)
        spec = VB.SPECS["scannet"]  # crop [8:-8, 11:-11] of a 480x640 frame -> 464x618
        pred = np.zeros((2, 480, 640), np.float32)
        self.assertEqual(
            BB.register_to_gt(pred, seq, spec, (480, 640), (464, 618)).shape,
            (2, 464, 618),
        )
        with self.assertRaises(
            ValueError
        ):  # a 968x1296 export: the crop would mean other pixels
            BB.register_to_gt(
                np.zeros((2, 968, 1296), np.float32), seq, spec, (968, 1296), (464, 618)
            )

    def test_uncropped_manifest_is_fed_whole_and_cropped_after(self):
        """ScanNet's TAE clips: every model sees the whole 480x640 frame, the
        sparse source holds GT only inside the scored region, and a
        prediction comes back cropped exactly onto the GT grid."""
        spec = VB.SPECS["scannet"]  # crop [8:-8, 11:-11]
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i in range(2):
                rgb = np.zeros((480, 640, 3), np.uint8)
                rgb[..., 0] = np.arange(640) % 256  # column index in red
                depth = np.full((480, 640), 2000, np.uint16)  # 2 m at factor 1000
                ip, dp = Path(tmp) / f"{i}.png", Path(tmp) / f"{i}_d.png"
                Image.fromarray(rgb).save(ip)
                cv2.imwrite(str(dp), depth)
                K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
                frames.append(VB.Frame(ip, dp, 1000.0, K, np.eye(4)))
            seq = VB.Sequence("scannet", "s", frames, rgb_uncropped=True)
            gt = VB.gt_stack(seq, spec)
            self.assertEqual(gt.shape, (2, 464, 618))
            views = VB.build_views(seq, spec, gt, 518, torch.device("cpu"))
            v = views[0]
            self.assertEqual(v["gt_box"], (8, 11, 480, 640))
            h, w = v["img"].shape[-2:]
            # 640x480 -> long side 518 -> each side to the nearest multiple of 14
            self.assertEqual((h, w), (392, 518))
            d = v["depthmap"][0].numpy()
            self.assertEqual(d[0].max(), 0.0)  # the frame's top rows: outside the GT
            self.assertGreater(d[h // 2, w // 2], 0.0)
            # a map holding each frame column's index comes back cropped by 11
            cols = np.tile(np.arange(640, dtype=np.float32), (2, 480, 1))
            at_gt = VB.model_to_gt(cols, (464, 618), v["gt_box"])
            np.testing.assert_allclose(at_gt[0, 0, [0, -1]], [11.0, 628.0])
            # the arm side: whole frames in, cropped by register_to_gt
            self.assertEqual(BB._bench_frames(seq, spec).shape, (2, 480, 640, 3))
            np.testing.assert_allclose(
                BB.register_to_gt(cols, seq, spec, (480, 640), (464, 618)), at_gt
            )

    def test_frame_count_mismatch_is_fatal(self):
        class Short(_FakeArm):
            def predict(self, frames, prompt=None):
                return super().predict(frames)[:-1]

        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            with self.assertRaises(ValueError):
                BB.run_video_dataset(
                    Short(_depth_from_red),
                    "bonn",
                    [{**_target(), "id": "pub"}],
                    Path(tmp),
                    0,
                )


class _FakePromptDA:
    def __init__(self):
        self.seen = []

    def predict(self, image, prompt):
        self.seen.append((tuple(image.shape), tuple(prompt.shape), float(image.max())))
        return torch.nn.functional.interpolate(prompt, image.shape[-2:], mode="nearest")


def _bare(cls, info, **attrs):
    arm = cls.__new__(cls)
    arm.info = info
    for k, v in attrs.items():
        setattr(arm, k, v)
    return arm


class AdapterContractTest(unittest.TestCase):
    def test_rgb_only_arms_refuse_sparse_depth(self):
        frames = np.zeros((2, 28, 28, 3), np.uint8)
        prompt = (np.ones((2, 28, 28), np.float32), np.ones((2, 28, 28), bool))
        for cls, name in [(A.VDAArm, "vda"), (A.OVDAArm, "ovda"), (A.DAVArm, "dav")]:
            arm = _bare(cls, A.ArmInfo(name, "disparity", False, False), model=None)
            with self.assertRaises(ValueError, msg=name):
                arm.predict(frames, prompt)

    def test_frames_must_be_uint8_rgb(self):
        arm = _bare(A.VDAArm, A.ArmInfo("vda", "disparity", False, False), model=None)
        with self.assertRaises(ValueError):
            arm.predict(np.zeros((2, 28, 28, 3), np.float32))
        with self.assertRaises(ValueError):
            arm.predict(np.zeros((28, 28, 3), np.uint8))

    def test_promptda_uses_upstream_input_sizing(self):
        fake = _FakePromptDA()
        arm = _bare(
            A.PromptDAArm,
            A.ArmInfo("promptda", "depth", True, True),
            model=fake,
            device=torch.device("cpu"),
        )
        frames = np.full((2, 30, 45, 3), 255, np.uint8)
        depth = np.full((2, 6, 8), 2.0, np.float32)
        valid = np.ones((2, 6, 8), bool)
        valid[:, 0, 0] = False  # a hole: must be infilled, not passed as 0
        depth[:, 0, 0] = 0.0
        out = arm.predict(frames, (depth, valid))
        self.assertEqual(out.shape, (2, 28, 42))  # model resolution
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, 2.0))
        # image at 28x42 (floor to 14) in [0,1]; prompt at its own resolution
        self.assertEqual(fake.seen[0][0], (1, 3, 28, 42))
        self.assertEqual(fake.seen[0][1], (1, 1, 6, 8))
        self.assertAlmostEqual(fake.seen[0][2], 1.0)
        with self.assertRaises(ValueError):
            arm.predict(frames)
        # the long side is capped at 1008 first, as upstream's load_image
        big = np.zeros((1, 1440, 1920, 3), np.uint8)
        arm.predict(big, (depth[:1], valid[:1]))
        self.assertEqual(fake.seen[-1][0], (1, 3, 756, 1008))

    def test_dav_averages_an_ensemble_of_seeded_passes(self):
        import types

        class Pipe:
            def __init__(self):
                self.seeds = []

            def __call__(self, image, **kw):
                seed = int(torch.randint(0, 10**6, (1,)))  # follows manual_seed
                self.seeds.append(seed)
                n = image.shape[0]
                return types.SimpleNamespace(
                    disparity=np.full((n, 64, 96), float(len(self.seeds)), np.float32)
                )

        with A._vendored(A.THIRD_PARTY / "depth_any_video"):
            spec = importlib.util.spec_from_file_location(
                "dav_img_utils2",
                A.THIRD_PARTY / "depth_any_video" / "dav" / "utils" / "img_utils.py",
            )
            img_utils = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(img_utils)
        pipe = Pipe()
        arm = _bare(
            A.DAVArm,
            A.ArmInfo("dav", "disparity", False, False),
            img_utils=img_utils,
            pipe=pipe,
            device=torch.device("cpu"),
        )
        state = torch.random.get_rng_state()
        out = arm.predict(np.zeros((2, 64, 96, 3), np.uint8))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(len(pipe.seeds), A.DAVArm.ENSEMBLE)
        np.testing.assert_allclose(out, (A.DAVArm.ENSEMBLE + 1) / 2)  # mean of 1..20
        first = list(pipe.seeds)
        arm.predict(np.zeros((2, 64, 96, 3), np.uint8))
        self.assertEqual(pipe.seeds[A.DAVArm.ENSEMBLE :], first)  # same seeds each call
        self.assertEqual(len(set(first)), A.DAVArm.ENSEMBLE)

    def test_dav_pads_so_every_input_frame_and_pixel_is_predicted(self):
        """A fake pipeline with upstream's output contract (dav_pipeline.py):
        one window returns every frame; a longer clip returns only the frames
        strictly between the first and last key frame. Each frame carries its
        index, so the output must come back registered to the input."""
        import types

        def upstream_keys(m):
            keys = []
            for i in range(0, m, 12):
                if i + 17 >= m or len(keys) >= 32:
                    break
                keys += [i, i + 17]
            return keys

        class Pipe:
            def __call__(self, image, num_frames, **kw):
                disp = image[:, 0].cpu().numpy()  # (M, H, W), frame index / 255
                m = len(disp)
                if m > num_frames:
                    keys = upstream_keys(m)
                    disp = disp[keys[0] + 1 : keys[-1]]
                return types.SimpleNamespace(disparity=disp)

        with A._vendored(A.THIRD_PARTY / "depth_any_video"):
            spec = importlib.util.spec_from_file_location(
                "dav_img_utils",
                A.THIRD_PARTY / "depth_any_video" / "dav" / "utils" / "img_utils.py",
            )
            img_utils = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(img_utils)
        arm = _bare(
            A.DAVArm,
            A.ArmInfo("dav", "disparity", False, False),
            img_utils=img_utils,
            pipe=Pipe(),
            device=torch.device("cpu"),
        )
        arm.ENSEMBLE = 1
        for n, (h, w) in [
            (5, (64, 96)),
            (33, (40, 70)),
            (110, (40, 70)),
            (192, (40, 70)),
        ]:
            frames = np.zeros((n, h, w, 3), np.uint8)
            frames[..., 0] = np.arange(n, dtype=np.uint8)[:, None, None]
            frames[:, 0, 0, 0] = (
                250  # a marker pixel: must stay top-left after unpadding
            )
            out = arm.predict(frames)
            self.assertEqual(out.shape, (n, h, w), n)
            np.testing.assert_allclose(out[:, 5, 5], np.arange(n) / 255.0, atol=1e-6)
            np.testing.assert_allclose(out[:, 0, 0], 250 / 255.0, atol=1e-6)
        self.assertEqual(A.DAVArm.temporal_padding(32), (0, 0))
        with self.assertRaises(ValueError):  # beyond 32 key frames
            A.DAVArm.temporal_padding(260)


class MetricVDAInputTest(unittest.TestCase):
    """Metric-VDA runs unshrunk, with SDPA attention (arms.VDAArm)."""

    def test_unshrunk_size_lands_on_518_through_the_shipped_shrink(self):
        for h, w in [(374, 1242), (375, 1242), (352, 1216), (436, 1024), (100, 1000)]:
            size = A.unshrunk_input_size(h, w)
            ratio = max(h, w) / min(h, w)
            # infer_video_depth's own formula, verbatim
            shrunk = round(int(size * 1.777 / ratio) / 14) * 14
            self.assertEqual(shrunk, 518, (h, w))
        self.assertEqual(A.unshrunk_input_size(480, 640), 518)  # 4:3: no shrink

    def test_sdpa_attention_matches_the_vendored_attention(self):
        path = (
            A.THIRD_PARTY
            / "video_depth_anything"
            / "video_depth_anything"
            / "dinov2_layers"
            / "attention.py"
        )
        spec = importlib.util.spec_from_file_location("vda_attention", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        torch.manual_seed(0)
        ref = mod.MemEffAttention(64, num_heads=4, qkv_bias=True).eval()
        new = mod.MemEffAttention(64, num_heads=4, qkv_bias=True).eval()
        new.load_state_dict(ref.state_dict())
        A._sdpa_attention(new)
        x = torch.randn(2, 37, 64)
        with torch.no_grad():
            torch.testing.assert_close(new(x), ref(x), rtol=1e-5, atol=1e-5)
        # the class is untouched: the relative VDA arm keeps upstream's forward
        self.assertNotIn("forward", vars(ref))
        with self.assertRaises(ValueError):
            new(x, attn_bias=torch.zeros(1))


class VendoredImportTest(unittest.TestCase):
    def test_vendored_context_leaves_no_trace(self):
        marker = object()
        sys.modules["utils"] = marker  # something the process already had
        path_before = list(sys.path)
        try:
            with A._vendored(A.THIRD_PARTY / "video_depth_anything", "utils"):
                import utils.util as vendored_util
            self.assertTrue(hasattr(vendored_util, "compute_scale_and_shift"))
            self.assertIs(sys.modules["utils"], marker)
            self.assertNotIn("utils.util", sys.modules)
            self.assertEqual(sys.path, path_before)
        finally:
            del sys.modules["utils"]
        with self.assertRaises(FileNotFoundError):
            with A._vendored(A.THIRD_PARTY / "no_such_repo"):
                pass

    @unittest.skipUnless(
        importlib.util.find_spec("easydict"), "needs easydict (see module docstring)"
    )
    def test_vendored_models_build_from_their_own_code(self):
        # the process may already have its own `utils` / `models` (croco puts
        # a `models` package on sys.path): they must come back untouched
        def generic():
            return {
                k: v
                for k, v in sys.modules.items()
                if k.split(".")[0] in ("utils", "models")
            }

        before = generic()
        vda = A._vda_class()(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384]
        )
        self.assertTrue(hasattr(vda, "infer_video_depth"))
        import yaml

        with open(A._OVDA_ROOT / "configs" / "oVDA_c16.yaml") as f:
            ovda = A._ovda_class()(**yaml.safe_load(f)["net"])
        self.assertEqual(ovda.cache_size, 16)
        self.assertEqual(generic(), before)


def _png(arr) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


class ArkitUpsamplingTest(unittest.TestCase):
    def _zip(self, root: Path, vid="123", n=2):
        (root / "Validation").mkdir(parents=True)
        with zipfile.ZipFile(root / "Validation" / f"{vid}.zip", "w") as zf:
            for i in range(n):
                rgb = np.zeros((1440, 1920, 3), np.uint8)
                rgb[:100, :100, 2] = 255  # BGR on disk: a RED top-left block
                gt = np.full((1440, 1920), 2000, np.uint16)
                gt[:10] = 0  # no laser return
                low = np.full((192, 256), 2100, np.uint16)
                zf.writestr(f"{vid}/wide/{vid}_{i}.000.png", _png(rgb))
                zf.writestr(f"{vid}/highres_depth/{vid}_{i}.000.png", _png(gt))
                zf.writestr(f"{vid}/lowres_depth/{vid}_{i}.000.png", _png(low))
        with open(root / "metadata.csv", "w") as f:
            f.write(f"video_id,visit_id,sky_direction,fold\n{vid},NA,Left,Validation\n")

    def test_samples_are_resized_rotated_and_in_metres(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._zip(root)
            sky = ARKIT.sky_directions(root)
            (zp,) = ARKIT.videos(root)
            got = list(ARKIT.samples(zp, sky[zp.stem]))
        self.assertEqual([s.name for s in got], ["123_0.000", "123_1.000"])
        s = got[0]
        # RGB as stored (1440x1920), rotated clockwise ("Left") -> portrait
        self.assertEqual(s.rgb.shape, (1920, 1440, 3))
        self.assertEqual(s.prompt.shape, (256, 192))  # the prompt keeps its size
        self.assertEqual(s.rgb[0, -1].tolist(), [255, 0, 0])  # RGB, block now top-right
        self.assertAlmostEqual(float(s.prompt.max()), 2.1, places=5)
        gt = s.gt_at(ARKIT.SIZES["arkit_upsampling_384"])
        self.assertEqual(gt.shape, (512, 384))  # 384x512, then rotated
        self.assertEqual(
            s.gt_at(ARKIT.SIZES["arkit_upsampling_1440"]).shape, (1920, 1440)
        )
        self.assertAlmostEqual(float(gt.max()), 2.0)
        l1, rmse = ARKIT.l1_rmse(np.full_like(gt, 2.1), gt)
        self.assertAlmostEqual(l1, 0.1, places=5)  # holes (gt == 0) are not scored
        self.assertAlmostEqual(rmse, 0.1, places=5)

    def test_runner_scores_one_prediction_at_every_size(self):
        class Copy:  # "predicts" the prompt at its own (low) resolution
            info = A.ArmInfo("promptda", "depth", True, True)
            calls = 0

            def predict(self, frames, prompt):
                depth, valid = prompt
                self.calls += 1
                self.valid_all = bool(valid.all())
                self.frame_shape = frames.shape
                return depth

        targets = [
            {"id": "l1_384", "metric": "l1", "dataset": "arkit_upsampling_384"},
            {"id": "rmse_384", "metric": "rmse", "dataset": "arkit_upsampling_384"},
            {"id": "l1_1440", "metric": "l1", "dataset": "arkit_upsampling_1440"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            self._zip(Path(tmp))
            arm = Copy()
            measured, rows = BB.run_arkit(arm, targets, Path(tmp), 0)
        self.assertEqual(arm.calls, 2)  # one inference per frame, not per size
        self.assertEqual(arm.frame_shape, (1, 1920, 1440, 3))  # the stored frame
        self.assertEqual(len(rows), 4)  # 2 frames x 2 evaluated sizes
        self.assertTrue(arm.valid_all)
        for key in ("l1_384", "rmse_384", "l1_1440"):
            self.assertAlmostEqual(measured[key], 0.1, places=5)

    def test_missing_tree_names_the_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ARKIT.videos(Path(tmp))


class OurProtocolsForBaselinesTest(unittest.TestCase):
    def setUp(self):
        # CPU plumbing tests; a real benchmark refuses a non-CUDA device
        self._cuda = BB.REQUIRE_CUDA
        BB.REQUIRE_CUDA = False

    def tearDown(self):
        BB.REQUIRE_CUDA = self._cuda

    """Step 5: a verified arm under the benchmark's own protocols."""

    def test_sparse_fit_in_native_disparity_recovers_the_affine(self):
        gt = _gt()
        depth = np.where(gt > 0, gt, 1.0)
        disp = 3.0 / depth + 0.2  # an affine-invariant disparity model
        mask = np.zeros_like(gt, bool)
        mask[:, ::3, ::4] = True
        m = P.sparse_aligned_metrics(
            disp, depth, mask, disp, mask, gt, 10.0, native_disparity=True
        )
        self.assertLess(m.abs_rel, 1e-5)
        wrong = P.sparse_aligned_metrics(
            disp, depth, mask, disp, mask, gt, 10.0
        )  # fitted as if depth
        self.assertGreater(wrong.abs_rel, 0.1)

    def test_non_finite_disparity_pixel_scores_as_an_error(self):
        gt = _gt()
        depth = np.where(gt > 0, gt, 1.0)
        disp = (1.0 / depth).astype(np.float32)
        mask = np.zeros_like(gt, bool)
        mask[:, ::3, ::4] = True
        clean = P.sparse_aligned_metrics(
            disp, depth, mask, disp, mask, gt, 10.0, native_disparity=True
        )
        disp[0, 5, 5] = np.nan
        gt[0, 5, 5] = 2.0
        mask[0, 5, 5] = False
        bad = P.sparse_aligned_metrics(
            disp, depth, mask, disp, mask, gt, 10.0, native_disparity=True
        )
        # that pixel is scored at max_depth: AbsRel (10 - 2) / 2 = 4 on one pixel of one frame
        self.assertGreater(bad.abs_rel, clean.abs_rel + 3.0 / gt[0].size / 4)

    def test_published_uses_the_gt_grid_prediction_when_given(self):
        import bench_eval as BE

        gt = _gt(S=1, H=24, W=32)
        depth = np.where(gt > 0, gt, 1.0).astype(np.float32)
        views = [
            {
                "img": torch.zeros(1, 3, 12, 16),
                "sparse_depth": torch.ones(1, 12, 16),
                "sparse_depth_mask": torch.zeros(
                    1, 12, 16, dtype=torch.bool
                ).index_fill_(1, torch.tensor([0, 1]), True),
            }
        ]
        coarse = cv2.resize(depth[0], (16, 12), interpolation=cv2.INTER_NEAREST)[None]
        spec, seq = VB.SPECS["bonn"], VB.Sequence("bonn", "s", [])
        pred = BE.Prediction(
            coarse,
            np.zeros_like(coarse),
            np.zeros((1, 3, 4)),
            np.zeros((1, 3, 3)),
            at_gt=depth,
        )
        row, _ = BE.score_sequence(spec, seq, gt, views, pred, "offline", 0.05, 0.05)
        self.assertIsNone(row["sensor"])  # a draw from the GT
        fed = BE.score_sequence(
            spec, seq, gt, views, pred, "offline", 0.05, 0.05, "points"
        )[0]
        self.assertEqual(fed["sensor"], "points")
        self.assertLess(
            row["metric"]["abs_rel"], 1e-6
        )  # the GT-grid copy was used, not the upsampled coarse one
        wrong = BE.Prediction(
            coarse,
            np.zeros_like(coarse),
            np.zeros((1, 3, 4)),
            np.zeros((1, 3, 3)),
            at_gt=coarse,
        )
        with self.assertRaises(ValueError):
            BE.score_sequence(spec, seq, gt, views, wrong, "offline", 0.05, 0.05)

    def test_score_sequence_reads_a_disparity_prediction_as_such(self):
        import bench_eval as BE

        gt = _gt(S=2, H=24, W=32)
        depth = np.where(gt > 0, gt, 1.0).astype(np.float32)
        views = [
            {
                "img": torch.zeros(1, 3, 24, 32),
                "sparse_depth": torch.from_numpy(depth[i])[None],
                "sparse_depth_mask": torch.from_numpy(
                    np.indices((24, 32)).sum(0) % 5 == 0
                )[None],
            }
            for i in range(2)
        ]
        spec = VB.SPECS["bonn"]
        seq = VB.Sequence("bonn", "s", [])
        disp = BE.Prediction(
            (2.0 / depth + 0.1).astype(np.float32),
            np.zeros_like(depth),
            np.zeros((2, 3, 4)),
            np.zeros((2, 3, 3)),
            output="disparity",
        )
        row, aligned = BE.score_sequence(
            spec, seq, gt, views, disp, "offline", 0.05, 0.05
        )
        self.assertLess(row["published"]["abs_rel"], 1e-5)
        self.assertLess(row["sparse_aligned"]["abs_rel"], 1e-5)
        self.assertTrue(np.isnan(row["metric"]["abs_rel"]))  # no metric scale to score
        self.assertEqual(aligned.shape, gt.shape)
        asdepth = BE.Prediction(
            depth, np.zeros_like(depth), np.zeros((2, 3, 4)), np.zeros((2, 3, 3))
        )
        row2, _ = BE.score_sequence(spec, seq, gt, views, asdepth, "stream", 0.05, 0.05)
        self.assertLess(row2["metric"]["abs_rel"], 1e-6)

    def test_benchmark_runs_a_fake_arm_through_bench_eval(self):
        import argparse

        rec = R.load()
        rec["arms"]["fake"] = _verified_entry()
        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            rec_path = Path(tmp) / "rec.json"
            R.save(rec, rec_path)
            arm = _FakeArm(_depth_from_red)
            A.ARMS["fake"] = lambda device, record: arm
            try:
                args = argparse.Namespace(
                    allow_close=False,
                    predictions=None,
                    record=rec_path,
                    arm="fake",
                    device="cpu",
                    bench_root=Path(tmp),
                    out=Path(tmp) / "out",
                    datasets=["bonn"],
                    tae_datasets=[],
                    densities=[0.05, 0.4],
                    image_size=518,
                    patch_size=14,
                    seed=42,
                    overwrite=False,
                    max_sequences=0,
                    sensor=None,
                )
                BB.benchmark(args)
            finally:
                del A.ARMS["fake"]
            with open(Path(tmp) / "out" / "bench_fake" / "bench_results.json") as f:
                out = json.load(f)
        self.assertEqual(len(out["rows"]), 4)  # 2 sequences x 2 densities
        self.assertEqual(
            arm.calls, [(3, 480, 640, 3)] * 2
        )  # one inference per sequence, raw frames
        self.assertEqual(out["mode"], "offline")
        self.assertLess(
            out["aggregate"]["bonn/offline/d5/published_abs_rel"], 1e-3
        )  # GT-grid prediction: no model-res round trip (that gave 1.0e-3)
        self.assertLess(out["aggregate"]["bonn/offline/d5/published_abs_rel"], 3e-3)
        self.assertLess(
            out["aggregate"]["bonn/offline/d40/sparse_aligned_abs_rel"], 3e-3
        )
        self.assertTrue(np.isnan(out["aggregate"]["bonn/offline/d5/metric_abs_rel"]))
        self.assertGreater(out["aggregate"]["bonn/offline/d5/realized_density"], 0.0)

    def test_benchmark_hands_a_prompted_arm_each_draw(self):
        import argparse

        class Prompted(_FakeArm):
            def __init__(self):
                super().__init__(_depth_from_red, "depth")
                self.info = A.ArmInfo("fakep", "depth", True, True)
                self.prompts = []

            def predict(self, frames, prompt=None):
                if prompt is None:
                    raise ValueError("needs a prompt")
                depth, valid = prompt
                self.prompts.append(float(valid.mean()))
                return self.gt_of(frames)[:, ::2, ::2].astype(np.float32)

        rec = R.load()
        rec["arms"]["fakep"] = _verified_entry()
        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            rec_path = Path(tmp) / "rec.json"
            R.save(rec, rec_path)
            arm = Prompted()
            A.ARMS["fakep"] = lambda device, record: arm
            try:
                BB.benchmark(
                    argparse.Namespace(
                        allow_close=False,
                        predictions=None,
                        record=rec_path,
                        arm="fakep",
                        device="cpu",
                        bench_root=Path(tmp),
                        out=Path(tmp) / "out",
                        datasets=["bonn"],
                        tae_datasets=[],
                        densities=[0.05, 0.4],
                        image_size=518,
                        patch_size=14,
                        seed=42,
                        overwrite=False,
                        max_sequences=1,
                        sensor=None,
                    )
                )
            finally:
                del A.ARMS["fakep"]
        self.assertEqual(len(arm.prompts), 2)  # one inference PER DENSITY
        self.assertLess(
            arm.prompts[0], arm.prompts[1]
        )  # and the draw differs: 5% then 40%

    def test_benchmark_refuses_to_overwrite_results(self):
        import argparse

        rec = R.load()
        rec["arms"]["fake"] = _verified_entry()
        with tempfile.TemporaryDirectory() as tmp:
            _fake_bonn_tree(Path(tmp))
            rec_path = Path(tmp) / "rec.json"
            R.save(rec, rec_path)
            out = Path(tmp) / "out" / "bench_fake"
            out.mkdir(parents=True)
            (out / "bench_results.json").write_text("{}")
            arm = _FakeArm(_depth_from_red)
            A.ARMS["fake"] = lambda device, record: arm
            try:
                args = argparse.Namespace(
                    allow_close=False,
                    predictions=None,
                    record=rec_path,
                    arm="fake",
                    device="cpu",
                    bench_root=Path(tmp),
                    out=Path(tmp) / "out",
                    datasets=["bonn"],
                    tae_datasets=[],
                    densities=[0.05],
                    image_size=518,
                    patch_size=14,
                    seed=42,
                    max_sequences=1,
                    sensor=None,
                    overwrite=False,
                )
                with self.assertRaises(FileExistsError):
                    BB.benchmark(args)
                self.assertEqual(arm.calls, [])  # refused before any inference
                args.overwrite = True
                BB.benchmark(args)
            finally:
                del A.ARMS["fake"]
        self.assertEqual(len(arm.calls), 1)

    def test_benchmark_refuses_an_unverified_arm(self):
        import argparse

        rec = R.load()
        unverified = [a for a, e in rec["arms"].items() if e["status"] != R.VERIFIED]
        self.assertTrue(unverified)
        args = argparse.Namespace(
            allow_close=False,
            predictions=None,
            record=R.RECORD_PATH,
            arm=unverified[0],
            device="cpu",
            bench_root=BB.BENCH_ROOT,
            out=Path("/nonexistent"),
            datasets=["bonn"],
            tae_datasets=[],
            densities=[0.05],
            image_size=518,
            patch_size=14,
            seed=42,
            overwrite=False,
            max_sequences=1,
            sensor=None,
        )
        with self.assertRaises(R.GateError):
            BB.benchmark(args)


class SecondFullReviewTest(unittest.TestCase):
    def test_infinite_depth_is_an_error_in_published(self):
        gt = _gt()
        gt[gt == 0] = 2.0
        depth = gt.copy()
        clean, _ = P.published_metrics(P.as_disparity(depth, "depth"), gt, 10.0)
        for bad in (np.inf, -np.inf):
            d = depth.copy()
            d[0, 3, 3] = bad
            m, aligned = P.published_metrics(P.as_disparity(d, "depth"), gt, 10.0)
            self.assertAlmostEqual(float(aligned[0, 3, 3]), 10.0, places=4)
            self.assertLess(
                abs(m.abs_rel - clean.abs_rel), 0.05
            )  # the fit is not corrupted

    def test_gate_needs_an_identifiable_single_code_state(self):
        t = _target("0.100")
        for commit in (None, "unknown", "e4a9013+dirty"):
            rec = _record(dict(t))
            R.apply_measurements(rec, "fake", {t["id"]: 0.1}, {"commit": commit})
            self.assertEqual(rec["arms"]["fake"]["status"], R.PENDING, commit)
        rec = _record(dict(t))
        R.apply_measurements(
            rec, "fake", {t["id"]: 0.1}, {"commit": "abc1234+deadbeef"}
        )
        self.assertEqual(rec["arms"]["fake"]["status"], R.VERIFIED)
        # a hand-typed `verified` does not open the gate
        rec2 = _record(dict(t), status=R.VERIFIED)
        with self.assertRaises(R.GateError):
            R.require_allowed(rec2, "fake", [("kitti", "sparse_aligned")])

    def test_tae_vda_drops_bad_pose_pairs_outside_parity(self):
        S = 4
        depth = np.ones((S, 6, 8), np.float32) * 2.0
        K = [np.array([[4.0, 0, 4], [0, 4.0, 3], [0, 0, 1]])] * S
        poses = [np.eye(4) for _ in range(S)]
        poses[2] = np.full((4, 4), np.nan)
        self.assertEqual(P.tae_vda(depth, K, poses, device="cpu"), 0.0)
        self.assertEqual(
            P.tae_vda(depth, K, poses, device="cpu", bad_pose_pairs_score_zero=False),
            0.0,
        )
        allbad = [np.full((4, 4), np.nan)] * S
        self.assertTrue(
            np.isnan(
                P.tae_vda(
                    depth, K, allbad, device="cpu", bad_pose_pairs_score_zero=False
                )
            )
        )

    def test_reproduce_only_trees_are_not_benchmark_datasets(self):
        import bench_eval as BE

        for d in BE.REPRODUCE_ONLY:
            with self.assertRaises(ValueError):
                BE.BenchmarkCfg(datasets=(d,)).validate()


class FinalReviewFixesTest(unittest.TestCase):
    def test_nan_prediction_is_an_error_in_published_and_depth_sparse_fit(self):
        gt = _gt()
        gt[gt == 0] = 2.0
        disp = 1.0 / gt
        clean, _ = P.published_metrics(disp, gt, 10.0)
        bad_disp = disp.copy()
        bad_disp[0, 3, 3] = np.nan
        bad, aligned = P.published_metrics(bad_disp, gt, 10.0)
        self.assertAlmostEqual(
            float(aligned[0, 3, 3]), 10.0, places=4
        )  # max_depth: an error
        self.assertGreater(bad.abs_rel, clean.abs_rel)
        depth = gt.copy()
        depth[0, 3, 3] = np.nan
        mask = np.zeros_like(gt, bool)
        mask[:, ::3, ::4] = True
        mask[0, 3, 3] = False
        m = P.sparse_aligned_metrics(depth, gt, mask, depth, mask, gt, 10.0)
        self.assertGreater(
            m.abs_rel, 0.5 / gt[0].size / gt.shape[0]
        )  # scored at 1e-3 m

    def test_promptda_frame_without_prompt_gives_nan_not_exit(self):
        fake = _FakePromptDA()
        arm = _bare(
            A.PromptDAArm,
            A.ArmInfo("promptda", "depth", True, True),
            model=fake,
            device=torch.device("cpu"),
        )
        frames = np.full((2, 28, 28, 3), 128, np.uint8)
        depth = np.full((2, 6, 8), 2.0, np.float32)
        valid = np.ones((2, 6, 8), bool)
        valid[1] = False
        out = arm.predict(frames, (depth, valid))
        self.assertTrue(np.isfinite(out[0]).all())
        self.assertTrue(np.isnan(out[1]).all())
        self.assertEqual(len(fake.seen), 1)

    def test_tae_manifest_only_required_for_datasets_that_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "kitti").mkdir()
            (Path(tmp) / "kitti" / "kitti_video.json").write_text("{}")
            self.assertEqual(
                VB.bench_root_ok(Path(tmp), ("kitti",), ("kitti", "scannet")), []
            )
            self.assertIn(
                "scannet/tae", VB.bench_root_ok(Path(tmp), ("scannet",), ("scannet",))
            )


class BenchmarkSettingsTest(unittest.TestCase):
    def test_baseline_cli_defaults_match_benchmark_cfg(self):
        import bench_eval as BE

        cfg = BE.BenchmarkCfg()
        import argparse

        orig = argparse.ArgumentParser.parse_args
        try:
            argparse.ArgumentParser.parse_args = lambda self, *a, **k: orig(
                self, ["benchmark", "--arm", "vda"]
            )
            captured = {}
            real_benchmark = BB.benchmark
            BB.benchmark = lambda args: captured.update(vars(args))
            BB.main()
        finally:
            argparse.ArgumentParser.parse_args = orig
            BB.benchmark = real_benchmark
        self.assertEqual(captured["seed"], cfg.seed)
        self.assertEqual(captured["patch_size"], cfg.patch_size)
        self.assertEqual(captured["image_size"], cfg.image_size)
        self.assertEqual(list(captured["datasets"]), list(cfg.datasets))

    def test_tae_window_slices_every_field(self):
        import bench_eval as BE

        S = 192
        spec = VB.SPECS["scannet"]
        seq = VB.Sequence("scannet", "s", list(range(S)))
        gt = np.arange(S, dtype=np.float32)[:, None, None] * np.ones(
            (S, 2, 2), np.float32
        )
        pred = BE.Prediction(
            gt.copy(),
            gt.copy(),
            np.zeros((S, 3, 4)),
            np.zeros((S, 3, 3)),
            at_gt=gt.copy(),
        )
        win, wgt, wp = BE.tae_window(spec, seq, gt, pred)
        lo, hi = spec.tae_range
        self.assertEqual(
            (len(win.frames), len(wgt), len(wp.depth), len(wp.at_gt), len(wp.K)),
            (hi - lo,) * 5,
        )
        self.assertEqual(win.frames[0], lo)
        self.assertEqual(float(wgt[0, 0, 0]), lo)
        self.assertEqual(float(wp.at_gt[-1, 0, 0]), hi - 1)

    def test_benchmark_seed_is_not_the_training_seed(self):
        import inspect

        import bench_eval as BE

        self.assertNotIn("seed", inspect.signature(BE.run_benchmark).parameters)
        self.assertIn("amp", inspect.signature(BE.run_benchmark).parameters)
        with self.assertRaises(ValueError):
            BE.BenchmarkCfg(patch_size=0).validate()


class MetricScoresFedPixelsTest(unittest.TestCase):
    def test_metric_scores_every_valid_pixel_as_published_does(self):
        import bench_eval as BE

        gt = _gt(S=1, H=24, W=32)
        gt[gt == 0] = 2.0
        fed = np.zeros((1, 24, 32), bool)
        fed[0, :12] = True
        pred_d = gt.copy()
        pred_d[~fed] *= 1.5  # perfect on the fed pixels only: a model that copies
        views = [
            {
                "img": torch.zeros(1, 3, 24, 32),
                "sparse_depth": torch.from_numpy(gt[0])[None],
                "sparse_depth_mask": torch.from_numpy(fed[0])[None],
            }
        ]
        pred = BE.Prediction(
            pred_d, np.zeros_like(pred_d), np.zeros((1, 3, 4)), np.zeros((1, 3, 3))
        )
        row, _ = BE.score_sequence(
            VB.SPECS["bonn"],
            VB.Sequence("bonn", "s", []),
            gt,
            views,
            pred,
            "stream",
            0.5,
            0.5,
        )
        # the fed half (copied, no error) counts with the other (50% off):
        # every GT-valid pixel is scored, as depth completion is
        self.assertAlmostEqual(row["metric"]["abs_rel"], 0.25, places=5)
        unmasked = P.metric_metrics(pred_d, gt, 10.0)
        self.assertAlmostEqual(row["metric"]["abs_rel"], unmasked.abs_rel, places=6)
        # holding the fed pixels out stays possible for a caller that needs it
        fed_gt = np.broadcast_to(fed, gt.shape)
        held = P.metric_metrics(pred_d, gt, 10.0, held_out=fed_gt)
        self.assertAlmostEqual(held.abs_rel, 0.5, places=5)
        self.assertGreater(row["published"]["delta1"], 0.0)


def _write_dpt(path: Path, depth: np.ndarray) -> None:
    h, w = depth.shape
    with open(path, "wb") as f:
        np.array([202021.25], np.float32).tofile(f)
        np.array([w, h], np.int32).tofile(f)
        depth.astype(np.float32).tofile(f)


class OvdaPaperTest(unittest.TestCase):
    """oVDA's own evaluation (vendored third_party/ovda/evaluation)."""

    def _sintel(self, root: Path, seqs=("alley_1", "bamboo_1"), S=3, far=500.0):
        for q, name in enumerate(seqs):
            (root / "training/final" / name).mkdir(parents=True)
            (root / "training/depth" / name).mkdir(parents=True)
            for i in range(1, S + 1):
                depth = np.full((12, 16), 2.0 + q + i, np.float32)
                depth[:2] = far  # sky: beyond 80 m
                rgb = np.zeros((12, 16, 3), np.uint8)
                rgb[..., 0] = int(depth[5, 5] * 20)  # red encodes depth...
                rgb[:2, :, 0] = 0  # ...and 0 marks the sky
                Image.fromarray(rgb).save(
                    root / "training/final" / name / f"frame_{i:04d}.png"
                )
                _write_dpt(root / "training/depth" / name / f"frame_{i:04d}.dpt", depth)

    def test_dpt_reader_round_trips(self):
        from eval import ovda_paper as OV

        with tempfile.TemporaryDirectory() as tmp:
            d = np.random.default_rng(0).uniform(1, 9000, (5, 7)).astype(np.float32)
            _write_dpt(Path(tmp) / "a.dpt", d)
            np.testing.assert_array_equal(OV._read_dpt(Path(tmp) / "a.dpt"), d)

    def test_runner_uses_their_pairing_and_scoring(self):
        from eval import ovda_paper as OV

        class Disp(_FakeArm):
            def predict(self, frames, prompt=None):
                self.calls.append(frames.shape)
                red = frames[..., 0].astype(np.float32)
                inv = np.where(red > 0, 20.0 / np.maximum(red, 1), 1.0 / 500.0)
                return (3.0 * inv + 0.5).astype(np.float32)  # affine in inverse depth

        targets = [
            {
                "id": "first_a",
                "dataset": "ovda_sintel",
                "protocol": "ovda_first",
                "metric": "abs_rel",
            },
            {
                "id": "all_d",
                "dataset": "ovda_sintel",
                "protocol": "ovda_all",
                "metric": "delta1",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            self._sintel(Path(tmp))
            saved = dict(OV.DATASETS)
            OV.DATASETS["ovda_sintel"] = ("sintel", "sintel_pairs", Path(tmp))
            try:
                arm = Disp(None)
                measured, rows = BB.run_ovda_paper(arm, "ovda_sintel", targets, 0)
            finally:
                OV.DATASETS.clear()
                OV.DATASETS.update(saved)
        self.assertEqual(arm.calls, [(3, 12, 16, 3)] * 2)  # one inference per sequence
        self.assertEqual(len(rows), 2)
        # the sky (500 m, beyond 80 m) is in their fit but not scored: still exact
        self.assertLess(measured["first_a"], 1e-4)
        self.assertGreater(measured["all_d"], 0.999)
        self.assertEqual(
            set(rows[0]), {"dataset", "sequence", "frames", "ovda_first", "ovda_all"}
        )

    def test_runner_refuses_a_depth_arm(self):
        with self.assertRaises(ValueError):
            BB.run_ovda_paper(_FakeArm(None, "depth"), "ovda_sintel", [], 0)

    def test_record_targets_route_to_their_evaluation(self):
        from eval import ovda_paper as OV

        e = R.arm_entry(R.load(), "ovda")
        for t in R.runnable_targets(e):
            self.assertIn(t["dataset"], OV.DATASETS)
            self.assertIn(t["protocol"], OV.ALIGNMENT)


class ParityTreesTest(unittest.TestCase):
    """The trees added after reproducing VDA: bonn_all, sintel_bgr, 100-scene TAE."""

    def test_specs(self):
        from eval.vda_benchmark import SPECS

        self.assertEqual(SPECS["scannet"].tae_scenes, 100)
        self.assertEqual(SPECS["bonn_all_500"].dirname, "bonn_all")
        self.assertEqual(SPECS["bonn_all"].max_len, 110)
        self.assertEqual(SPECS["sintel_bgr"].max_depth, SPECS["sintel"].max_depth)

    def test_benchmark_defaults_use_the_26_sequence_bonn(self):
        import bench_eval

        cfg = bench_eval.BenchmarkCfg().validate()
        self.assertIn("bonn_all", cfg.datasets)
        self.assertNotIn("bonn", cfg.datasets)
        self.assertIn("bonn_all_500", cfg.tae_datasets)
        self.assertIn(
            "bonn", cfg.tae_datasets
        )  # scored for TAE whenever it is asked for

    def test_sintel_bgr_swaps_colour_and_shares_depth(self):
        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "datasets_preprocess")
        )
        import prepare_vda_benchmark as PV

        self.assertNotIn("bonn_all", ["sintel", "kitti", "bonn", "scannet", "nyuv2"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            d = out / "sintel" / "alley_1"
            (d / "clean").mkdir(parents=True)
            (d / "depth").mkdir()
            rgb = np.zeros((4, 6, 3), np.uint8)
            rgb[..., 0] = 200  # red, as RGB
            cv2.imwrite(str(d / "clean" / "f.png"), rgb[..., ::-1])
            cv2.imwrite(str(d / "depth" / "f.png"), np.full((4, 6), 7, np.uint16))
            frames = [
                {
                    "image": "alley_1/clean/f.png",
                    "gt_depth": "alley_1/depth/f.png",
                    "factor": 1.0,
                }
            ]
            with open(out / PV.MANIFEST["sintel"], "w") as f:
                json.dump({"sintel": [{"alley_1": frames}]}, f)
            PV.prepare_sintel_bgr(out, out)
            self.assertEqual(PV.check_manifest(out, "sintel_bgr"), 1)
            swapped = cv2.imread(
                str(out / "sintel_bgr" / "alley_1" / "clean" / "f.png")
            )
            self.assertEqual(swapped[0, 0].tolist(), [200, 0, 0])  # red now sits in B
            depth = out / "sintel_bgr" / "alley_1" / "depth" / "f.png"
            self.assertTrue(depth.is_symlink())
            self.assertEqual(int(cv2.imread(str(depth), -1)[0, 0]), 7)
            # the source tree is untouched
            self.assertEqual(
                cv2.imread(str(d / "clean" / "f.png"))[0, 0].tolist(), [0, 0, 200]
            )

    def test_nyuv2_tree_takes_the_raw_depth(self):
        import h5py
        from scipy.io import savemat

        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "datasets_preprocess")
        )
        import prepare_vda_benchmark as PV

        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            (raw / "nyu").mkdir(parents=True)
            images = rng.integers(0, 255, (3, 3, 640, 480), dtype=np.uint8)
            filled = rng.uniform(1, 5, (3, 640, 480)).astype(np.float32)
            rawd = filled.copy()
            rawd[:, :50] = 0.0  # Kinect holes: only in the raw depth
            with h5py.File(raw / "nyu" / "nyu_depth_v2_labeled.mat", "w") as f:
                f["images"], f["depths"], f["rawDepths"] = images, filled, rawd
            savemat(str(raw / "nyu" / "splits.mat"), {"testNdxs": np.array([[1], [3]])})
            PV.prepare_nyuv2(raw, out, expect=2)
            seq = VB.load_manifest(out, VB.SPECS["nyuv2"])[1]  # index 2
            gt = VB.gt_stack(seq, VB.SPECS["nyuv2"])
            a, b, c, d = VB.SPECS["nyuv2"].crop
            np.testing.assert_allclose(gt[0], rawd[2].T[a:b, c:d], atol=1 / 6000)

    def test_rename_manifest(self):
        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "datasets_preprocess")
        )
        import prepare_vda_benchmark as PV

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a.json", Path(tmp) / "b.json"
            with open(src, "w") as f:
                json.dump({"bonn": [{"s": []}]}, f)
            PV._rename_manifest(src, dst, "bonn", "bonn_all")
            with open(dst) as f:
                self.assertEqual(json.load(f), {"bonn_all": [{"s": []}]})


class _FakeDA3:
    """DepthAnything3.inference's shape: a Prediction whose depth is
    [1, h, w] canonical depth at the processed resolution."""

    def __init__(self, hw=(14, 28), value=3.0):
        self.hw, self.value, self.seen = hw, value, []

    def inference(self, images, process_res, process_res_method):
        import types

        self.seen.append(
            (len(images), images[0].shape, process_res, process_res_method)
        )
        return types.SimpleNamespace(
            depth=np.full((1, *self.hw), self.value, np.float32)
        )


class DA3MetricTest(unittest.TestCase):
    """Depth Anything 3's metric arm and its Table 11 evaluation
    (eval/da_metric_paper.py, DA2's vendored eval_depth)."""

    def _arm(self, fake):
        return _bare(
            A.DA3MetricArm,
            A.ArmInfo("da3_metric", "depth", True, False),
            model=fake,
            device=torch.device("cpu"),
        )

    def test_arm_runs_short_side_504_and_scales_by_processed_focal(self):
        fake = _FakeDA3(hw=(14, 28), value=3.0)
        arm = self._arm(fake)
        frames = np.zeros((2, 30, 50, 3), np.uint8)
        out = arm.predict(frames, focal=(100.0, 120.0))
        self.assertEqual(out.shape, (2, 14, 28))
        self.assertEqual(out.dtype, np.float32)
        # one image per call, short side at 504
        self.assertEqual(fake.seen, [(1, (30, 50, 3), 504, "lower_bound_resize")] * 2)
        # focal at the processed resolution: fx * 28/50, fy * 14/30, averaged
        f = 0.5 * (100.0 * 28 / 50 + 120.0 * 14 / 30)
        np.testing.assert_allclose(out, 3.0 * f / 300.0, rtol=1e-6)

    def test_arm_takes_a_focal_per_frame(self):
        fake = _FakeDA3(hw=(14, 28), value=3.0)
        arm = self._arm(fake)
        frames = np.zeros((2, 30, 50, 3), np.uint8)
        out = arm.predict(frames, focal=[(100.0, 100.0), (200.0, 200.0)])
        f0 = 0.5 * (100.0 * 28 / 50 + 100.0 * 14 / 30)
        np.testing.assert_allclose(out[0], 3.0 * f0 / 300.0, rtol=1e-6)
        np.testing.assert_allclose(out[1], 2 * out[0], rtol=1e-6)
        with self.assertRaises(ValueError):
            arm.predict(frames, focal=[(1.0, 1.0)])

    def test_arm_needs_a_focal_and_refuses_sparse_depth(self):
        arm = self._arm(_FakeDA3())
        frames = np.zeros((1, 28, 28, 3), np.uint8)
        with self.assertRaises(ValueError):
            arm.predict(frames)
        prompt = (np.ones((1, 28, 28), np.float32), np.ones((1, 28, 28), bool))
        with self.assertRaises(ValueError):
            arm.predict(frames, prompt, focal=(1.0, 1.0))

    def test_evaluate_is_da2_eval_loop_with_its_outdoor_range(self):
        from eval import da_metric_paper as DAM

        gt = np.full((20, 30), 4.0, np.float32)
        gt[:2] = 100.0  # beyond 80 m: not scored
        gt[2:4] = 0.0  # invalid
        pred = np.full((10, 15), 4.0, np.float32)  # half resolution, exact
        pred_up = pred.copy()
        r = DAM.evaluate(pred, gt, "da3_table11")
        self.assertAlmostEqual(r["abs_rel"], 0.0, places=6)
        self.assertAlmostEqual(r["delta1"], 1.0, places=6)
        self.assertNotIn("d1", r)
        r = DAM.evaluate(pred_up * 1.1, gt, "da3_table11")
        self.assertAlmostEqual(r["abs_rel"], 0.1, places=5)
        # no clip: a prediction far beyond 80 m is scored as it is
        r = DAM.evaluate(np.full((10, 15), 400.0, np.float32), gt, "da3_table11")
        self.assertAlmostEqual(r["abs_rel"], 99.0, places=3)
        tiny = np.zeros((20, 30), np.float32)
        tiny[0, :9] = 4.0  # 9 valid pixels: DA2 skips the image
        self.assertIsNone(DAM.evaluate(pred, tiny, "da3_table11"))

    def test_runner_passes_each_images_focal_and_averages_per_image(self):
        from eval import da_metric_paper as DAM

        gts = [np.full((20, 30), d, np.float32) for d in (2.0, 4.0, 8.0)]
        samples = [
            DAM.Sample(
                f"s{i}", np.full((20, 30, 3), i, np.uint8), g, (10.0 + i, 10.0 + i)
            )
            for i, g in enumerate(gts)
        ]

        class Arm(_FakeArm):
            def predict(self, frames, prompt=None, focal=None):
                self.calls.append(focal)
                i = int(frames[0, 0, 0, 0])
                return np.full((1, 10, 15), gts[i][0, 0] * (1.0 + 0.1 * i), np.float32)

        targets = [
            {
                "id": "a",
                "dataset": "kitti_eigen_652",
                "protocol": "da3_table11",
                "metric": "abs_rel",
            },
            {
                "id": "d",
                "dataset": "kitti_eigen_652",
                "protocol": "da3_table11",
                "metric": "delta1",
            },
        ]
        saved = DAM.samples
        DAM.samples = lambda dataset: iter(samples)
        try:
            arm = Arm(None, "depth")
            measured, rows = BB.run_da_metric(arm, "kitti_eigen_652", targets, 0)
            capped, _ = BB.run_da_metric(
                Arm(None, "depth"), "kitti_eigen_652", targets, 2
            )
        finally:
            DAM.samples = saved
        self.assertEqual(arm.calls, [(10.0, 10.0), (11.0, 11.0), (12.0, 12.0)])
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(measured["a"], (0.0 + 0.1 + 0.2) / 3, places=5)
        self.assertAlmostEqual(measured["d"], 1.0)
        self.assertAlmostEqual(capped["a"], 0.05, places=5)  # first two images only

    def test_frames_wider_than_1_to_2_are_centre_cropped_with_their_gt(self):
        from eval import da_metric_paper as DAM

        rgb = np.arange(375 * 1242 * 3, dtype=np.uint32).reshape(375, 1242, 3)
        gt = np.arange(375 * 1242, dtype=np.float32).reshape(375, 1242)
        s = DAM.crop_to_aspect(DAM.Sample("k", rgb, gt, (700.0, 700.0)))
        self.assertEqual(s.rgb.shape[:2], (375, 750))
        self.assertEqual(s.gt.shape, (375, 750))
        np.testing.assert_array_equal(s.gt, gt[:, 246:996])  # centred
        np.testing.assert_array_equal(s.rgb, rgb[:, 246:996])
        self.assertEqual(s.focal, (700.0, 700.0))  # a crop keeps the focal
        tall = DAM.crop_to_aspect(
            DAM.Sample("t", rgb[:100, :40], gt[:100, :40], (1, 1))
        )
        self.assertEqual(tall.gt.shape, (80, 40))
        nyu = DAM.Sample("n", rgb[:480, :640], gt[:480, :640], (1, 1))
        self.assertIs(DAM.crop_to_aspect(nyu), nyu)  # 4:3 is in the trained range

    def test_kitti_focal_is_p_rect_02_of_the_date(self):
        from eval import da_metric_paper as DAM

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "2011_09_28").mkdir()
            (Path(tmp) / "2011_09_28" / "calib_cam_to_cam.txt").write_text(
                "P_rect_00: 1 0 0 0 0 1 0 0 0 0 1 0\n"
                "P_rect_02: 7.070493e+02 0.000000e+00 6.040814e+02 4.575831e+01 "
                "0 7.070493e+02 1.805066e+02 -3.454157e-01 0 0 1 4.981016e-03\n"
            )
            saved = DAM.KITTI
            DAM.KITTI = Path(tmp)
            try:
                self.assertAlmostEqual(DAM._kitti_focal("2011_09_28", {}), 707.0493)
            finally:
                DAM.KITTI = saved

    def test_kitti_split_is_da2s_652_eigen_frames(self):
        from eval import da_metric_paper as DAM

        lines = (
            (DAM._DA2 / "dataset" / "splits" / "kitti" / "val.txt")
            .read_text()
            .splitlines()
        )
        self.assertEqual(len(lines), 652)
        for line in lines:
            img, depth = line.split()
            self.assertTrue(img.startswith(DAM._DA2_PREFIX + "raw_data/"), img)
            self.assertTrue(
                depth.startswith(DAM._DA2_PREFIX + "data_depth_annotated/"), depth
            )

    def test_every_record_target_has_exactly_its_runner(self):
        expected = {
            "promptda": "arkit",
            "ovda": "ovda",
            "da3_metric": "da_metric",
            "vda": "video",
            "vda_metric": "video",
            "dav": {"video", "marigold"},
        }
        rec = R.load()
        for arm, kind in expected.items():
            kinds = kind if isinstance(kind, set) else {kind}
            for t in R.runnable_targets(R.arm_entry(rec, arm)):
                self.assertIn(BB.runner_for(t["dataset"]), kinds, f"{arm}/{t['id']}")
        with self.assertRaises(SystemExit):
            BB.runner_for("kitti_typo")
        # every runner kind has a group, so every record arm groups cleanly
        self.assertEqual(set(BB.RUNNERS), set(BB._group_by_runner([])))
        for arm in rec["arms"]:
            BB._group_by_runner(R.runnable_targets(R.arm_entry(rec, arm)))

    def test_record_targets_route_to_this_evaluation(self):
        from eval import da_metric_paper as DAM

        e = R.arm_entry(R.load(), "da3_metric")
        runnable = R.runnable_targets(e)
        self.assertEqual(len(runnable), 4)
        for t in runnable:
            self.assertIn(t["dataset"], DAM.DATASETS)
            self.assertIn(t["protocol"], DAM.PROTOCOLS)
            self.assertIn(t["metric"], ("abs_rel", "delta1"))


class MarigoldPaperTest(unittest.TestCase):
    """Marigold's single-image evaluation (eval/marigold_paper.py)."""

    def test_disparity_affine_of_truth_scores_exactly_with_their_code(self):
        from eval import marigold_paper as MG

        rng = np.random.default_rng(0)
        gt = rng.uniform(1.0, 9.0, (48, 64)).astype(np.float32)
        gt[:4] = 0.0  # holes
        valid = (gt > 1e-3) & (gt < 10)
        s = MG.Sample("x", np.zeros((48, 64, 3), np.uint8), gt, valid)
        disp = np.where(gt > 0, 3.0 / np.maximum(gt, 1e-6) + 0.2, 0.0).astype(
            np.float32
        )
        r = MG.evaluate(disp, s, "marigold_scannet")
        self.assertAlmostEqual(r["abs_rel"], 0.0, places=5)
        self.assertAlmostEqual(r["delta1"], 1.0, places=6)
        with self.assertRaises(ValueError):
            MG.evaluate(disp[:, :10], s, "marigold_scannet")

    def test_kitti_kb_crop_and_eigen_mask_are_marigolds(self):
        from eval import marigold_paper as MG

        x = np.arange(375 * 1242).reshape(375, 1242)
        c = MG._kb_crop(x)
        self.assertEqual(c.shape, (352, 1216))
        self.assertEqual(c[0, 0], x[23, 13])  # bottom rows, centred columns
        m = MG._eigen_mask((352, 1216))
        self.assertTrue(m[int(0.3324324 * 352), int(0.0359477 * 1216)])
        self.assertFalse(m[int(0.3324324 * 352) - 1, 600])
        self.assertFalse(m[200, int(0.96405229 * 1216)])

    def test_split_lists_and_targets(self):
        from eval import marigold_paper as MG

        kitti = (
            MG._MARIGOLD / "data_split" / MG.DATASETS["marigold_kitti"].split
        ).read_text()
        rows = [line.split() for line in kitti.splitlines() if line.strip()]
        self.assertEqual(sum(r[1] != "None" for r in rows), 652)
        scannet = (
            MG._MARIGOLD / "data_split" / MG.DATASETS["marigold_scannet"].split
        ).read_text()
        self.assertEqual(
            len([line for line in scannet.splitlines() if line.strip()]), 800
        )
        for t in R.runnable_targets(R.arm_entry(R.load(), "dav")):
            if t["dataset"] in MG.DATASETS:
                self.assertIn(t["protocol"], MG.PROTOCOLS)

    def test_runner_runs_each_image_at_its_own_size(self):
        from eval import marigold_paper as MG

        gt = np.full((32, 64), 4.0, np.float32)
        samples = [
            MG.Sample(f"s{i}", np.zeros((32, 64, 3), np.uint8), gt * (i + 1), gt > 0)
            for i in range(3)
        ]

        class Arm(_FakeArm):
            def predict(self, frames, prompt=None, max_resolution=None):
                self.calls.append(max_resolution)
                return np.full((1, 32, 64), 1.0, np.float32)  # flat: AbsRel 0

        saved = MG.samples
        MG.samples = lambda dataset: iter(samples)
        try:
            arm = Arm(None)
            targets = [
                {"id": "a", "metric": "abs_rel"},
                {"id": "d", "metric": "delta1"},
            ]
            measured, rows = BB.run_marigold(arm, "marigold_scannet", targets, 2)
        finally:
            MG.samples = saved
        self.assertEqual(arm.calls, [64, 64])
        self.assertEqual(len(rows), 2)
        self.assertLess(measured["a"], 1e-5)
        with self.assertRaises(ValueError):
            BB.run_marigold(_FakeArm(None, "depth"), "marigold_scannet", targets, 0)


class ReviewFixesTest(unittest.TestCase):
    """Findings of the 2026-10-13 code review of the comparison path."""

    def test_status_is_recomputed_not_read_from_stale_flags(self):
        t = {**_target("0.100"), "measured": 0.150, "within_tolerance": True}
        t["measured_commit"] = "abc1234"
        entry = {"status": R.VERIFIED, "targets": [t], "runs": []}
        self.assertEqual(R.computed_status(entry, TOL), R.FAILED)  # 0.15 vs 0.10
        rec = {"tolerance": TOL, "arms": {"fake": entry}}
        with self.assertRaises(R.GateError):
            R.require_allowed(rec, "fake", [("kitti", "metric")])

    def test_allow_close_only_for_measured_failed_arms_marked_close(self):
        missed = {**_target("0.100"), "measured": 0.150, "measured_commit": "a1"}
        missed["within_tolerance"] = False
        ok = {**_target("0.100"), "measured": 0.100, "measured_commit": "a1"}
        ok["within_tolerance"] = True
        uses = [("kitti", "sparse_aligned")]

        def rec(targets, close):
            e = {"status": "x", "targets": targets, "runs": [], "close": close}
            return {"tolerance": TOL, "arms": {"fake": e}}

        R.require_allowed(rec([missed], True), "fake", uses, allow_close=True)
        for r in (
            rec([missed], False),  # not marked close
            rec([ok], True),  # verified: no override needed
            rec([{**_target("0.100")}], True),  # pending: no measured gap
        ):
            with self.assertRaises(R.GateError):
                R.require_allowed(r, "fake", uses, allow_close=True)
        # measured, failed, marked close -- but by no identifiable code state
        unknown = {**missed, "measured_commit": None}
        with self.assertRaises(R.GateError):
            R.require_allowed(rec([unknown], True), "fake", uses, allow_close=True)

    def test_table_reports_per_dataset_only(self):
        import compare_table as CT

        agg = {f"{d}/stream/d5/published_abs_rel": 0.1 for d in CT.DATASETS}
        r = CT.row("a", {"aggregate": agg}, "d5")
        self.assertFalse(any(k.startswith("mean") for k in r))
        self.assertAlmostEqual(r["kitti AbsRel (published)"], 0.1)

    def test_table_refuses_results_from_different_benchmarks(self):
        import compare_table as CT

        def res(size, n, failed=(), commit="c1", dtype="bfloat16", man="aa"):
            agg = {f"{d}/stream/d5/n_sequences": n for d in CT.DATASETS}
            cfg = {"image_size": size, "seed": 42}
            out = {"aggregate": agg, "config": cfg, "failed": list(failed)}
            out["commit"] = commit
            out["manifests"] = None if man is None else {"scannet/x.json": man}
            if dtype:
                out["autocast_dtype"] = dtype
            return out

        CT.check_comparable([("a", res(518, 13)), ("b", res(518, 13))], "d5")
        for b in (
            res(1036, 13),
            res(518, 12),
            res(518, 13, ["kitti/x"]),
            res(518, 13, commit="c2"),  # scored by other code
            res(518, 13, commit=None),  # unrecorded
            res(518, 13, commit="unknown"),  # git failed: nothing identified
            res(518, 13, dtype="float16"),  # our model on a V100
            res(518, 13, man="bb"),  # a re-exported tree at the same path
            res(518, 13, man=None),  # unrecorded
            {**res(518, 13), "predictions_commit": "c0"},  # dumped by other code
        ):
            with self.assertRaises(SystemExit):
                CT.check_comparable([("a", res(518, 13)), ("b", b)], "d5")
        both_unknown = [
            ("a", res(518, 13, commit="unknown")),
            ("b", res(518, 13, commit="unknown")),
        ]
        with self.assertRaises(SystemExit):
            CT.check_comparable(both_unknown, "d5")

    def test_table_compares_code_file_by_file(self):
        import compare_table as CT
        from eval import provenance as PROV

        def res(arm, files, commit, pc=None, pfiles=None):
            agg = {f"{d}/stream/d5/n_sequences": 13 for d in CT.DATASETS}
            return {
                "arm": arm,
                "aggregate": agg,
                "config": {"image_size": 518, "seed": 42},
                "failed": [],
                "commit": commit,
                "manifests": {"scannet/x.json": "aa"},
                "code_files": files,
                "predictions_commit": pc,
                "predictions_code_files": pfiles,
            }

        shared = {"src/eval/protocols.py": "p1", "src/bench_eval.py": "b1"}
        ours = {**shared, "src/streamvggt/model.py": "m1"}
        vda = {**shared, "third_party/vda/model.py": "v1"}
        # different commits, same shared files: comparable (the commit
        # changed only code one row never loaded)
        CT.check_comparable(
            [("a", res("ours", ours, "c1")), ("b", res("vda", vda, "c2"))], "d5"
        )
        for bad in (
            {**vda, "src/eval/protocols.py": "p2"},  # scoring code differs
            {**vda, "src/bench_eval.py": PROV.MODIFIED},  # edited mid-run
        ):
            with self.assertRaises(SystemExit):
                CT.check_comparable(
                    [("a", res("ours", ours, "c1")), ("b", res("vda", bad, "c2"))],
                    "d5",
                )
        # one row without code_files: falls back to the strict commit check
        with self.assertRaises(SystemExit):
            CT.check_comparable(
                [("a", res("ours", ours, "c1")), ("b", res("vda", None, "c2"))], "d5"
            )
        # a replay whose dump shares its prediction code with the scoring run
        dump = {"src/eval/baselines/arms.py": "a1", "third_party/dav/x.py": "d1"}
        score = {**shared, "src/eval/baselines/arms.py": "a1"}
        CT.check_comparable(
            [("a", res("dav", score, "c2", pc="c0", pfiles=dump))], "d5"
        )
        with self.assertRaises(SystemExit):
            CT.check_comparable(
                [
                    (
                        "a",
                        res(
                            "dav",
                            {**score, "src/eval/baselines/arms.py": "a2"},
                            "c2",
                            pc="c0",
                            pfiles=dump,
                        ),
                    )
                ],
                "d5",
            )

    def test_accept_replay_opens_exactly_one_arm_and_commit(self):
        import compare_table as CT

        def res(arm, pc):
            agg = {f"{d}/stream/d5/n_sequences": 13 for d in CT.DATASETS}
            return {
                "arm": arm,
                "aggregate": agg,
                "config": {"image_size": 518, "seed": 42},
                "failed": [],
                "commit": "c1",
                "manifests": {"scannet/x.json": "aa"},
                "predictions_commit": pc,
            }

        ok = [("a", res("vda", None)), ("b", res("dav", "c0"))]
        CT.check_comparable(ok, "d5", {"dav": "c0"})
        for named, accept in (
            (ok, None),  # no override: refused as before
            (ok, {"dav": "c9"}),  # another commit
            ([("a", res("vda", None)), ("b", res("ovda", "c0"))], {"dav": "c0"}),
        ):
            with self.assertRaises(SystemExit):
                CT.check_comparable(named, "d5", accept)

    def test_table_refuses_two_files_under_one_label(self):
        import json as _json

        import compare_table as CT

        with tempfile.TemporaryDirectory() as tmp:
            res = {"arm": "vda", "aggregate": {}, "config": {}, "failed": []}
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.write_text(_json.dumps(res))
            b.write_text(_json.dumps(res))
            argv = sys.argv
            sys.argv = ["compare_table.py", "--baseline", str(a), str(b), "--out", tmp]
            try:
                with self.assertRaises(SystemExit) as cm:
                    CT.main()
            finally:
                sys.argv = argv
            self.assertIn("one label", str(cm.exception))

    def test_benchmark_input_rounds_to_multiples_of_14(self):
        with tempfile.TemporaryDirectory() as tmp:
            for (w, h), want in {
                (640, 480): (392, 518),  # 4:3 -> the training resolution
                (618, 464): (392, 518),  # ScanNet main set
                (1024, 436): (224, 518),  # Sintel
                (1242, 374): (154, 518),  # KITTI
                (560, 426): (392, 518),  # NYUv2 crop
            }.items():
                p = Path(tmp) / f"{w}x{h}.png"
                Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(p)
                img = VB.load_rgb(p, 518, None, (h, w))
                self.assertEqual(tuple(img.shape[-2:]), want, (w, h))

    def test_tae_ours_does_not_depend_on_the_world_origin(self):
        K = np.array([[700.0, 0, 60], [0, 700.0, 40], [0, 0, 1]])
        # a fronto-parallel plane at 20 m, the camera moving 0.8 m forward:
        # frame 1 sees it at 19.2 m everywhere, so the pair is consistent
        depth = np.stack([np.full((80, 120), 20.0), np.full((80, 120), 19.2)])
        depth = depth.astype(np.float32)
        valid = np.ones_like(depth, bool)

        def poses(origin):
            p0 = np.eye(4)
            p0[:3, 3] = origin
            p1 = p0.copy()
            p1[2, 3] += 0.8
            return [p0, p1]

        at_zero, _ = P.tae_ours(depth, valid, [K, K], poses([0.0, 0.0, 0.0]))
        # KITTI-sized absolute translation, along the direction of motion
        mercator, _ = P.tae_ours(
            depth, valid, [K, K], poses([616105.57, 116.41, 4117475.59])
        )
        self.assertAlmostEqual(mercator, at_zero, places=5)

    def test_benchmark_refuses_cpu_and_turns_tf32_off(self):
        import argparse

        self.assertTrue(BB.REQUIRE_CUDA)
        torch.backends.cuda.matmul.allow_tf32 = True  # what importing croco does
        args = argparse.Namespace(device="cpu", record=R.RECORD_PATH)
        with self.assertRaises(SystemExit):
            BB.benchmark(args)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_marigold_nyu_uses_raw_depth_and_the_eigen_crop(self):
        from eval import marigold_paper as MG

        spec = MG.DATASETS["marigold_nyu"]
        self.assertEqual(
            (spec.min_depth, spec.max_depth, spec.depth_scale), (1e-3, 10.0, 1000.0)
        )
        lines = (MG._MARIGOLD / "data_split" / spec.split).read_text().split()
        self.assertTrue(lines[1].split("/")[-1].startswith("depth_"))  # raw, not filled
        m = MG._nyu_eigen_mask((480, 640))
        self.assertTrue(m[45, 41] and m[470, 600])
        self.assertFalse(m[44, 300] or m[471, 300] or m[200, 40] or m[200, 601])
        for t in R.runnable_targets(R.arm_entry(R.load(), "dav")):
            self.assertIn(t["dataset"], MG.DATASETS)


if __name__ == "__main__":
    unittest.main()
