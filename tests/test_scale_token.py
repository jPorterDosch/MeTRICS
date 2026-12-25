"""The scale token (depth_cond ScaleTokenCfg) and the windowed training
forward (train.window), on a tiny StreamVGGT on CPU.

    PYTHONPATH=src LD_LIBRARY_PATH=~/.local/lib \\
      ~/.pyenv/versions/3.11.13/envs/metrics/bin/python -c "import sys; \\
      sys.path.append('$HOME/.pyenv/versions/3.11.13/lib/python3.11/site-packages'); \\
      import pytest; sys.exit(pytest.main(['-q', 'tests/test_scale_token.py']))"
"""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

import streamvggt.depth_cond.model as model_module
from eval.streaming_window import stream_depth
from streamvggt.depth_cond.config import (
    DepthCondCfg,
    DepthDropout,
    EncoderType,
    InjectionType,
    LoRACfg,
    MetricCfg,
    RayHeadCfg,
    ScaleCarry,
    ScaleReadout,
    ScaleTarget,
    ScaleTokenCfg,
    TrainCondCfg,
    experiment_manifest,
)
from streamvggt.depth_cond.model import MetricStreamVGGT
from streamvggt.depth_cond.scale_token import (
    two_hot,
    _fed_frames,
    oracle_log_scale,
    scale_temporal_loss,
    running_log_scale,
    scale_readout_loss,
    withhold_depth,
    withhold_depth_tail,
)
from streamvggt.heads.camera_head import CameraHead
from streamvggt.heads.dpt_head import DPTHead
from streamvggt.models.aggregator import Aggregator
from streamvggt.models.streamvggt import (
    RayDirectionHead,
    ScaleReadoutHead,
    StreamCarry,
    StreamVGGT,
    truncate_kv_anchored,
)

H, W, DIM = 42, 56, 32


def tiny(
    scale_token=False,
    recurrent=False,
    readout=False,
    factorised=False,
    seed=0,
    normalised=False,
    carry_readout=False,
    sigma=False,
    bins=0,
):
    """StreamVGGT's structure at toy width (24 blocks: the DPT heads read
    layers 4 / 11 / 17 / 23). Special tokens forced apart: at their 1e-6 init
    they are interchangeable and a mis-placed token would go unnoticed."""
    torch.manual_seed(seed)
    m = StreamVGGT.__new__(StreamVGGT)
    nn.Module.__init__(m)
    m.aggregator = Aggregator(
        img_size=W,
        patch_size=14,
        embed_dim=DIM,
        depth=24,
        num_heads=2,
        mlp_ratio=1.0,
        patch_embed="conv",
        scale_token=scale_token,
        scale_recurrent=recurrent,
        scale_carry_dim=(bins or (2 if sigma else 1)) if carry_readout else None,
    )
    dpt = dict(features=16, out_channels=[16, 16, 16, 16], conf_activation="expp1")
    m.depth_head = DPTHead(dim_in=2 * DIM, output_dim=2, activation="exp", **dpt)
    m.point_head = DPTHead(dim_in=2 * DIM, output_dim=4, activation="inv_log", **dpt)
    m.camera_head = CameraHead(dim_in=2 * DIM, trunk_depth=1, num_heads=2)
    m.track_head = None
    m.scale_head = (
        ScaleReadoutHead(2 * DIM, hidden=8, sigma=sigma, bins=bins) if readout else None
    )
    m.scale_factorised = factorised
    m.scale_normalised = normalised
    m.scale_carry_readout = carry_readout
    with torch.no_grad():
        agg = m.aggregator
        for p in (agg.camera_token, agg.register_token, agg.scale_token):
            if p is not None:
                p.copy_(torch.randn(p.shape))
    return m.eval()


def frames(S=5, B=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [{"img": torch.rand(B, 3, H, W, generator=g)} for _ in range(S)]


def depth_of(out):
    return torch.stack([r["depth"] for r in out.ress], 1)  # [B, S, H, W, 1]


@torch.no_grad()
def test_unbounded_one_frame_path_equals_the_parallel_forward():
    m = tiny()
    fs = frames()
    par = depth_of(m(fs))
    seq = depth_of(m.inference(fs))
    win = depth_of(m.inference(fs, window=len(fs)))
    assert torch.allclose(par, seq, rtol=1e-4, atol=1e-5)
    assert torch.equal(seq, win)  # a window >= the clip never evicts


@torch.no_grad()
def test_one_frame_path_streams_a_batch_of_clips():
    m = tiny(scale_token=True, recurrent=True, readout=True, factorised=True)
    m.aggregator.scale_carry.proj.weight.normal_(std=0.1)
    fs = frames(S=4, B=2)
    both = depth_of(m.inference(fs, window=2))
    for b in range(2):
        one = depth_of(
            m.inference([{"img": f["img"][b : b + 1]} for f in fs], window=2)
        )
        assert torch.allclose(both[b : b + 1], one, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_window_keeps_the_last_frames_only():
    m = tiny()
    fs = frames()
    full = depth_of(m.inference(fs))
    w1 = depth_of(m.inference(fs, window=1))
    # window 1: frame 1 still sees frame 0 (cut after each step), frame 2 not
    assert torch.equal(full[:, :2], w1[:, :2])
    # at toy width (layer scale 0.01) the evicted frame moves frame 2 only
    # slightly, but it does move it
    assert (full[:, 2] - w1[:, 2]).abs().max() > 0


@torch.no_grad()
def test_scale_token_layout_and_parallel_path():
    m = tiny(scale_token=True)
    agg = m.aggregator
    assert agg.scale_token_idx == 5 and agg.patch_start_idx == 6
    fs = frames(S=3)
    par = depth_of(m(fs))
    seq = depth_of(m.inference(fs))
    assert torch.allclose(par, seq, rtol=1e-4, atol=1e-5)
    # the token changes the model: it is attended to
    assert not torch.allclose(par, depth_of(tiny()(fs)))


@torch.no_grad()
def test_recurrence_starts_as_a_no_op_and_needs_the_one_frame_path():
    plain, rec = tiny(scale_token=True), tiny(scale_token=True, recurrent=True)
    rec.load_state_dict(plain.state_dict(), strict=False)  # same weights
    fs = frames()
    assert torch.equal(
        depth_of(plain.inference(fs, window=2)), depth_of(rec.inference(fs, window=2))
    )
    with pytest.raises(ValueError):
        rec(fs)  # the parallel forward cannot carry a state
    with torch.no_grad():
        rec.aggregator.scale_carry.proj.weight.normal_()
    # the carried state now reaches frames whose own cache never held frame 0
    assert not torch.allclose(
        depth_of(plain.inference(fs, window=2))[:, 3:],
        depth_of(rec.inference(fs, window=2))[:, 3:],
    )


@torch.no_grad()
def test_factorised_readout_scales_depth_by_exp_readout():
    plain = tiny(scale_token=True)
    fact = tiny(scale_token=True, readout=True, factorised=True)
    aux = tiny(scale_token=True, readout=True)
    for m in (fact, aux):
        m.load_state_dict(plain.state_dict(), strict=False)
    fs = frames(S=3)
    ref = depth_of(plain(fs))
    assert torch.equal(depth_of(fact(fs)), ref)  # zero-init readout: exp(0)
    for m in (fact, aux):
        m.scale_head.net[-1].bias.fill_(math.log(2.0))
    assert torch.allclose(depth_of(fact(fs)), 2 * ref, rtol=1e-5)
    assert torch.equal(depth_of(aux(fs)), ref)  # aux never touches the output
    s = torch.stack([r["scale_log"] for r in aux(fs).ress], 1)
    assert torch.allclose(s, torch.full_like(s, math.log(2.0)))


@torch.no_grad()
def test_stream_depth_carries_the_token_like_inference():
    m = tiny(scale_token=True, recurrent=True, readout=True, factorised=True)
    m.aggregator.scale_carry.proj.weight.normal_(std=0.1)
    m.scale_head.net[-1].weight.normal_(std=0.1)
    fs = frames()
    ref = depth_of(m.inference(fs, window=2))[0, :, :, :, 0].numpy()
    held = {}
    got = stream_depth(m, fs, window=2, amp=False, scale_out=held)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    # what the token held on every frame: inference's own readout, and a norm
    ref_log = torch.stack([r["scale_log"] for r in m.inference(fs, window=2).ress], 1)
    np.testing.assert_allclose(held["readout_log"], ref_log[0].numpy(), rtol=1e-5)
    assert held["token_norm"].shape == (len(fs),)
    assert np.isfinite(held["token_norm"]).all() and (held["token_norm"] > 0).all()


@torch.no_grad()
def test_stream_depth_reports_no_scale_state_without_a_token():
    held = {}
    stream_depth(tiny(), frames(S=2), window=2, amp=False, scale_out=held)
    assert np.isnan(held["readout_log"]).all() and np.isnan(held["token_norm"]).all()


def test_gradient_reaches_the_carry_through_eviction():
    m = tiny(scale_token=True, recurrent=True, readout=True, factorised=True).train()
    m.scale_head.net[-1].weight.data.normal_(std=0.1)
    fs = frames()
    out = m.inference(fs, window=1)
    out.ress[-1]["depth"].mean().backward()  # frame 4: frames 0-2 long evicted
    assert m.aggregator.scale_carry.proj.weight.grad.abs().sum() > 0


def test_checkpointed_one_frame_path_gives_the_same_gradients():
    grads = []
    for ckpt in (False, True):
        m = tiny(
            scale_token=True, recurrent=True, readout=True, factorised=True
        ).train()
        m.scale_head.net[-1].weight.data.normal_(std=0.1)
        m.aggregator.grad_checkpointing = ckpt
        out = m.inference(frames(), window=2)
        torch.stack([r["depth"] for r in out.ress]).mean().backward()
        grads.append(
            torch.cat(
                [
                    m.aggregator.scale_carry.proj.weight.grad.flatten(),
                    m.aggregator.scale_token.grad.flatten(),
                ]
            )
        )
    assert grads[0].abs().sum() > 0
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-8)


# ---------------------------------------------------------------------------
# MetricStreamVGGT: config, pretrained loading, freezing, windowed forward
# ---------------------------------------------------------------------------
def metric_model(monkeypatch, scale: ScaleTokenCfg, window=None, ray=None):
    def factory(
        img_size,
        patch_size,
        embed_dim,
        scale_token,
        scale_recurrent,
        scale_readout,
        scale_factorised,
        scale_normalised=False,
        scale_carry_readout=False,
        scale_sigma=False,
        scale_bins=0,
        scale_range=(-4.0, 4.0),
        scale_sigma_range=(-9.2, 5.0),
        ray_head=False,
    ):
        m = tiny(
            scale_token,
            scale_recurrent,
            scale_readout,
            scale_factorised,
            normalised=scale_normalised,
            carry_readout=scale_carry_readout,
            sigma=scale_sigma,
            bins=scale_bins,
        )
        m.ray_head = RayDirectionHead(2 * DIM, hidden=8) if ray_head else None
        return m

    monkeypatch.setattr(model_module, "StreamVGGT", factory)
    cfg = MetricCfg(
        depth_cond=DepthCondCfg(
            encoder=EncoderType.IDENTITY, injection=InjectionType.TOKEN
        ),
        lora=LoRACfg(enabled=False),
        train=TrainCondCfg(window=window, grad_checkpoint=False),
        scale_token=scale,
        ray_head=ray or RayHeadCfg(),
    )
    return MetricStreamVGGT(cfg, img_size=W, patch_size=14, embed_dim=DIM)


def fed_frames(S=4):
    fs = frames(S)
    for f in fs:
        f["sparse_depth"] = torch.full((1, H, W), 2.0)
        f["sparse_depth_mask"] = torch.ones((1, H, W), dtype=torch.bool)
    return fs


def test_config_refuses_untrainable_combinations():
    with pytest.raises(ValueError):  # recurrence needs the windowed forward
        MetricCfg(scale_token=ScaleTokenCfg(enabled=True, recurrent=True)).validate()
    with pytest.raises(ValueError):  # a readout nothing trains
        ScaleTokenCfg(
            enabled=True, readout=ScaleReadout.AUX, readout_weight=0.0
        ).validate()
    with pytest.raises(ValueError):
        TrainCondCfg(window=0).validate()
    with pytest.raises(ValueError):
        TrainCondCfg(depth_dropout_p=1.5).validate()
    MetricCfg(
        scale_token=ScaleTokenCfg(enabled=True, recurrent=True),
        train=TrainCondCfg(window=4),
    ).validate()
    MetricCfg().validate()  # the default: no token, parallel forward


def test_pretrained_load_initialises_the_token_from_a_register(monkeypatch, tmp_path):
    sd = tiny().state_dict()
    path = tmp_path / "pretrained.pth"
    torch.save(sd, path)
    m = metric_model(monkeypatch, ScaleTokenCfg(enabled=True, recurrent=True), window=2)
    m.load_pretrained(str(path))
    agg = m.model.aggregator
    assert torch.equal(agg.scale_token, agg.register_token[:, :, :1])
    torch.save({**sd, "bogus.weight": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError):
        m.load_pretrained(str(path))


def test_freeze_trains_the_scale_modules(monkeypatch):
    m = metric_model(monkeypatch, ScaleTokenCfg(enabled=True, recurrent=True), window=2)
    m.freeze_for_finetune()
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    for want in (
        "model.aggregator.scale_token",
        "model.aggregator.scale_carry.proj.weight",
        "model.scale_head.net.3.weight",
    ):
        assert want in names
    assert "model.aggregator.camera_token" not in names


def test_windowed_forward_matches_windowed_inference(monkeypatch):
    m = metric_model(
        monkeypatch, ScaleTokenCfg(enabled=True, recurrent=True), window=2
    ).eval()
    m.model.aggregator.scale_carry.proj.weight.data.normal_(std=0.1)
    with torch.no_grad():
        m.conditioner.token_proj.weight.normal_(std=0.1)  # zero-init: make it count
        fs = fed_frames()
        train_path = depth_of(m(fs))
        conditioning = m._route_conditioning(fs, torch.stack([f["img"] for f in fs], 1))
        feats = conditioning["depth_token_feats"]
        assert feats.abs().sum() > 0
        ref = depth_of(
            m.model.inference(
                fs,
                depth_token_feats_list=[feats[:, s] for s in range(len(fs))],
                window=2,
            )
        )
    assert torch.equal(train_path, ref)  # depth unchanged by skipping heads
    keys = set(m(fs).ress[0])
    assert "depth" in keys and not keys & {
        "camera_pose",
        "pts3d_in_other_view",
        "track",
    }


def test_chunked_forward_is_the_unbroken_stream_with_the_gradient_cut(monkeypatch):
    m = metric_model(
        monkeypatch, ScaleTokenCfg(enabled=True, recurrent=True), window=2
    ).eval()
    with torch.no_grad():
        m.model.aggregator.scale_carry.proj.weight.normal_(std=0.1)
        m.conditioner.token_proj.weight.normal_(std=0.1)
    fs = fed_frames(S=6)
    whole = m(fs)
    carry, parts = StreamCarry(), []
    for a in range(0, 6, 2):
        parts.append(m(fs[a : a + 2], carry=carry))
        assert not carry.scale_prev.requires_grad
        assert not any(x.requires_grad for kv in carry.past_kv for x in kv)
        assert carry.past_kv[0][0].shape[2] == 2  # the window, not the clip
    chunked = torch.cat([depth_of(p) for p in parts], 1)
    # same values as one pass: a boundary is invisible to the forward
    assert torch.allclose(chunked, depth_of(whole), rtol=1e-4, atol=1e-6)
    readouts = [r["scale_log"] for p in parts for r in p.ress]
    for a, b in zip(readouts, [r["scale_log"] for r in whole.ress], strict=True):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
    # the last chunk's loss reaches the carry projection (frames 4-5 read the
    # carried state) but nothing a previous chunk computed
    carry_w = m.model.aggregator.scale_carry.proj.weight
    (g_chunk,) = torch.autograd.grad(depth_of(parts[-1]).sum(), carry_w)
    (g_whole,) = torch.autograd.grad(depth_of(whole)[:, 4:].sum(), carry_w)
    assert g_chunk.abs().sum() > 0
    assert not torch.allclose(g_chunk, g_whole, rtol=1e-3, atol=0)
    # a carry is a streaming-forward thing
    with pytest.raises(ValueError):
        metric_model(monkeypatch, ScaleTokenCfg())(fed_frames(), carry=StreamCarry())
    with pytest.raises(ValueError):
        TrainCondCfg(bptt_chunk=16).validate()  # no window
    with pytest.raises(ValueError):
        TrainCondCfg(bptt_chunk=1, window=8).validate()
    TrainCondCfg(bptt_chunk=16, window=8).validate()


def test_readout_loss_of_the_chunks_adds_up_to_the_clips():
    torch.manual_seed(0)
    views = [{"depthmap": torch.rand(2, 4, 4) * 5 + 0.5} for _ in range(6)]
    preds = [
        {"scale_log": torch.randn(2), "scale_target": torch.randn(2)}  # ORACLE's
        for _ in range(6)
    ]
    for target in ScaleTarget:
        whole = scale_readout_loss(preds, views, target)
        parts = [
            scale_readout_loss(preds[a : a + 2], views, target, a) for a in (0, 2, 4)
        ]
        assert torch.isclose(whole, sum(parts) / 3)
        # a clip that is not a multiple of the chunk: a shorter last chunk
        uneven = [
            scale_readout_loss(preds[a : a + 4], views, target, a) for a in (0, 4)
        ]
        assert torch.isclose(whole, (4 * uneven[0] + 2 * uneven[1]) / 6)


# ---------------------------------------------------------------------------
# training-side helpers
# ---------------------------------------------------------------------------
def test_readout_target_log_mean_is_the_running_mean_depth():
    M = ScaleTarget.LOG_MEAN
    views = [
        {"depthmap": torch.tensor([[[2.0, 0.0]]])},
        {
            "depthmap": torch.tensor([[[4.0, 6.0]]]),
            "valid_mask": torch.tensor([[[True, False]]]),
        },
    ]
    # frame 0 sees only its own 2.0; frame 1 the mean of 2.0 and 4.0
    want = torch.tensor([[math.log(2.0), math.log(3.0)]], dtype=torch.float64)
    assert torch.allclose(running_log_scale(views, M), want)
    preds = [
        {"scale_log": torch.tensor([math.log(2.0)])},
        {"scale_log": torch.tensor([math.log(3.0) + 1])},
    ]
    assert torch.isclose(scale_readout_loss(preds, views, M), torch.tensor(0.5))
    # no valid pixel yet: that frame has no target and leaves the mean
    late = [{"depthmap": torch.zeros(1, 1, 2)}, views[1]]
    assert torch.isnan(running_log_scale(late, M)[0, 0])
    # frame 1 is then the first frame with GT: its target is log 4 alone
    want_late = torch.tensor(1 + math.log(3.0) - math.log(4.0))
    assert torch.isclose(scale_readout_loss(preds, late, M), want_late)
    assert scale_readout_loss(preds[:1], late[:1], M) == 0  # no target anywhere


def test_readout_target_median_log_is_the_default_and_pools_frames():
    """The default target is the median log depth over every valid pixel of
    frames 0..t: a few far pixels move the mean, not the median."""
    assert ScaleTokenCfg().target is ScaleTarget.MEDIAN_LOG
    g = torch.Generator().manual_seed(0)
    near = torch.full((1, 20, 20), 2.0)
    far = torch.full((1, 20, 20), 2.0)
    far[0, :2] = 50.0  # 10% of the pixels at 50 m
    views = [
        {"depthmap": near},
        {"depthmap": far, "valid_mask": torch.ones(1, 20, 20, dtype=torch.bool)},
    ]
    med = running_log_scale(views)  # default: MEDIAN_LOG
    assert torch.allclose(med, torch.full((1, 2), math.log(2.0)), atol=0.0051)
    mean = running_log_scale(views, ScaleTarget.LOG_MEAN)
    assert mean[0, 1] > math.log(4.0)  # the far 10% drag the mean past 4 m
    # the running median pools frames: frame 1 alone would be the median of
    # a mix, over 0..1 the near pixels still dominate
    mixed = torch.cat(
        [torch.full((1, 20, 10), 1.0), torch.full((1, 20, 10), 8.0)], dim=2
    )
    views2 = [{"depthmap": torch.full((1, 20, 20), 1.0)}, {"depthmap": mixed}]
    m2 = running_log_scale(views2)
    assert abs(float(m2[0, 1]) - math.log(1.0)) < 0.0051  # 600 of 800 px at 1 m
    # invalid pixels are not counted; a clip with none yet has no target
    late = [
        {"depthmap": torch.zeros(1, 1, 2)},
        {"depthmap": torch.tensor([[[4.0, 0.0]]])},
    ]
    out = running_log_scale(late)
    assert torch.isnan(out[0, 0]) and abs(float(out[0, 1]) - math.log(4.0)) < 0.0051
    del g


def test_depth_dropout_start_respects_the_last_start():
    torch.manual_seed(0)
    views = [
        {
            "sparse_depth": torch.ones(64, 2, 2),
            "sparse_depth_mask": torch.ones(64, 2, 2, dtype=torch.bool),
        }
        for _ in range(16)
    ]
    withhold_depth_tail(views, 1.0, last_start=7)
    fed = torch.stack([v["sparse_depth_mask"][:, 0, 0] for v in views], 1)  # [64, 16]
    start = (~fed).float().argmax(1)
    assert int(start.min()) >= 1 and int(start.max()) <= 7
    assert bool((~fed[:, 7:]).all())  # every clip dropped by frame 7
    with pytest.raises(ValueError):
        TrainCondCfg(depth_dropout_last_start=0).validate()


def test_depth_dropout_keeps_frame_0_and_cuts_a_tail():
    def views():
        return [
            {
                "sparse_depth": torch.ones(2, 3, 3),
                "sparse_depth_mask": torch.ones(2, 3, 3, dtype=torch.bool),
            }
            for _ in range(6)
        ]

    v = views()
    assert withhold_depth_tail(v, 0.0) == 0
    assert all(x["sparse_depth_mask"].all() for x in v)
    torch.manual_seed(0)
    v = views()
    assert withhold_depth_tail(v, 1.0) == 2
    for b in range(2):
        fed = [bool(x["sparse_depth_mask"][b].all()) for x in v]
        assert fed[0]
        start = fed.index(False)  # fed up to `start`, never after
        assert not any(fed[start:]) and all(fed[:start])
        assert all(float(x["sparse_depth"][b].abs().sum()) == 0 for x in v[start:])


# ---------------------------------------------------------------------------
# dropout kinds, readout targets, the anchored window
# ---------------------------------------------------------------------------
def _sparse_views(B, S):
    return [
        {
            "sparse_depth": torch.ones(B, 2, 2),
            "sparse_depth_mask": torch.ones(B, 2, 2, dtype=torch.bool),
        }
        for _ in range(S)
    ]


def test_tail_only_dropout_is_the_old_recipe_draw_for_draw():
    torch.manual_seed(3)
    old = _sparse_views(8, 16)
    withhold_depth_tail(old, 0.5, 7)
    torch.manual_seed(3)
    new = _sparse_views(8, 16)
    withhold_depth(new, 0.5, ["tail"], 7)
    for a, b in zip(old, new, strict=True):
        assert torch.equal(a["sparse_depth_mask"], b["sparse_depth_mask"])
        assert torch.equal(a["sparse_depth"], b["sparse_depth"])


@pytest.mark.parametrize("S", [4, 5, 8, 16, 64])
def test_every_dropout_kind_feeds_some_frames_and_withholds_some(S):
    torch.manual_seed(0)
    for kind in DepthDropout:
        for _ in range(200):
            fed = _fed_frames(kind, S, None, "cpu")
            assert fed.shape == (S,) and fed.any() and not fed.all()
            first_fed, first_unfed = (
                int(fed.long().argmax()),
                int((~fed).long().argmax()),
            )
            if kind is DepthDropout.TAIL:
                assert fed[:first_unfed].all() and not fed[first_unfed:].any()
            elif kind is DepthDropout.LATE:  # starts without depth, then keeps it
                assert 1 <= first_fed <= S // 2 and fed[first_fed:].all()
            elif kind is DepthDropout.GAP:  # fed at both ends, a long hole between
                assert fed[0] and fed[-1] and int((~fed).sum()) >= S // 2
            else:
                assert float(fed.float().mean()) <= 0.5


def test_dropout_kinds_zero_exactly_the_unfed_frames():
    torch.manual_seed(0)
    v = _sparse_views(32, 16)
    kinds = [DepthDropout.LATE, DepthDropout.GAP, DepthDropout.PERIODIC]
    assert withhold_depth(v, 1.0, kinds) == 32
    fed = torch.stack([x["sparse_depth_mask"][:, 0, 0] for x in v], 1)  # [32, 16]
    depth = torch.stack([x["sparse_depth"][:, 0, 0] for x in v], 1)
    assert torch.equal(depth > 0, fed)
    assert bool(fed.any(1).all()) and bool((~fed).any(1).all())
    assert bool((~fed[:, 0]).any())  # some clips start without depth
    untouched = _sparse_views(2, 16)
    assert withhold_depth(untouched, 0.0, ["late"]) == 0
    assert all(x["sparse_depth_mask"].all() for x in untouched)
    with pytest.raises(ValueError):
        withhold_depth(_sparse_views(1, 3), 1.0, ["late"])
    with pytest.raises(ValueError):
        TrainCondCfg(depth_dropout_kinds=[]).validate()
    cfg = TrainCondCfg(depth_dropout_kinds=["gap", "late"])
    cfg.validate()
    assert cfg.depth_dropout_kinds == [DepthDropout.GAP, DepthDropout.LATE]


def test_dropout_weights_set_each_kinds_frequency():
    kinds = [DepthDropout.LATE, DepthDropout.GAP]  # LATE alone leaves frame 0 unfed
    torch.manual_seed(0)
    for weights, share in (([1, 0], 1.0), ([0, 1], 0.0), ([3, 1], 0.75), (None, 0.5)):
        v = _sparse_views(2000, 16)
        assert withhold_depth(v, 1.0, kinds, None, weights) == 2000
        late = float((~v[0]["sparse_depth_mask"][:, 0, 0]).float().mean())
        assert abs(late - share) < 0.05
    for bad in ([1.0], [0.0, 0.0], [-1.0, 2.0], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            TrainCondCfg(
                depth_dropout_kinds=kinds, depth_dropout_weights=bad
            ).validate()
    TrainCondCfg(depth_dropout_kinds=kinds, depth_dropout_weights=[3, 1]).validate()


def test_readout_targets_frame_median_and_p90():
    # frame 0: four pixels at 1 m; frame 1: four at 4 m
    views = [
        {"depthmap": torch.full((1, 2, 2), 1.0)},
        {"depthmap": torch.full((1, 2, 2), 4.0)},
    ]
    near, far = math.log(1.0), math.log(4.0)

    def close(t, want):
        return all(abs(float(a) - b) < 0.0051 for a, b in zip(t[0], want, strict=True))

    assert close(running_log_scale(views), (near, near))  # half of 8 px are at 1 m
    assert close(running_log_scale(views, ScaleTarget.FRAME_MEDIAN_LOG), (near, far))
    assert close(running_log_scale(views, "p90_log"), (near, far))
    late = [
        {"depthmap": torch.zeros(1, 1, 2)},
        {"depthmap": torch.full((1, 1, 2), 4.0)},
    ]
    for target in (ScaleTarget.FRAME_MEDIAN_LOG, ScaleTarget.P90_LOG):
        out = running_log_scale(late, target)
        assert torch.isnan(out[0, 0]) and abs(float(out[0, 1]) - far) < 0.0051


def test_anchored_cut_keeps_one_frame_for_good():
    k = torch.arange(6.0).reshape(1, 1, 6, 1, 1)
    frames_of = lambda kv: kv[0][0][0, 0, :, 0, 0].tolist()  # noqa: E731
    kv, at = truncate_kv_anchored([(k, k), None], 4, None)
    assert frames_of(kv) == [2, 3, 4, 5] and at is None and kv[1] is None
    kv, at = truncate_kv_anchored([(k, k), None], 4, 0)
    assert frames_of(kv) == [0, 3, 4, 5] and at == 0 and kv[1] is None
    kv, at = truncate_kv_anchored([(k, k)], 4, 3)  # the plain cut keeps frame 3
    assert frames_of(kv) == [2, 3, 4, 5] and at == 1
    short = k[:, :, :3]
    kv, at = truncate_kv_anchored([(short, short)], 4, 2)  # nothing to cut yet
    assert frames_of(kv) == [0, 1, 2] and at == 2


@torch.no_grad()
def test_stream_depth_anchor_keeps_its_frame_in_the_window():
    m = tiny()
    fs = frames(S=5)
    plain = stream_depth(m, fs, window=2, amp=False)
    pinned = stream_depth(m, fs, window=2, amp=False, anchor=0)
    # window 2: frame 2 still sees frames 0 and 1 either way; frame 3 sees
    # {1, 2} plain and {0, 2} pinned
    np.testing.assert_array_equal(plain[:3], pinned[:3])
    assert np.abs(plain[3] - pinned[3]).max() > 0
    # a window that never evicts is the unbounded stream, pinned or not
    np.testing.assert_array_equal(
        stream_depth(m, fs, window=5, amp=False, anchor=2),
        stream_depth(m, fs, window=None, amp=False),
    )


def test_inference_window_reaches_the_streaming_loop(monkeypatch):
    m = metric_model(monkeypatch, ScaleTokenCfg()).eval()
    with torch.no_grad():
        m.conditioner.token_proj.weight.normal_(std=0.1)
        fs = fed_frames(S=5)
        full = depth_of(m.inference(fs))
        m.inference_window = 1
        cut = depth_of(m.inference(fs))
    assert torch.equal(full[:, :2], cut[:, :2])  # frame 1 still sees frame 0
    assert (full[:, 2] - cut[:, 2]).abs().max() > 0


# --- scale belief, chunk 3: normalised shape, oracle target, readout carry ---
ORACLE = dict(
    enabled=True,
    recurrent=True,
    readout=ScaleReadout.FACTORISED,
    normalise=True,
    target=ScaleTarget.ORACLE,
)


def gt_frames(S=4, scale=3.0, seed=5):
    """Fed frames with a GT depth, part of it invalid."""
    fs = fed_frames(S)
    g = torch.Generator().manual_seed(seed)
    for f in fs:
        f["depthmap"] = scale * (0.5 + torch.rand(1, H, W, generator=g))
        f["valid_mask"] = torch.rand(1, H, W, generator=g) > 0.3
    return fs


def test_normalised_shape_has_zero_mean_log_and_the_readout_is_the_scale():
    m = tiny(scale_token=True, readout=True, factorised=True, normalised=True)
    m.scale_head.net[-1].bias.data.fill_(math.log(2.5))
    out = m(frames(S=3))
    shape = torch.stack([r["depth_shape"] for r in out.ress], 1)
    assert torch.allclose(shape.log().mean((2, 3, 4)), torch.zeros(1, 3), atol=1e-5)
    # the output's mean log depth IS the readout, whatever the head's map
    assert torch.allclose(
        depth_of(out).log().mean((2, 3, 4)),
        torch.full((1, 3), math.log(2.5)),
        atol=1e-5,
    )
    plain = tiny(scale_token=True, readout=True, factorised=True)
    plain.load_state_dict(m.state_dict())
    ref = depth_of(plain(frames(S=3)))  # exp(readout) x the head's map as it is
    ratio = depth_of(out) / ref  # one factor per frame: only the scale differs
    assert torch.allclose(
        ratio, ratio.mean((2, 3, 4), keepdim=True).expand_as(ratio), rtol=1e-4
    )


def test_oracle_log_scale_is_the_scale_the_shape_needs():
    g = torch.Generator().manual_seed(0)
    shape = torch.exp(0.3 * torch.randn(2, H, W, 1, generator=g))
    view = {
        "depthmap": 4.0 * shape[..., 0].clone(),
        "valid_mask": torch.rand(2, H, W, generator=g) > 0.5,
    }
    view["valid_mask"][1] = False  # a frame with no GT
    view["depthmap"][0][~view["valid_mask"][0]] = 77.0  # invalid pixels are not read
    s = oracle_log_scale(shape.requires_grad_(), view)
    assert not s.requires_grad
    assert abs(float(s[0]) - math.log(4.0)) < 1e-5 and torch.isnan(s[1])


def test_oracle_training_output_is_the_shape_at_the_oracle_scale(monkeypatch):
    m = metric_model(monkeypatch, ScaleTokenCfg(**ORACLE), window=2)
    fs = gt_frames()
    m.eval()
    with torch.no_grad():
        real = m(fs)
    assert "scale_target" not in real.ress[0]
    for r in real.ress:  # eval: the model's own output, exp(readout) x shape
        assert torch.allclose(
            r["depth"], r["depth_shape"] * torch.exp(r["scale_log"]), rtol=1e-5
        )
    m.train()
    out = m(fs)
    for r, f in zip(out.ress, fs, strict=True):
        valid = f["valid_mask"]
        err = (f["depthmap"].log() - r["depth"][..., 0].log())[valid]
        assert abs(float(err.mean())) < 1e-4  # no mean log error left on the GT
        assert torch.allclose(
            r["depth"], r["depth_shape"] * torch.exp(r["scale_target"]), rtol=1e-5
        )


def test_oracle_losses_split_the_gradient_between_shape_and_scale(monkeypatch):
    m = metric_model(monkeypatch, ScaleTokenCfg(**ORACLE), window=2).train()
    fs = gt_frames()
    out = m(fs)
    head = m.model.scale_head.net[-1]
    # a depth loss on the training output cannot reach the readout ...
    depth_loss = sum(
        (r["depth"][..., 0] - f["depthmap"]).abs()[f["valid_mask"]].mean()
        for r, f in zip(out.ress, fs, strict=True)
    )
    (g_bias,) = torch.autograd.grad(
        depth_loss, head.bias, retain_graph=True, allow_unused=True
    )
    assert g_bias is None or float(g_bias.abs().sum()) == 0.0
    # ... and the readout loss cannot reach the depth head through the target
    readout = scale_readout_loss(out.ress, fs, ScaleTarget.ORACLE)
    target = torch.stack([r["scale_target"] for r in out.ress], 1)
    s = torch.stack([r["scale_log"] for r in out.ress], 1)
    assert torch.allclose(readout, (s - target).abs().mean())
    (g_bias,) = torch.autograd.grad(readout, head.bias, retain_graph=True)
    assert float(g_bias.abs().sum()) > 0
    assert not target.requires_grad


def test_oracle_target_needs_the_normalised_shape():
    with pytest.raises(ValueError, match="normalise"):
        ScaleTokenCfg(
            enabled=True, readout=ScaleReadout.FACTORISED, target=ScaleTarget.ORACLE
        ).validate()
    with pytest.raises(ValueError, match="factorised"):
        ScaleTokenCfg(enabled=True, normalise=True).validate()
    with pytest.raises(ValueError, match="carry"):
        ScaleTokenCfg(
            enabled=True, recurrent=False, carry=ScaleCarry.READOUT
        ).validate()
    with pytest.raises(ValueError, match="property of a prediction"):
        running_log_scale(gt_frames(2), ScaleTarget.ORACLE)


def test_readout_carry_hands_on_one_number(monkeypatch):
    m = metric_model(
        monkeypatch, ScaleTokenCfg(**ORACLE, carry=ScaleCarry.READOUT), window=2
    ).eval()
    agg = m.model.aggregator
    assert agg.scale_carry.embed.in_features == 1
    fs = gt_frames(S=5)
    with torch.no_grad():
        m.model.scale_head.net[-1].bias.fill_(0.7)
        base = depth_of(m(fs))  # zero-init projection: the carry is a no-op
        agg.scale_carry.proj.weight.normal_(std=0.5)
        moved = depth_of(m(fs))
        # the streaming loop of the evaluation carries the same state
        held = {}
        streamed = stream_depth(m, fs, 2, amp=False, scale_out=held)
    # frame 0 has nothing carried into it; every later frame does
    assert torch.equal(moved[:, 0], base[:, 0])
    assert not torch.allclose(moved[:, 1:], base[:, 1:])
    assert np.allclose(streamed, moved[0, ..., 0].numpy(), rtol=1e-4, atol=1e-5)
    # the chunked training forward carries it across a chunk boundary too
    with torch.no_grad():
        carry, parts = StreamCarry(), []
        for a in range(0, 4, 2):
            parts.append(depth_of(m(fs[a : a + 2], carry=carry)))
        assert carry.scale_prev.shape == (1, 1)
        assert torch.allclose(torch.cat(parts, 1), moved[:, :4], rtol=1e-4, atol=1e-6)


def test_temporal_loss_holds_the_readouts_change_to_its_targets():
    t = torch.tensor([[1.0, 1.2, 1.1, float("nan"), 1.5, 1.4]])

    def preds(s):
        return [{"scale_log": s[:, i], "scale_target": t[:, i]} for i in range(6)]

    # a readout off by a constant changes exactly as its target does
    loss, _ = scale_temporal_loss(
        preds(t.nan_to_num(9.0) + 0.3), [], ScaleTarget.ORACLE
    )
    assert float(loss) < 1e-6
    # a flicker around the target is what it charges for; pairs with a
    # frame that has no target (3) do not count
    s = t.nan_to_num(0.0) + torch.tensor([[0.0, 0.1, 0.0, 5.0, 0.0, 0.1]])
    loss, _ = scale_temporal_loss(preds(s), [], ScaleTarget.ORACLE)
    assert torch.isclose(loss, torch.tensor((0.1 + 0.1 + 0.1) / 3))
    # in chunks, with the state handed on: the same pairs, the boundary's too
    whole, _ = scale_temporal_loss(preds(s), [], ScaleTarget.ORACLE)
    total, pairs, before = 0.0, 0, None
    for a in (0, 2, 4):
        part, before = scale_temporal_loss(
            preds(s)[a : a + 2], [], ScaleTarget.ORACLE, a, before
        )
        n = 1  # valid pairs per chunk: (0,1) | (1,2) | (4,5); frame 3 has no target
        total, pairs = total + n * float(part), pairs + n
    assert abs(total / pairs - float(whole)) < 1e-6
    # the boundary pair's gradient goes to the later frame only
    s = s.clone().requires_grad_()
    _, before = scale_temporal_loss(preds(s)[:2], [], ScaleTarget.ORACLE)
    assert not before[0].requires_grad
    with pytest.raises(ValueError, match="temporal_weight"):
        ScaleTokenCfg(
            enabled=True,
            readout=ScaleReadout.NONE,
            readout_weight=0,
            temporal_weight=0.1,
        ).validate()


# --- scale belief, chunk 4: a Gaussian belief over the log scale ---
def test_sigma_head_adds_a_log_sigma_and_leaves_the_mean_alone():
    plain = ScaleReadoutHead(2 * DIM, hidden=8)
    belief = ScaleReadoutHead(2 * DIM, hidden=8, sigma=True)
    with torch.no_grad():
        for p in belief.parameters():
            p.normal_(std=0.5)
    token = torch.randn(3, 4, 2 * DIM)
    out = belief.belief(token)
    assert out.shape == (3, 4, 2) and torch.equal(belief(token), out[..., 0])
    lo, hi = belief.sigma_range
    with torch.no_grad():
        belief.net[-1].bias[1] = 50.0
    assert abs(float(belief.belief(token)[..., 1].max()) - hi) < 1e-4 and lo < hi
    # the bounds are soft: past one, log sigma still has a gradient to return by
    with torch.no_grad():
        belief.net[-1].weight[1] = 0.0
        belief.net[-1].bias[1] = lo - 3.0
    low = belief.belief(token)[..., 1]
    assert float(low.min()) >= lo and float(low.max()) < lo + 0.1
    (grad,) = torch.autograd.grad(low.sum(), belief.net[-1].bias)
    assert float(grad[1]) > 0.0
    # a new head starts at sigma = 1
    fresh = ScaleReadoutHead(2 * DIM, hidden=8, sigma=True).belief(token)[..., 1]
    assert float(fresh.abs().max()) < 0.01
    assert plain.belief(token).shape == (3, 4, 1)
    assert torch.equal(plain(token), plain.belief(token)[..., 0])


def test_gaussian_readout_loss_is_the_negative_log_likelihood():
    t = torch.tensor([[1.0, 2.0, float("nan")]])
    s = torch.tensor([[1.3, 1.6, 0.0]])

    def loss(log_sigma):
        preds = [
            {
                "scale_log": s[:, i],
                "scale_target": t[:, i],
                "scale_log_sigma": torch.full((1,), log_sigma),
            }
            for i in range(3)
        ]
        return float(scale_readout_loss(preds, [], ScaleTarget.ORACLE, nll=True))

    ref = torch.distributions.Normal(s[0, :2], 0.5)
    assert abs(loss(math.log(0.5)) + float(ref.log_prob(t[0, :2]).mean())) < 1e-6
    # least when sigma is the size of the error (rms 0.354): a belief neither
    # too sure nor too wide
    rms = math.sqrt((0.3**2 + 0.4**2) / 2)
    assert loss(math.log(rms)) < min(loss(math.log(rms / 2)), loss(math.log(rms * 2)))


def test_gaussian_belief_is_carried_as_mean_and_log_sigma(monkeypatch):
    cfg = ScaleTokenCfg(**ORACLE, carry=ScaleCarry.READOUT, sigma=True)
    m = metric_model(monkeypatch, cfg, window=2).eval()
    agg = m.model.aggregator
    assert agg.scale_carry.embed.in_features == 2
    fs = gt_frames(S=5)
    with torch.no_grad():
        m.model.scale_head.net[-1].bias.copy_(torch.tensor([0.7, -1.0]))
        agg.scale_carry.proj.weight.normal_(std=0.5)
        out = m(fs)
        base = depth_of(out)
        sigma = torch.stack([r["scale_log_sigma"] for r in out.ress], 1)
        assert sigma.shape == (1, 5)
        # the sigma carried changes what the next frames predict: it is state
        m.model.scale_head.net[-1].bias[1] = 1.0
        wider = depth_of(m(fs))
        assert torch.allclose(wider[:, 0], base[:, 0], rtol=1e-5)
        assert not torch.allclose(wider[:, 1:], base[:, 1:])
        streamed = stream_depth(m, fs, 2, amp=False)
        assert np.allclose(streamed, wider[0, ..., 0].numpy(), rtol=1e-4, atol=1e-5)
        carry = StreamCarry()
        m(fs[:2], carry=carry)
        assert carry.scale_prev.shape == (1, 2)
    m.train()
    out = m(fs)
    loss = scale_readout_loss(out.ress, fs, ScaleTarget.ORACLE, nll=True)
    (g,) = torch.autograd.grad(loss, m.model.scale_head.net[-1].bias)
    assert float(g[0].abs()) > 0 and float(g[1].abs()) > 0
    with pytest.raises(ValueError, match="sigma"):
        ScaleTokenCfg(
            enabled=True, readout=ScaleReadout.NONE, readout_weight=0, sigma=True
        ).validate()


# --- scale belief, chunk 4b: the belief in the evaluation's streaming loop ---
@torch.no_grad()
def test_stream_depth_records_sigma_and_probes_without_touching_the_stream():
    m = tiny(
        scale_token=True,
        recurrent=True,
        readout=True,
        factorised=True,
        normalised=True,
        carry_readout=True,
        sigma=True,
    )
    m.aggregator.scale_carry.proj.weight.normal_(std=0.5)
    m.scale_head.net[-1].weight.normal_(std=0.1)
    fs = frames(S=5)
    plain = {}
    ref = stream_depth(m, fs, window=2, amp=False, scale_out=plain)
    assert np.isfinite(plain["readout_log_sigma"]).all()
    assert plain["readout_probs"] is None  # a Gaussian has no bins
    held = {}
    probe = {"frames": {0, 2, 4}, "deltas": (-1.0, 0.0, 1.0), "blank": fs}
    got = stream_depth(m, fs, window=2, amp=False, scale_out=held, probe=probe)
    # the probe runs beside the stream: its output, cache and state are as before
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(held["readout_log"], plain["readout_log"])
    # frame 0 carries nothing in, so it is not probed; 2 and 4: 3 deltas x fed/blank
    rows = probe["rows"]
    assert sorted({r[0] for r in rows}) == [2, 4] and len(rows) == 12
    for frame, delta, fed, readout, carried, carried_sigma, probed_sigma in rows:
        assert probed_sigma == pytest.approx(carried_sigma + delta, abs=1e-5)
        assert carried == pytest.approx(plain["readout_log"][frame - 1], rel=1e-5)
        assert carried_sigma == pytest.approx(
            plain["readout_log_sigma"][frame - 1], rel=1e-5, abs=1e-6
        )
        if delta == 0.0:  # the unedited state: the stream's own frame
            assert readout == pytest.approx(plain["readout_log"][frame], rel=1e-5)
    # the carried sigma reaches the frame: another delta, another readout
    by = {(r[0], r[1], r[2]): r[3] for r in rows}
    assert by[(2, 1.0, 1)] != by[(2, -1.0, 1)]


@torch.no_grad()
def test_probe_needs_a_carried_belief():
    m = tiny(scale_token=True, recurrent=True, readout=True, factorised=True)
    probe = {"frames": {1}, "deltas": (0.0,), "blank": frames(S=2)}
    with pytest.raises(ValueError, match="no belief with a spread"):
        stream_depth(m, frames(S=2), window=2, amp=False, probe=probe)


# --- scale belief, chunk 5a: a histogram belief over the log scale ---
def test_the_ranges_of_a_belief_are_the_runs_settings():
    head = ScaleReadoutHead(2 * DIM, hidden=8, bins=5, scale_range=(-2.0, 6.0))
    assert head.centers.tolist() == [-2.0, 0.0, 2.0, 4.0, 6.0]
    assert math.isclose(head.bin_width, 2.0)
    belief = ScaleReadoutHead(2 * DIM, hidden=8, sigma=True, sigma_range=(-1.0, 1.0))
    with torch.no_grad():
        belief.net[-1].bias[1] = 50.0
    assert abs(float(belief.belief(torch.randn(3, 2 * DIM))[..., 1].max()) - 1.0) < 1e-4
    # a list after a round trip through a checkpoint; hashed with the run
    cfg = ScaleTokenCfg(log_scale_range=[-2, 6], log_sigma_range=[-1, 1])
    cfg.validate()
    assert cfg.log_scale_range == (-2.0, 6.0) and cfg.log_sigma_range == (-1.0, 1.0)
    manifest = experiment_manifest(MetricCfg(scale_token=cfg))
    assert manifest["scale_token.log_scale_range"] == [-2.0, 6.0]
    assert manifest["scale_token.log_sigma_range"] == [-1.0, 1.0]
    with pytest.raises(ValueError, match="log_scale_range"):
        ScaleTokenCfg(log_scale_range=(4.0, 4.0)).validate()


def test_histogram_head_is_a_distribution_whose_mean_is_the_readout():
    head = ScaleReadoutHead(2 * DIM, hidden=8, bins=33)
    token = torch.randn(3, 4, 2 * DIM)
    lo, hi = head.scale_range
    assert head.outputs == 33 and float(head.centers[0]) == lo
    assert float(head.centers[-1]) == hi and "centers" not in head.state_dict()
    # a new head: the uniform histogram, readout 0 as the other heads start
    assert torch.allclose(head.belief(token), torch.full((3, 4, 33), 1 / 33))
    assert float(head(token).abs().max()) < 1e-5
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(std=0.5)
    state = head.belief(token)
    assert state.shape == (3, 4, 33) and float(state.min()) >= 0
    assert torch.allclose(state.sum(-1), torch.ones(3, 4), atol=1e-5)
    assert torch.allclose(head.log_probs(token).exp(), state, atol=1e-6)
    assert torch.allclose(head(token), (state * head.centers).sum(-1))
    assert torch.equal(head.mean(state), head(token))
    # all the mass in one bin: the sigma of that bin's triangle, not 0
    one = torch.zeros(1, 33)
    one[0, 20] = 1.0
    assert float(head.mean(one)) == pytest.approx(float(head.centers[20]))
    floor = head.bin_width / math.sqrt(6.0)
    assert float(head.log_sigma(one).exp()) == pytest.approx(floor, rel=1e-5)
    with pytest.raises(ValueError, match="not both"):
        ScaleReadoutHead(2 * DIM, sigma=True, bins=8)
    with pytest.raises(ValueError, match="at least 2"):
        ScaleReadoutHead(2 * DIM, bins=1)


def test_widening_a_histogram_scales_its_sigma_and_keeps_its_modes():
    head = ScaleReadoutHead(2 * DIM, hidden=8, bins=257)
    c, w = head.centers, head.bin_width

    def sigma(state):
        return float(head.log_sigma(state).exp())

    # a Gaussian-shaped histogram, sigma 0.4 (13 bins)
    gauss = torch.softmax(-0.5 * ((c - 0.5) / 0.4) ** 2, -1)[None]
    assert sigma(gauss) == pytest.approx(0.4, rel=0.01)
    for delta in (-0.5, 0.5):
        wide = head.widen(gauss, delta)
        assert float(wide.sum()) == pytest.approx(1.0, abs=1e-5)
        assert float(head.mean(wide)) == pytest.approx(0.5, abs=1e-3)
        assert sigma(wide) == pytest.approx(0.4 * math.exp(delta), rel=0.02)
    assert torch.allclose(head.widen(gauss, 0.0), gauss, atol=1e-6)
    # what training makes: two bins of mass over a floor of near-empty ones.
    # Widened, it is the same scale less surely -- the floor is not lifted
    sharp = torch.full((1, 257), 1e-10)
    sharp[0, 147], sharp[0, 148] = 0.6, 0.4
    sharp = sharp / sharp.sum()
    at = float(head.mean(sharp))
    for delta in (0.1, 0.5, 1.0, 2.0):  # under a bin of blur, and well over
        wide = head.widen(sharp, delta)
        assert float(wide.sum()) == pytest.approx(1.0, abs=1e-5)
        assert float(head.mean(wide)) == pytest.approx(at, abs=1e-4)
        assert sigma(wide) == pytest.approx(sigma(sharp) * math.exp(delta), rel=0.03)
        far = (c - at).abs() > 6 * sigma(wide) + w
        assert float(wide[0, far].sum()) < 1e-6
    # narrowed: no further than one bin's own spread
    assert sigma(head.widen(sharp, -1.0)) >= w / math.sqrt(6.0) - 1e-6
    # a batch, each row by its own sigma
    both = head.widen(torch.cat([gauss, sharp]), 0.5)
    assert torch.allclose(both[0], head.widen(gauss, 0.5)[0], atol=1e-6)
    assert torch.allclose(both[1], head.widen(sharp, 0.5)[0], atol=1e-6)
    # two scales at once stay two scales under a small widening: what a
    # Gaussian cannot carry
    two = torch.zeros(1, 257)
    two[0, 96], two[0, 160] = 0.5, 0.5  # log scale -1 and 1
    wide = head.widen(two, 0.05)[0]
    assert float(head.mean(wide[None])) == pytest.approx(0.0, abs=1e-4)
    assert float(wide[160]) > 10 * float(wide[128]) and float(wide[96]) > 10 * float(
        wide[128]
    )


def test_two_hot_puts_a_target_on_its_two_nearest_centres():
    centers = torch.linspace(-4.0, 4.0, 17)  # 0.5 apart
    target = torch.tensor([0.0, 0.1, 1.25, -9.0, 9.0, 3.99])
    w = two_hot(target, centers)
    assert w.shape == (6, 17) and torch.allclose(w.sum(-1), torch.ones(6))
    assert (w > 0).sum(-1).max() <= 2
    # the weighted mean of the centres is the target; one outside goes to the end
    assert torch.allclose(w @ centers, target.clamp(-4, 4), atol=1e-6)
    assert float(w[0, 8]) == 1.0 and float(w[3, 0]) == 1.0 and float(w[4, 16]) == 1.0
    assert float(w[1, 8]) == pytest.approx(0.8) and float(w[1, 9]) == pytest.approx(0.2)


def test_widening_a_sharp_histogram_keeps_its_one_peak():
    # a blur of about one bin: the three-bin kernel of that variance would
    # put more on the two neighbours than on the bin, two peaks out of one
    head = ScaleReadoutHead(2 * DIM, hidden=8, bins=257)
    c, w = head.centers, head.bin_width
    sharp = torch.softmax(-0.5 * ((c - 0.5) / (0.6 * w)) ** 2, -1)[None]
    peak = int(sharp.argmax())
    for delta in (0.25, 0.5, 0.75):
        wide = head.widen(sharp, delta)
        assert int(wide.argmax()) == peak
        assert bool((wide[0, peak - 3 : peak].diff() > 0).all())
        assert bool((wide[0, peak : peak + 4].diff() < 0).all())
        reached = float(head.log_sigma(wide) - head.log_sigma(sharp))
        assert reached == pytest.approx(delta, abs=0.01)


def test_histogram_readout_loss_is_least_at_the_two_hot_target():
    centers = torch.linspace(-4.0, 4.0, 17)
    t = torch.tensor([[0.1, 1.25, float("nan")]])
    exact = two_hot(t[0, :2], centers)

    def loss(probs):
        preds = [
            {
                "scale_log": torch.zeros(1),
                "scale_target": t[:, i],
                "scale_log_probs": torch.log(probs[i].clamp_min(1e-30))[None],
            }
            for i in range(3)
        ]
        return float(scale_readout_loss(preds, [], ScaleTarget.ORACLE, centers=centers))

    uniform = torch.full((17,), 1 / 17)
    best = loss(
        [exact[0], exact[1], uniform]
    )  # the frame without a target is not scored
    entropy = -(exact * torch.log(exact.clamp_min(1e-30))).sum(-1).mean()
    assert best == pytest.approx(float(entropy), abs=1e-6)
    assert loss([uniform] * 3) == pytest.approx(math.log(17), abs=1e-5)
    # the same mean, the mass one bin further out on both sides: a worse loss
    spread = torch.roll(exact[0], 1) * 0.5 + torch.roll(exact[0], -1) * 0.5
    assert float(spread @ centers) == pytest.approx(0.1, abs=1e-6)
    assert loss([spread, exact[1], uniform]) > best + 0.5


def test_histogram_belief_is_carried_as_its_probabilities(monkeypatch):
    cfg = ScaleTokenCfg(**ORACLE, carry=ScaleCarry.READOUT, bins=16)
    m = metric_model(monkeypatch, cfg, window=2).eval()
    agg, head = m.model.aggregator, m.model.scale_head
    assert agg.scale_carry.embed.in_features == 16
    assert m.model.scale_belief_head() is head
    fs = gt_frames(S=5)
    with torch.no_grad():
        head.net[-1].weight.normal_(std=0.5)
        agg.scale_carry.proj.weight.normal_(std=0.5)
        out = m(fs)
        base = depth_of(out)
        logp = torch.stack([r["scale_log_probs"] for r in out.ress], 1)
        s = torch.stack([r["scale_log"] for r in out.ress], 1)
        assert logp.shape == (1, 5, 16)
        # the output's scale is the histogram's mean
        assert torch.allclose(s, (logp.exp() * head.centers).sum(-1), atol=1e-5)
        assert torch.stack([r["scale_log_sigma"] for r in out.ress], 1).shape == (1, 5)
        # the histogram carried changes what the next frames predict: it is state
        head.net[-1].bias[3] = 2.0
        other = depth_of(m(fs))
        assert not torch.allclose(other[:, 1:], base[:, 1:])
        held = {}
        streamed = stream_depth(m, fs, 2, amp=False, scale_out=held)
        assert np.allclose(streamed, other[0, ..., 0].numpy(), rtol=1e-4, atol=1e-5)
        # the evaluation gets the histogram of every frame, not only its mean
        assert held["readout_probs"].shape == (5, 16)
        np.testing.assert_allclose(
            held["readout_probs"] @ head.centers.numpy(), held["readout_log"], atol=1e-5
        )
        carry = StreamCarry()
        m(fs[:2], carry=carry)
        assert carry.scale_prev.shape == (1, 16)
        assert float(carry.scale_prev.sum()) == pytest.approx(1.0, abs=1e-5)
    m.train()
    out = m(fs)
    loss = scale_readout_loss(out.ress, fs, ScaleTarget.ORACLE, centers=head.centers)
    (g,) = torch.autograd.grad(loss, head.net[-1].bias)
    assert float(g.abs().max()) > 0
    for bad in (dict(bins=16, sigma=True), dict(bins=1)):
        with pytest.raises(ValueError, match="bins"):
            ScaleTokenCfg(**ORACLE, carry=ScaleCarry.READOUT, **bad).validate()
    with pytest.raises(ValueError, match="bins"):
        ScaleTokenCfg(
            enabled=True, readout=ScaleReadout.NONE, readout_weight=0, bins=16
        ).validate()
