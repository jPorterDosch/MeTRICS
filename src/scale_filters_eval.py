"""Classical scale filters on a finished scale_drift.py dropout run, without a
GPU: last measurement, EMA, Kalman and histogram filters (eval.scale_filters)
applied to the run's per-frame scale measurements, each scored as the run's
own curves are -- the error against the frames since the last metric
observation, and on the frames where depth returns.

    python src/scale_filters_eval.py --run <scale_drift run> --out <dir>

Per curve of the run that has the measurement columns (scale_drift's log_gm,
z_log, z_var, z_n, z_patches, oracle_log; a run older than 2026-12-24 lacks one), the
prediction is read as exp(m_t) x shape_t and every filter estimates the
scale s_t of that shape from the fed frames' measurements z_t. The error of
an estimate is |s*_t - s_t|, s*_t the oracle scale of the shape on the scored
pixels; the model's own is |s*_t - m_t|. Each filter runs twice: on the scale
itself (absolute) and on the correction to the model's scale (residual).

Parameters (EMA's alpha; the filters' process variance q and the factor on
the measurement variance R) are chosen on the run's LAST --tune-clips clips,
by the median error after the first fed frame, and everything reported is on
the other clips. The histogram filter is reported three times, read as its
mean, its median and its mode. Kalman and histogram beliefs are also scored
as distributions over s*_t (NLL, CRPS, coverage of the 90% interval), under
the parameters above and under those with the least CRPS on the tuning clips
("crps_tuned"): the point error does not say how wide a belief should be.

The model's own belief, where it has one, is scored the same way
(model_belief): a Gaussian readout as a Gaussian; a histogram readout (the
run's readout_hist.npz) as the histogram it is, next to the Gaussian of its
mean and sigma, and read as its mean, its median and its mode.

Writes <out>/filters.json and <out>/filters_retention.png.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval import scale_belief as SB  # noqa: E402
from eval import scale_filters as SF  # noqa: E402

ALPHAS = (0.5, 0.7, 0.8, 0.9, 0.95)
QS = tuple(10.0**e for e in np.arange(-6.0, -1.9, 0.5))  # per-frame variance of s
# below 1: sensor points that share a patch count as one sample, and their
# errors need not be shared (measurement_variance)
R_SCALES = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
# variance of z_t that its pixels do not show (measurement_variance); 0.01 is
# a 10% error of the whole frame. Up to 0.1: with a 10% frame noise the
# beliefs tuned by CRPS chose 0.03 when it was the largest offered.
R_FLOORS = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
JUMPS = (0.0, 0.01)
# bins of the histogram filter: 0.01 wide on a correction, 0.02 on a scale.
# A belief left without depth spreads until it fills the bins, and its mean
# and median then sit in their middle. On a correction that middle is 0, the
# model's own scale. On a scale it must not be a good guess of the dataset
# (bins from 10 cm to 20 m had theirs at 1.4 m, a ScanNet room, and a filter
# tuned to forget everything scored better than one that remembered): 1 cm to
# 1 km, the middle at 3.2 m.
EDGES = {
    "residual": np.linspace(-1.0, 1.0, 201),
    "absolute": np.linspace(math.log(0.01), math.log(1000.0), 577),
}
LEVEL = 0.9


def estimates(kind: str, mode: str, params: dict, clip: dict) -> dict:
    """One filter on one clip ([S] arrays m, z, z_var, z_samples): {"point": [S]
    estimate of s_t, plus "var" (Kalman) or "probs" and "edges" (histogram,
    the edges of frame t being edges + shift[t])}."""
    base = clip["m"] if mode == "residual" else np.zeros_like(clip["m"])
    x = clip["z"] - base
    R = SF.measurement_variance(
        clip["z_var"],
        clip["z_samples"],
        params.get("r_scale", 1.0),
        params.get("r_floor", 0.0),
    )
    if kind == "hold":
        out = {"point": SF.hold(x)}
    elif kind == "ema":
        out = {"point": SF.ema(x, params["alpha"])}
    elif kind == "kalman":
        mean, var = SF.kalman(x, R, params["q"])
        out = {"point": mean, "var": var}
    else:
        probs = SF.histogram(x, R, params["q"], EDGES[mode], jump=params["jump"])
        rule = kind.partition("_")[2] or "mean"
        out = {
            "point": SF.histogram_points(probs, EDGES[mode])[rule],
            "probs": probs,
            "edges": EDGES[mode],
            "shift": base,
        }
    if mode == "residual":
        # no measurement yet: the model's own scale, a zero correction
        out["point"] = np.where(np.isfinite(out["point"]), out["point"], 0.0)
    out["point"] = out["point"] + base
    return out


GRIDS = {
    "hold": [{}],
    "ema": [{"alpha": a} for a in ALPHAS],
    "kalman": [
        {"q": q, "r_scale": r, "r_floor": f}
        for q, r, f in itertools.product(QS, R_SCALES, R_FLOORS)
    ],
}
# the histogram filter read as its mean, its median and its mode: three
# filters, each tuned on its own. Its mean is pulled to the middle of the bins
# by whatever mass the `jump` spreads over them in a gap without depth, so the
# jump is tuned too (0: a random walk only).
for _rule in ("", "_median", "_mode"):
    GRIDS[f"histogram{_rule}"] = [
        {"q": q, "r_scale": r, "r_floor": f, "jump": j}
        for q, r, f, j in itertools.product(QS, R_SCALES, R_FLOORS, JUMPS)
    ]
BELIEFS = ("kalman", "histogram")  # scored as distributions too


def errors(kind, mode, params, clips) -> np.ndarray:
    """[clips, S] |s* - estimate|."""
    return np.stack(
        [np.abs(c["oracle"] - estimates(kind, mode, params, c)["point"]) for c in clips]
    )


def after_first_fed(err: np.ndarray, fed: np.ndarray) -> float:
    """Median error over the frames from the first fed one on."""
    values = err[:, int(np.flatnonzero(fed)[0]) :]
    return float(np.nanmedian(values)) if np.isfinite(values).any() else math.inf


# the grid search over worker processes (--workers; None: in this one). The
# scores come back in the grid's order, so the choice is the same either way.
POOL = None


def _scores(score, kind, mode, *rest) -> list[float]:
    """score(kind, mode, params, *rest) of every parameter set of the grid."""
    job = functools.partial(_score_one, score, kind, mode, rest)
    if POOL is None or len(GRIDS[kind]) == 1:
        return [job(p) for p in GRIDS[kind]]
    return POOL.map(job, GRIDS[kind], chunksize=4)


def _least(scores: list[float]) -> int:
    """Index of the least score, the first on a tie; a NaN never wins."""
    return int(np.argmin(np.nan_to_num(np.array(scores, float), nan=np.inf)))


def _score_one(score, kind, mode, rest, params) -> float:
    return score(kind, mode, params, *rest)


def _point_score(kind, mode, params, clips, fed) -> float:
    return after_first_fed(errors(kind, mode, params, clips), fed)


def _crps_score(kind, mode, params, clips) -> float:
    cal = calibration(kind, mode, params, clips)
    return math.inf if cal is None else cal["crps_mean"]


def tune(kind, mode, clips, fed) -> dict:
    """The grid's parameters with the least after_first_fed error (the first
    of them, on a tie)."""
    scores = _scores(_point_score, kind, mode, clips, fed)
    return GRIDS[kind][_least(scores)]


def tune_crps(kind, mode, clips) -> dict:
    """The grid's parameters with the least mean CRPS of the belief. The
    point error does not say how wide a belief should be (many q and R give
    the same mean), so a belief is scored as a distribution under these."""
    scores = _scores(_crps_score, kind, mode, clips)
    return GRIDS[kind][_least(scores)]


def calibration(kind, mode, params, clips) -> dict | None:
    """NLL, CRPS and the LEVEL interval's coverage of a filter's belief over
    s*_t, on every frame with both (None for a point filter)."""
    if kind not in BELIEFS:
        return None
    nll, crps, inside = [], [], []
    for c in clips:
        est = estimates(kind, mode, params, c)
        for t, target in enumerate(c["oracle"]):
            if not np.isfinite(target):
                continue
            if kind == "kalman":
                mu, var = est["point"][t], est["var"][t]
                if not np.isfinite(var):
                    continue
                sigma = math.sqrt(var)
                nll.append(SB.gaussian_nll(mu, sigma, target))
                crps.append(SB.gaussian_crps(mu, sigma, target))
                low, high = SB.gaussian_interval(mu, sigma, LEVEL)
            else:
                probs = est["probs"][t]
                if not np.isfinite(probs).all():
                    continue
                edges = est["edges"] + est["shift"][t]
                nll.append(SB.histogram_nll(edges, probs, target))
                crps.append(SB.histogram_crps(edges, probs, target))
                low, high = SB.histogram_interval(edges, probs, LEVEL)
            inside.append(low <= target <= high)
    return _calibration(nll, crps, inside)


def _calibration(nll: list, crps: list, inside: list) -> dict | None:
    """The scores of a belief over its frames; None without a frame."""
    if not nll:
        return None
    nll = np.array(nll)
    return {
        "nll_median": float(np.median(nll)),
        # a histogram that puts no mass on the target has an infinite NLL
        "nll_infinite": float(np.mean(~np.isfinite(nll))),
        "crps_mean": float(np.mean(crps)),
        f"coverage_{int(LEVEL * 100)}": float(np.mean(inside)),
        "frames": len(nll),
    }


def _measured(clip: dict) -> np.ndarray:
    """[S] bool: the frames from the clip's first measurement on. A filter has
    no belief before it (calibration skips those frames), so the model's own
    belief is scored on the same frames."""
    return np.cumsum(np.isfinite(clip["z"])) > 0


def r_check(clips) -> dict:
    """Is R_t the variance of z_t - s*_t? Their ratio on the fed frames: 1 if
    the pixel variance over the fed patches says how wrong a measurement of
    the frame's scale is, above 1 where it is too confident."""
    resid, R = [], []
    for c in clips:
        ok = np.isfinite(c["z"]) & np.isfinite(c["oracle"])
        resid += list((c["z"] - c["oracle"])[ok])
        R += list(SF.measurement_variance(c["z_var"], c["z_samples"])[ok])
    if not resid:
        return {}
    resid = np.array(resid)
    return {
        "residual_mean": float(resid.mean()),
        "residual_var": float(resid.var()),
        "R_mean": float(np.mean(R)),
        "ratio": float(np.mean(resid**2) / np.mean(R)),
        "frames": len(resid),
    }


def model_belief(clips: list[dict], fed: np.ndarray) -> dict | None:
    """The model's own belief scored as the filters' beliefs are
    (calibration), with its sigma against the frames since the last metric
    observation. None for a model without a sigma. Nothing is tuned here: the
    belief is what training made it.

    "calibration_gaussian": the Gaussian of mean m_t (the scale of the
    model's output) and the readout's sigma (clip["sigma"]) -- the belief
    itself for a Gaussian readout. For a histogram readout, the Gaussian with
    the mean and the sigma of the histogram AS IT IS SCORED here (flat bins,
    a variance of width^2 / 12 each; the readout's own sigma counts a bin as
    a triangle, width^2 / 6, and would be 1.4 times wider on a one-bin
    belief): the two scores then differ by the shape alone.

    A histogram readout (clip["probs"], [S, K] over clip["centers"]) is also
    scored as a histogram: its mass in bin k uniform over centre_k +- half a
    bin, the density the histogram filter is scored with. The bins are moved
    by m_t minus the histogram's mean, so its mean is m_t as the Gaussian's
    is (nothing, where the output's scale is the readout). "calibration" is
    then this score, and "readouts" the error |s*_t - estimate| over the
    frames from the first fed one of the histogram read as its mean (m_t),
    its median and its mode: what the shape of the belief is worth beyond its
    two moments, and whether another reading of it is a better scale."""
    nll, crps, inside = [], [], []
    for c in clips:
        ok = np.isfinite(c["oracle"]) & np.isfinite(c["sigma"]) & np.isfinite(c["m"])
        ok &= _measured(c)
        for mu, sigma, target in zip(c["m"][ok], c["sigma"][ok], c["oracle"][ok]):
            nll.append(SB.gaussian_nll(mu, sigma, target))
            crps.append(SB.gaussian_crps(mu, sigma, target))
            low, high = SB.gaussian_interval(mu, sigma, LEVEL)
            inside.append(low <= target <= high)
    gaussian = _calibration(nll, crps, inside)
    if gaussian is None:
        return None
    out = {
        "kind": "gaussian",
        "calibration": gaussian,
        "calibration_gaussian": gaussian,
        "sigma_since_fed": SB.retention(np.stack([c["sigma"] for c in clips]), fed),
    }
    if any(c.get("probs") is None for c in clips):
        return out
    nll, crps, inside = [], [], []
    moments = ([], [], [])  # the Gaussian of the same two moments
    errors = {"mean": [], "median": [], "mode": []}
    for c in clips:
        centers = c["centers"]
        width = centers[1] - centers[0]
        edges = np.r_[centers - width / 2, centers[-1] + width / 2]
        points = SF.histogram_points(c["probs"], edges)
        shift = c["m"] - points["mean"]
        spread = (c["probs"] * (centers[None] - points["mean"][:, None]) ** 2).sum(1)
        sigmas = np.sqrt(spread + width**2 / 12)
        for rule, err in errors.items():
            err.append(np.abs(c["oracle"] - (points[rule] + shift)))
        ok = np.isfinite(c["oracle"]) & np.isfinite(shift) & _measured(c)
        for t in np.flatnonzero(ok):
            moved, probs, target = edges + shift[t], c["probs"][t], c["oracle"][t]
            nll.append(SB.histogram_nll(moved, probs, target))
            crps.append(SB.histogram_crps(moved, probs, target))
            low, high = SB.histogram_interval(moved, probs, LEVEL)
            inside.append(low <= target <= high)
            mu, sigma = c["m"][t], sigmas[t]
            moments[0].append(SB.gaussian_nll(mu, sigma, target))
            moments[1].append(SB.gaussian_crps(mu, sigma, target))
            low, high = SB.gaussian_interval(mu, sigma, LEVEL)
            moments[2].append(low <= target <= high)
    histogram = _calibration(nll, crps, inside)
    if histogram is None:
        return out
    out["kind"] = "histogram"
    out["calibration"] = histogram
    out["calibration_gaussian"] = _calibration(*moments)
    out["readouts"] = {
        rule: {
            "after_first_fed": after_first_fed(np.stack(err), fed),
            "since_fed": SB.retention(np.stack(err), fed),
        }
        for rule, err in errors.items()
    }
    return out


def sigma_gain(
    probe: list[dict], clips: dict, params: dict | None = None, draws: int = 1000
) -> dict | None:
    """The sigma intervention (scale_drift --sigma-probe) of one curve: the
    gain the model gives a measurement, against what was added to the log
    sigma it carried.

    A probed frame was run with its depth (readout a) and without (readout
    b), everything else the same. The measurement asked for the scale z_t
    (the fed pixels' scale of the shape, per_frame.csv's z_log): it asked the
    model to move by z_t - b, and the model moved by a - b. The gain K is the
    least-squares slope of the second on the first over every probed frame,

        K = sum (a - b)(z - b) / sum (z - b)^2,

    so a frame whose measurement agrees with the model (nothing to take a
    share of) weighs nothing, without a threshold. A Kalman filter's gain is
    P / (P + R), rising with the prior variance P. A model that USES its
    sigma shows a K rising with delta; one that only reports a sigma shows a
    flat K.

    `probe`: sigma_probe.csv's rows of the curve as dicts; `clips`: {clip
    name: its scale_filters clip}. Returns per delta K with its 95% interval
    over clips (`draws` resamples of the clips) and the Kalman gain of the
    same frames, pooled with the same weights (z - b)^2; plus `rising`, the share of the resamples whose K at the
    largest delta is above that at the smallest.

    The Kalman gain is that of the filter the curve's beliefs are compared
    with: `params` are its tuned q, r_scale and r_floor (evaluate's CRPS-tuned
    absolute Kalman filter). R_t is measurement_variance under them -- the
    raw pixel variance alone is far too sure of a measurement (r_check), and
    its gain would sit at 1 whatever the sigma -- and the prior is the
    carried belief after one step of the walk,
    P = exp(2 probed log sigma) + q, the probed log sigma that of the state
    the frame was really given (carried + delta for a Gaussian; what widening
    reached for a histogram)."""
    params = params or {}
    points: dict = {}
    for row in probe:
        key = (row["clip"], row["frame"], row["delta"])
        points.setdefault(key, {})[int(row["fed"])] = row
    # per delta, per clip: [frames, 3] of (a - b, z - b, the Kalman gain)
    moves: dict = {}
    for (clip, frame, delta), pair in points.items():
        if set(pair) != {0, 1} or clip not in clips:
            continue
        c = clips[clip]
        z, prior = c["z"][frame], pair[0]["readout_log"]
        if not np.isfinite(z):
            continue
        P = math.exp(2.0 * pair[1]["probed_log_sigma"])
        P += params.get("q", 0.0)
        R = float(
            SF.measurement_variance(
                c["z_var"][frame],
                c["z_samples"][frame],
                params.get("r_scale", 1.0),
                params.get("r_floor", 0.0),
            )
        )
        row = (pair[1]["readout_log"] - prior, z - prior, P / (P + R))
        moves.setdefault(delta, {}).setdefault(clip, []).append(row)
    deltas = sorted(moves)
    names = sorted({name for d in deltas for name in moves[d]})

    def slope(delta, chosen) -> float:
        rows = np.concatenate([moves[delta][n] for n in chosen if n in moves[delta]])
        asked = float((rows[:, 1] ** 2).sum())
        return float((rows[:, 0] * rows[:, 1]).sum()) / asked if asked > 0 else math.nan

    if not deltas or not all(np.isfinite(slope(d, names)) for d in deltas):
        return None
    rng = np.random.default_rng(0)
    resampled = np.array(
        [
            [slope(d, chosen) for d in deltas]
            for chosen in rng.choice(names, size=(draws, len(names)))
        ]
    )
    low, high = np.nanpercentile(resampled, [2.5, 97.5], axis=0)
    out = {
        "deltas": deltas,
        "clips": len(names),
        "gain": [],
        "kalman_gain": [],
        "kalman_params": params,
    }
    for i, d in enumerate(deltas):
        rows = np.concatenate(list(moves[d].values()))
        asked = rows[:, 1] ** 2
        out["gain"].append(
            {
                "gain": slope(d, names),
                "ci_low": float(low[i]),
                "ci_high": float(high[i]),
                "frames": len(rows),
            }
        )
        # the slope the filter's own moves K_t (z_t - b) would have given:
        # the same weights as the model's, so the two levels compare
        out["kalman_gain"].append(float((rows[:, 2] * asked).sum() / asked.sum()))
    out["rising"] = float(np.mean(resampled[:, -1] > resampled[:, 0]))
    return out


def evaluate(clips: list[dict], fed: np.ndarray, tune_clips: int) -> dict:
    """Every filter in both modes on one curve's clips: tuned on the last
    `tune_clips`, reported on the others."""
    report, tuning = clips[:-tune_clips], clips[-tune_clips:]
    model = np.stack([np.abs(c["oracle"] - c["m"]) for c in report])

    def scored(err):
        return {
            "after_first_fed": after_first_fed(err, fed),
            "since_fed": SB.retention(err, fed),
            "on_return": SB.return_errors(err, fed),
        }

    out = {
        "clips_reported": len(report),
        "clips_tuned": len(tuning),
        "r_check": r_check(report),
        "model": scored(model),
        # the model's own belief, on the clips the filters are reported on
        "model_belief": model_belief(report, fed),
        "filters": {},
    }
    for mode, kind in itertools.product(("absolute", "residual"), GRIDS):
        params = tune(kind, mode, tuning, fed)
        entry = {"params": params, **scored(errors(kind, mode, params, report))}
        entry["calibration"] = None
        if kind in BELIEFS:
            # the belief under the parameters of the point estimate, and under
            # those tuned for the belief itself
            entry["calibration"] = calibration(kind, mode, params, report)
            best = tune_crps(kind, mode, tuning)
            entry["crps_tuned"] = {
                "params": best,
                "after_first_fed": after_first_fed(
                    errors(kind, mode, best, report), fed
                ),
                "calibration": calibration(kind, mode, best, report),
            }
        out["filters"][f"{mode}/{kind}"] = entry
    return out


def plot(results: dict, window: int, out: Path) -> None:
    """filters_retention.png: per curve a row, absolute | residual; the error
    against the frames since the last metric observation."""
    fig, axes = plt.subplots(
        len(results),
        2,
        figsize=(13, 4.2 * len(results)),
        squeeze=False,
        constrained_layout=True,
    )
    colors = {
        "hold": "#6b7280",
        "ema": "#e8590c",
        "kalman": "#16a34a",
        "histogram": "#9333ea",
        "histogram_median": "#db2777",
        "histogram_mode": "#0891b2",
    }
    for row, (label, res) in zip(axes, results.items(), strict=True):
        for ax, mode in zip(row, ("absolute", "residual"), strict=True):
            r = res["model"]["since_fed"]
            ax.plot(r["gap"], r["median"], color="#2563eb", linewidth=2, label="model")
            for kind, color in colors.items():
                r = res["filters"][f"{mode}/{kind}"]["since_fed"]
                ax.plot(r["gap"], r["median"], color=color, linewidth=1.3, label=kind)
                ax.fill_between(
                    r["gap"], r["ci_low"], r["ci_high"], color=color, alpha=0.1
                )
            # as scale_drift.plot_retention: gap `window` still has it cached
            ax.axvline(window + 0.5, color="#9ca3af", linestyle=":", linewidth=1)
            ax.set_title(f"{label}: {mode} filters", fontsize=9)
            ax.set_xlabel("frames since the last metric observation")
            ax.set_ylabel("|s* - s|  (log scale error)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, frameon=False)
    fig.savefig(out / "filters_retention.png", dpi=150)
    plt.close(fig)


def load(run: Path) -> tuple[dict, dict]:
    """(summary.json, {label: (clips, fed mask)}) of a scale_drift dropout
    run, for its curves that withhold depth and have the measurements."""
    import scale_drift as SD

    with open(run / "summary.json") as f:
        summary = json.load(f)
    beliefs = SD.read_histograms(run / "readout_hist.npz")
    header, rows = SD.read_rows(run / "per_frame.csv")
    missing = [name for name in SD.MEASUREMENTS if name not in header]
    if missing:
        raise ValueError(f"{run}/per_frame.csv has no {missing}: rerun scale_drift.py")
    series = SD.group(header, rows, ("curve", "clip"))
    curves = {}
    for spec in summary["curve_specs"]:
        curve = SD.Curve(**spec)
        clips = [
            {
                "m": v["log_gm"],
                "z": v["z_log"],
                "z_var": v["z_var"],
                "z_samples": np.nan_to_num(v["z_patches"]),
                "oracle": v["oracle_log"],
                # sigma of a Gaussian readout; NaN without one, or before the column
                "sigma": np.exp(
                    v.get("readout_log_sigma", np.full(len(v["z_log"]), np.nan))
                ),
                "name": name,
                # a histogram readout's [S, K] bin probabilities; None without
                "probs": beliefs.get(label, {}).get("clips", {}).get(name),
                "centers": beliefs.get(label, {}).get("centers"),
            }
            for (label, name), v in series.items()
            if label == curve.label
        ]
        # a curve that takes no depth (a raw base model) was never withheld
        # any: its views, and so its measurements, carry depth on every frame
        if (
            curve.takes_depth
            and curve.withholds
            and clips
            and np.isfinite(clips[0]["z"]).any()
        ):
            curves[curve.label] = (clips, curve.fed_mask(len(clips[0]["m"])))
    return summary, curves


def load_probe(run: Path) -> dict:
    """{curve label: sigma_probe.csv's rows as dicts}; {} for a run without
    the sigma intervention."""
    import scale_drift as SD

    path = run / "sigma_probe.csv"
    if not path.exists():
        return {}
    header, rows = SD.read_rows(path)
    out: dict = {}
    for row in rows:
        record = dict(zip(header, row, strict=True))
        out.setdefault(record["curve"], []).append(record)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--tune-clips", type=int, default=0, help="clips to tune on (default: half)"
    )
    ap.add_argument(
        "--workers", type=int, default=1, help="processes of the grid search"
    )
    args = ap.parse_args()
    if args.workers > 1:
        import multiprocessing

        global POOL
        POOL = multiprocessing.get_context("fork").Pool(args.workers)
    summary, curves = load(args.run)
    if not curves:
        raise ValueError(f"{args.run}: no curve that withholds depth has measurements")
    results = {}
    probes = load_probe(args.run)
    for label, (clips, fed) in curves.items():
        n = args.tune_clips or len(clips) // 2
        if not 0 < n < len(clips):
            raise ValueError(f"--tune-clips {n}: {label} has {len(clips)} clips")
        results[label] = evaluate(clips, fed, n)
        if label in probes:
            # every clip: nothing of the intervention is tuned
            kalman = results[label]["filters"]["absolute/kalman"]
            results[label]["sigma_gain"] = sigma_gain(
                probes[label],
                {c["name"]: c for c in clips},
                kalman["crps_tuned"]["params"],
            )
        print(f"[filters] {label}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    plot(results, summary["window"], args.out)
    with open(args.out / "filters.json", "w") as f:
        json.dump(
            {
                "run": str(args.run),
                "window": summary["window"],
                "density": summary.get("density"),
                "noise": summary.get("settings", {}).get("noise"),
                "grids": {
                    "alpha": ALPHAS,
                    "q": QS,
                    "r_scale": R_SCALES,
                    "r_floor": R_FLOORS,
                    "jump": JUMPS,
                },
                "curves": results,
            },
            f,
            indent=2,
        )
    print(f"[filters] wrote {args.out}")


if __name__ == "__main__":
    main()
