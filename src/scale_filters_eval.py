"""Classical scale filters on a finished scale_drift.py dropout run, without a
GPU: last measurement, EMA, Kalman and histogram filters (eval.scale_filters)
applied to the run's per-frame scale measurements, each scored as the run's
own curves are -- the error against the frames since the last metric
observation, and on the frames where depth returns.

    python src/scale_filters_eval.py --run <scale_drift run> --out <dir>

Per curve of the run that has the measurement columns (scale_drift's log_gm,
z_log, z_var, z_n, oracle_log; a run older than 2026-12-19 has none), the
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

Writes <out>/filters.json and <out>/filters_retention.png.
"""

from __future__ import annotations

import argparse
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
R_SCALES = (1.0, 3.0, 10.0, 30.0, 100.0)
# variance of z_t that its pixels do not show (measurement_variance); 0.01 is
# a 10% error of the whole frame
R_FLOORS = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2)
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
    """One filter on one clip ([S] arrays m, z, z_var, z_n): {"point": [S]
    estimate of s_t, plus "var" (Kalman) or "probs" and "edges" (histogram,
    the edges of frame t being edges + shift[t])}."""
    base = clip["m"] if mode == "residual" else np.zeros_like(clip["m"])
    x = clip["z"] - base
    R = SF.measurement_variance(
        clip["z_var"],
        clip["z_n"],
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


def tune(kind, mode, clips, fed) -> dict:
    """The grid's parameters with the least after_first_fed error."""
    return min(
        GRIDS[kind], key=lambda p: after_first_fed(errors(kind, mode, p, clips), fed)
    )


def tune_crps(kind, mode, clips) -> dict:
    """The grid's parameters with the least mean CRPS of the belief. The
    point error does not say how wide a belief should be (many q and R give
    the same mean), so a belief is scored as a distribution under these."""

    def crps(p):
        cal = calibration(kind, mode, p, clips)
        return math.inf if cal is None else cal["crps_mean"]

    return min(GRIDS[kind], key=crps)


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


def r_check(clips) -> dict:
    """Is R_t the variance of z_t - s*_t? Their ratio on the fed frames: 1 if
    the pixel variance over the fed patches says how wrong a measurement of
    the frame's scale is, above 1 where it is too confident."""
    resid, R = [], []
    for c in clips:
        ok = np.isfinite(c["z"]) & np.isfinite(c["oracle"])
        resid += list((c["z"] - c["oracle"])[ok])
        R += list(SF.measurement_variance(c["z_var"], c["z_n"])[ok])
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
                "z_n": np.nan_to_num(v["z_n"]),
                "oracle": v["oracle_log"],
            }
            for (label, _), v in series.items()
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--tune-clips", type=int, default=0, help="clips to tune on (default: half)"
    )
    args = ap.parse_args()
    summary, curves = load(args.run)
    if not curves:
        raise ValueError(f"{args.run}: no curve that withholds depth has measurements")
    results = {}
    for label, (clips, fed) in curves.items():
        n = args.tune_clips or len(clips) // 2
        if not 0 < n < len(clips):
            raise ValueError(f"--tune-clips {n}: {label} has {len(clips)} clips")
        results[label] = evaluate(clips, fed, n)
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
