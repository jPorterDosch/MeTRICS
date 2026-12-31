#!/bin/bash
#SBATCH --job-name=scale_belief
#SBATCH --account=isaac-utk0256
#SBATCH --partition=campus-gpu-bigmem
#SBATCH --qos=campus-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/nfs/home/jdosch1/brown-visual-computing/MeTRICS/logs/scale_belief_%j.out
#SBATCH --error=/nfs/home/jdosch1/brown-visual-computing/MeTRICS/logs/scale_belief_%j.out
# =============================================================================
# One condition of the scale-belief comparison: does a model that carries a
# belief over its global log scale (train_scale_token_sweep.sh arms 12-14, 16)
# hold and recover the scale better than a point estimate (arm 7) when the
# sparse depth comes and goes?
#
# Two steps on one node, every run of RUNS under the same condition:
#   1. scale_drift.py (GPU): each run streamed over the clips, fed the sparse
#      depth on the frames of SCHEDULE only, plus (FED=1) the same run fed on
#      every frame as its reference. Records per frame the scale the output
#      has, the scale the fed depth measures and, for a run that carries a
#      belief, its sigma; with PROBE, the sigma intervention (sigma_probe.csv).
#   2. scale_filters_eval.py (CPU): the classical filters (hold, EMA, Kalman,
#      histogram) on each run's own measurements, tuned on half the clips and
#      reported on the other half, next to the model: error by frames since
#      the depth was last fed, error on its return, and for the beliefs NLL,
#      CRPS and coverage. Writes <OUT>/filters/filters.json and the plots.
#
# RUNS (required): "LABEL=RUN_DIR;LABEL=RUN_DIR;...", a run directory holding
#   checkpoint-last.pth. The labels are the curve names in every output.
# SCHEDULE   the frames that are fed, scale_drift's `@fed:` syntax (default
#            0-20,100-120: fed, an 80-frame gap, fed again; fits the 128-frame
#            clips of the sensor sets as well as ScanNet's 192)
# DATASET    scannet (default), hammer, kitti_sensor, void_*: the clips
# SENSOR     feed what this sensor recorded (hammer: d435, l515, tof;
#            kitti_sensor: velodyne) instead of a draw from the GT
# DENSITY    share of the frame that is fed (unset: scale_drift's default, 5%
#            for a draw, the whole map for a sensor)
# NOISE      corruptions of the fed depth, space separated, in order
#            (eval/depth_noise.py), e.g. NOISE="frame:0.1 outlier:0.05:1"
# PROBE      deltas of the sigma intervention, e.g. PROBE="-1 1" (unset: off)
# FED=0      leave out the fed-on-every-frame reference of each run
# WINDOW     KV window (default 8, what the runs train with)
# MAX_CLIPS  0 = all (default)
# NAME       output folder name (default: built from the condition)
# OUT        output folder (default: .../eval_jd/scale_belief/<NAME>)
# DRY=1      print the two commands and stop: run it on a login node to check
#            a condition before it is queued
#
#   R=/lustre/isaac24/proj/UTK0516/metrics_data/checkpoints_jd/metric_scale_token_sweep
#   RUNS="Token=$R/<arm 7>;Scalar=$R/<arm 13>;Gaussian=$R/<arm 14>;Histogram=$R/<arm 16>" \
#       PROBE="-1 1" sbatch experiments/all_datasets_finetune/scale_belief_eval.sh
#   RUNS=... NOISE="frame:0.1" sbatch ...                    # noisy measurements
#   RUNS=... DATASET=hammer SENSOR=d435 sbatch ...           # a real sensor
#   RUNS=... MAX_CLIPS=2 sbatch -p ai-tenn-debug -q ai-tenn-debug \
#       --gres=gpu:h100:1 --time=01:00:00 ...                # smoke
#
# A40 / H100 only: our model was benchmarked in bf16.
# =============================================================================
set -euo pipefail

# the checkout sbatch was run from (a worktree runs its own code)
REPO=${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}
RUNS=${RUNS:?RUNS="LABEL=RUN_DIR;LABEL=RUN_DIR;..." is required}
SCHEDULE=${SCHEDULE:-0-20,100-120}
DATASET=${DATASET:-scannet}
SENSOR=${SENSOR:-}
DENSITY=${DENSITY:-}
NOISE=${NOISE:-}
PROBE=${PROBE:-}
FED=${FED:-1}
WINDOW=${WINDOW:-8}
MAX_CLIPS=${MAX_CLIPS:-0}
DRY=${DRY:-0}

if [ -z "${NAME:-}" ]; then
    NAME=${DATASET}${SENSOR:+_$SENSOR}${DENSITY:+_d$DENSITY}_fed$SCHEDULE
    [ -z "$NOISE" ] || NAME=${NAME}_$NOISE
    [ "$MAX_CLIPS" = 0 ] || NAME=${NAME}_clips$MAX_CLIPS
    NAME=$(printf '%s' "$NAME" | tr -cs 'A-Za-z0-9.-' '_' | sed 's/_$//')_w$WINDOW
fi
OUT=${OUT:-/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/scale_belief/$NAME}

CURVES=()
IFS=';' read -ra PAIRS <<< "$RUNS"
for pair in "${PAIRS[@]}"; do
    label=${pair%%=*}
    run=${pair#*=}
    [ -n "$label" ] && [ "$label" != "$pair" ] \
        || { echo "[fatal] RUNS entry '$pair' is not LABEL=RUN_DIR" >&2; exit 1; }
    [ -f "$run/checkpoint-last.pth" ] \
        || { echo "[fatal] no checkpoint-last.pth in $run" >&2; exit 1; }
    CURVES+=(--curve "$label=$run@fed:$SCHEDULE")
    [ "$FED" = 1 ] && CURVES+=(--curve "$label (fed)=$run")
done

DRIFT=(python scale_drift.py --out "$OUT" --window "$WINDOW" --max-clips "$MAX_CLIPS"
       --dataset "$DATASET" "${CURVES[@]}")
[ -z "$SENSOR" ] || DRIFT+=(--sensor "$SENSOR")
[ -z "$DENSITY" ] || DRIFT+=(--density "$DENSITY")
for n in $NOISE; do DRIFT+=(--noise "$n"); done
# word-split on purpose: one delta per word
# shellcheck disable=SC2206
[ -z "$PROBE" ] || DRIFT+=(--sigma-probe $PROBE)
FILTERS=(python scale_filters_eval.py --run "$OUT" --out "$OUT/filters"
         --workers "${SLURM_CPUS_PER_TASK:-1}")

if [ "$DRY" = 1 ]; then
    printf '%q ' "${DRIFT[@]}"; echo
    printf '%q ' "${FILTERS[@]}"; echo
    exit 0
fi

[ -e "$OUT/summary.json" ] && { echo "[fatal] $OUT already has results; set OUT or NAME" >&2; exit 1; }

export PATH=/nfs/home/jdosch1/.pyenv/versions/3.11.13/envs/metrics/bin:$PATH
ENVS=/lustre/isaac24/proj/UTK0516/metrics_data/envs_jd
export PYTHONPATH="$ENVS/baselines_pydeps:$ENVS/diffusers_overlay${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH=/nfs/home/jdosch1/.local/lib:${LD_LIBRARY_PATH:-}  # libbz2 shim
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "[belief] REPO=$REPO HEAD=$(git -C "$REPO" rev-parse --short HEAD) dirty=$(git -C "$REPO" status --porcelain -- src | wc -l)"
echo "[belief] OUT=$OUT"
cd "$REPO/src"

# set -e: a failed stream stops here, so the filters never read half a run
"${DRIFT[@]}"
"${FILTERS[@]}"
echo "[belief] done -> $OUT/filters/filters.json"
