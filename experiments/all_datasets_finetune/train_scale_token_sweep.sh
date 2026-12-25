#!/bin/bash
#SBATCH --job-name=all_ds_scaletok
#SBATCH --account=isaac-utk0256
#SBATCH --partition=ai-tenn
#SBATCH --qos=ai-tenn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=3-00:00:00
#SBATCH --output=/nfs/home/jdosch1/brown-visual-computing/MeTRICS/logs/all_ds_scaletok_%A_%a.out
#SBATCH --error=/nfs/home/jdosch1/brown-visual-computing/MeTRICS/logs/all_ds_scaletok_%A_%a.out
# =============================================================================
# Scale-token ablation on the six-dataset mixture, after the depth-dropout
# drift run showed every depth-conditioned model losing its metric scale
# within ~30 frames of a dropout: median |log s| at frame 191 of 0.35 (tube
# run 50e636145fa9afbb) and 0.39 (conv-stem 960e8e2d2bc2b5cc), worse than the
# RGB-only LoRA arm (c46b17af477343ce, 0.07), while PromptDA holding its last
# depth frame reaches 0.19. Source: eval_jd/scale_drift/
# drop20_all_models_w20_v2/summary.json (100 ScanNet TAE clips, 5% tube
# draw, dropout at frame 20, KV window 20, A40; PromptDA job 6509066).
#
#   arm  scale token              readout     role
#   ---  -----------------------  ----------  --------------------------------
#    0   none                     -           control: the windowed training
#                                             and depth dropout alone
#    1   recurrent                aux         token carried across frames,
#                                             supervised by a train-only head
#    2   recurrent                factorised  depth = exp(readout) x depth
#                                             head: the token IS the scale
#    3   no carry                 aux         a token with no explicit carry:
#                                             it reaches past frames only
#                                             through attention to the cached
#                                             K/V (multi-hop, as every token
#                                             in every arm does)
#    4   as arm 2, readout target FRAME_MEDIAN_LOG (frame t's own median)
#    5   as arm 2, readout target P90_LOG (running 90th percentile)
#    6   as arm 0, mixed dropout kinds
#    7   as arm 2, mixed dropout kinds
#    8   as arm 2, with the ray direction head (--ray-head.enabled)
#    9   scale belief, matched baseline: as arm 2, the depth head's map
#        normalised to mean log 0 (--scale-token.normalise), the readout
#        trained towards the oracle (the scale that shape needs on the GT),
#        the depth losses on the shape at the oracle's scale
#   10   as arm 9, the token carrying only its readout to the next frame
#        (--scale-token.carry READOUT): the scalar bottleneck
#   11   as arm 10, the readout a Gaussian belief (--scale-token.sigma): a
#        second output, its log sigma, carried with the mean; the readout
#        loss is the belief's negative log likelihood of the oracle
#   12-14  as arms 9-11, mixed dropout kinds. THE MAIN COMPARISON of the
#        scale belief (2026-12-20), against arm 7 on the same long clips
#        (CLIP=128): the question is about depth that comes and goes, which
#        TAIL dropout on 16-frame clips never trains on. Arms 9-11 are their
#        16-frame TAIL controls. As arms 6-7: not on 16-frame clips.
#   15   as arm 10, the readout a histogram belief (--scale-token.bins
#        $HIST_BINS, default 256: bins 3.2% of the scale wide over log scale
#        -4 .. 4, the sharpest belief a sigma of 1.3%), its probabilities
#        carried; the readout loss is the cross
#        entropy against the oracle spread over its two nearest bin centres
#   16   as arm 15, mixed dropout kinds: with arms 12-14 the main comparison
#        (CLIP=128). Arm 15 is its 16-frame TAIL control.
#
# Arms 4-5 (readout-target ablation) change one flag each against arm 2 with
# the MEDIAN_LOG target. Its run e17ca03902b0a284 is from before Virtual KITTI
# 2 joined the mixture (below): rerun arm 2 with them.
#
# Arms 6-7 (2026-12-18) draw each cut clip's dropout shape from TAIL, LATE, GAP
# and PERIODIC (train.depth_dropout_kinds) at equal weight
# (train.depth_dropout_weights); half the clips still keep depth on every
# frame, as in every arm. DO NOT RUN THEM ON 16-FRAME CLIPS: PERIODIC then has
# a period of at most 8 frames, so the window always holds a fed frame, and
# the frames per cut clip whose fed frames have all left the window fall from
# 4.0 (TAIL alone) to 1.6 on average (simulated draws). They are for the long
# clips of truncated backpropagation (CLIP below) and their own clip-length
# controls: arms 0 and 2 on the same clips.
#
# CLIP=<frames> (unset: the 16-frame recipe above) sets the clip length of any
# arm. Above 16 frames the clip is trained by truncated backpropagation
# through time (train.bptt_chunk 16: a backward pass per 16 frames, the cache
# and the scale state carried across detached, one optimizer step per clip;
# memory stays that of 16 frames); up to 16 it is one backward pass, as
# before. It scales the rest of the recipe with the clip: the TAIL
# start is drawn in [1, CLIP/2 - 1], and an epoch holds 16/CLIP as many clips,
# so the frames shown, and roughly the wall clock, are those of the 16-frame
# arms, at 16/CLIP as many optimizer steps.
#
# HIGHRES=0 leaves ARKitScenes high-res out of the training mixture (the
# validation sets are unchanged). Its loader refuses clips of more than 32
# frames (arkitscenes.PARTITION_MIN_FRAMES): the low-res loader gives up every
# scene with a laser-GT run of 32 frames to the high-res one, so a high-res
# scene whose runs are all shorter than the clip would be sampled by neither.
# Little is lost: its runs are short (6,010 16-frame clips in 186 scenes,
# about 32 start frames a scene). So CLIP > 32 implies HIGHRES=0; the 16-frame
# controls of a long-clip arm set it
# too, so that the two train on the same datasets. The other five
# datasets keep their epoch sizes. Scenes with a clip of 128 frames at stride
# 1 (2026-12-18, jobs 6802086-89, eval_jd/clip_length_2026-12-18): ScanNet
# 1199, ARKitScenes low-res 4135, TartanAir 369, ScanNet++ 143 (228 at 16).
#
# ACCUM=<clips> (default 1) is --accum-iter: the gradient of that many clips
# per optimizer step. A long-clip arm takes one step per CLIP frames, so at the
# same epochs it takes 16/CLIP as many steps as a 16-frame arm, at the same
# learning rate. Its 16-frame controls therefore set ACCUM=CLIP/16: the same
# frames per step, the same number of steps and the same warmup. What still
# differs besides the clip length: the scenes long enough to give a clip
# (ScanNet++ above), and the gradient across chunk boundaries.
#
# Arm 8 adds the ray head (depth_cond.rays: every patch's ray direction in
# the frame's own camera, from the intrinsics alone, as an auxiliary loss) to
# arm 2, its control. RAY_WEIGHT=<w> sets --ray-head.weight (unset: the
# config's default). The loss is the angle in radians, so w x 0.035 is the
# term at a 2 degree error: choose w against the depth loss of arm 2.
#
# OFFCENTRE=<fraction> (unset: 0) is --train-dataset.aug-offcentre for any
# arm: each clip's crop is shifted off the principal point by up to that
# fraction of the image size, the intrinsics with it. Without it every
# training view's principal point is the image centre and the ray head is
# only ever shown the focal length. It changes the depth training data too
# (and narrows the field of view by up to 1 + 2 x fraction), so an arm with
# it needs its control with it: arms 2 and 8 at the same OFFCENTRE.
#
# FAULTS=<probability> (unset: 0) is --train.depth-fault-p for any arm: that
# share of the training clips is fed sparse depth with sensor faults
# (depth_cond/faults.py: holes and wrong depth on world-anchored surfaces, a
# range limit, depth-edge errors, outliers, speckle), the ground truth
# untouched. It changes what every arm is fed, so arms are compared at the
# same FAULTS.
#
# Virtual KITTI 2 is in every training mixture, with TartanAir's share of an
# epoch: driving scenes, the only ones in the mixture. A run from before it
# (2026-12-23) was trained on other data: no arm is compared with one, every
# arm of a comparison is rerun.
#
# DENSITY_RANGE="<lowest> <highest>" (unset: every clip at 5%) is
# --train.depth-density-range for any arm: each training clip is fed sparse
# depth on its own share of the patches, log-uniform between the two (as
# "0.001 0.9": from one patch to most of the frame, the span from
# visual-inertial points to a depth camera). Validation stays at 5%. It
# changes what every arm is fed, so arms are compared at the same
# DENSITY_RANGE.
#
# PLACEMENT=<WORLD|IMAGE|FRAME> (unset: WORLD) is --train.depth-fault-placement,
# where the surface regions of FAULTS stay over a clip: on the scene, on the
# image, or redrawn on every frame. IMAGE and FRAME are the controls of WORLD:
# the same regions on any one frame, so three runs of one arm that differ in
# PLACEMENT only say whether it matters what a hole is attached to.
#
#   CLIP=128 BENCH=0 REPO=<worktree> sbatch --array=0,2,6,7 ...
#   ACCUM=8 HIGHRES=0 BENCH=0 REPO=<worktree> sbatch --array=0,2 ...   # their 16-frame controls
#   CLIP=128 BENCH=0 REPO=<worktree> sbatch --array=12-14,16 ...   # the scale belief, against arm 7
#
# Every arm: the conv-stem encoder (PREFILL_CONV, the encoder sweep's best,
# 960e8e2d2bc2b5cc, no edge loss), token injection, LoRA, tube-mask sparsity,
# and the changes to training that the token needs to mean anything:
#   --train.window 8          the clip runs one frame at a time through a KV
#                             cache cut to the last 8 frames, the window these
#                             arms are also DEPLOYED with (scale_drift.py
#                             --window 8, the long-clip table), so training
#                             and deployment see the same cache. Close to the
#                             backbone's own 10-frame pretraining context.
#   --train-dataset.num-views 16
#                             clips long enough to evict: frame t sees frames
#                             t-8..t, so frames 9-15 run without frame 0 (the
#                             parallel forward on 10-frame clips never evicts)
#   --train.depth-dropout-p   half the clips lose their sparse depth from a
#   --train.depth-dropout-last-start 7
#                             random frame in [1, 7] on, so holding a scale
#                             without measurements is something training
#                             asks. A frame with NO fed frame left in its
#                             cache needs t >= dropout frame + 8, so the start
#                             is drawn early: every dropped clip then has
#                             8 - start such frames (frames 9-15 for a start
#                             at 1), where a start anywhere in [1, 15] gave
#                             them only to the 7 of 15 clips dropped by 7
#   --epochs 10               budgeted by frame exposures, not steps: 16-frame
#                             clips at 10 epochs (45,000 steps) show 1.07x the
#                             frames of the encoder sweep's 10-frame clips at
#                             15 (67,500), which also keeps an arm inside the
#                             3-day wall clock (cost below)
# Readout target (--scale-token.target, depth_cond/scale_token.py): a causal
# statistic of the valid GT depth over frames 0..t, L1, weight 0.1. The first
# pass (2026-11-02, runs 5637ae59 / f085e1af / d8849db1 / d867c3ad) used
# LOG_MEAN, the log of the mean depth, which far pixels dominate; the drift
# metric is a MEDIAN log ratio. The default is now MEDIAN_LOG (the pooled
# median log depth), and arms 1-3 were rerun with it (2026-11-09); arm 0 has
# no readout, so the target did not touch it. (All four predate Virtual KITTI
# 2 in the mixture, above.)
#
# Contrasts: 3 vs 0 = an extra (supervised) token, which also moves the
# pretrained output from step 0 (it starts as a copy of register 0); 1 vs 3 =
# the explicit carry; 2 vs 1 = factorised vs auxiliary readout.
#
# The end-of-run benchmark (bench_eval) streams with an UNBOUNDED cache, as
# for every other row of the main table: these arms train with 8 cached
# frames and are scored there with all of them. Arm 0 carries the same
# mismatch, so the contrasts above hold; a contrast against the encoder sweep
# mixes in the window change. Their deployment numbers come from window 8:
# scale_drift.py --window 8 (rerun the earlier models at 8 too, so every curve
# shares the deployment setting) and the long-clip table.
#
# Drift evaluation (scale_drift.py --window 8, dropout at 20), one curve per
# line, so the non-learned and training-free bars sit next to the token:
#   arm 0, window 8                 dropout training alone
#   arm 0 +ema0.9                   non-learned: the last fed scale, held
#   ovggt:<arm 0>                   training-free: OVGGT's anchored cache
#                                   (2026-10-31, conv-stem: 0.25 vs window 8's
#                                   0.38 at frame 191, scale_drift/
#                                   ovggt_cache_drop20_w8)
#   arms 1-3, window 8              the token
#   fed references of arms 0-1
# The question is the frames >= dropout + 8, where no fed frame is left in the
# cache: the token has to beat all three bars there. Needs a checkout with both
# the +ema curves (this branch) and the ovggt: source (feat/ovggt-ours).
#
#   sbatch --array=0-3 experiments/all_datasets_finetune/train_scale_token_sweep.sh
#   REPO=<worktree> sbatch --array=0-3 ...   # before the branch is merged
#   REPO=<worktree> sbatch --array=1-3 ...   # the median-target rerun of the token arms
#   BENCH=0 REPO=<worktree> sbatch --array=4,5 ...   # the readout-target ablation
#                             (BENCH=0: the end-of-run benchmark overran the
#                             3-day limit in both earlier passes)
#
# Extra arguments go to finetune_depth.py after the ones above (the last
# occurrence of a flag wins), e.g. a smoke run of two arms, a few steps each:
#
#   BENCH=0 REPO=<worktree> sbatch --array=1,2 -p ai-tenn-debug -q ai-tenn-debug \
#       --time=01:00:00 experiments/all_datasets_finetune/train_scale_token_sweep.sh \
#       --exp-group scale_token_smoke --epochs 1 \
#       --train-dataset.epoch-size 8 8 8 8 8 --val-dataset.epoch-size 4 4 4 4
#
# Cost (estimate, not measured): the conv-stem arm of the encoder sweep took
# 41 h 57 m on an H100 (job 6463259: 67,500 steps, ~1.9 s/step, with
# validation and the end-of-run benchmark). A 16-frame windowed step is
# estimated at ~1.8x, so 45,000 steps at ~3.4 s ~ 43 h + validation and
# benchmark, ~50 h per arm. The smoke run above measures the step time (and,
# with --print-freq 1, the logged max mem) before this is queued. BENCH=0
# skips the end-of-run benchmark.
# =============================================================================

set -euo pipefail

CLIP=${CLIP:-16}
ACCUM=${ACCUM:-1}
HIGHRES=${HIGHRES:-$([ "$CLIP" -gt 32 ] && echo 0 || echo 1)}
[ "$CLIP" -le 32 ] || [ "$HIGHRES" = 0 ] \
    || { echo "[fatal] ARKitScenes high-res has no clips of $CLIP frames (HIGHRES=0)"; exit 1; }

ARM_NAMES=(window_ctrl token_rec_aux token_rec_fact token_cache_aux
           token_rec_fact_frame_median token_rec_fact_p90
           window_ctrl_mixed token_rec_fact_mixed token_rec_fact_ray
           token_rec_oracle scalar_rec_oracle gauss_rec_oracle
           token_rec_oracle_mixed scalar_rec_oracle_mixed gauss_rec_oracle_mixed
           hist_rec_oracle hist_rec_oracle_mixed)
COMMON="--depth-cond.encoder PREFILL_CONV --train.window 8 --train-dataset.num-views 16 --train.depth-dropout-p 0.5 --train.depth-dropout-last-start 7"
FACT="--scale-token.enabled --scale-token.recurrent --scale-token.readout FACTORISED"
MIXED="--train.depth-dropout-kinds TAIL LATE GAP PERIODIC --train.depth-dropout-weights 1 1 1 1"
# the scale-belief ladder: the depth head's map normalised to mean log 0, the
# readout trained towards the scale that shape needs (the oracle), the depth
# losses on the shape at that scale. READOUT_WEIGHT overrides the 0.1 default.
# The readout's temporal loss is on (weight as the readout loss's): with the
# oracle target the depth losses, the temporal one included, no longer see the
# readout, so nothing else holds its change from frame to frame.
ORACLE="$FACT --scale-token.normalise --scale-token.target ORACLE --scale-token.temporal-weight 0.1"
HIST="--scale-token.carry READOUT --scale-token.bins ${HIST_BINS:-256}"
ARM_FLAGS=(
    "$COMMON --scale-token.no-enabled"
    "$COMMON --scale-token.enabled --scale-token.recurrent --scale-token.readout AUX"
    "$COMMON --scale-token.enabled --scale-token.recurrent --scale-token.readout FACTORISED"
    "$COMMON --scale-token.enabled --scale-token.no-recurrent --scale-token.readout AUX"
    "$COMMON $FACT --scale-token.target FRAME_MEDIAN_LOG"
    "$COMMON $FACT --scale-token.target P90_LOG"
    "$COMMON $MIXED --scale-token.no-enabled"
    "$COMMON $MIXED $FACT"
    "$COMMON $FACT --ray-head.enabled"
    "$COMMON $ORACLE"
    "$COMMON $ORACLE --scale-token.carry READOUT"
    "$COMMON $ORACLE --scale-token.carry READOUT --scale-token.sigma"
    "$COMMON $MIXED $ORACLE"
    "$COMMON $MIXED $ORACLE --scale-token.carry READOUT"
    "$COMMON $MIXED $ORACLE --scale-token.carry READOUT --scale-token.sigma"
    "$COMMON $ORACLE $HIST"
    "$COMMON $MIXED $ORACLE $HIST"
)

REPO=${REPO:-/nfs/home/jdosch1/brown-visual-computing/MeTRICS}  # a worktree before merge
DATA=/lustre/isaac24/proj/UTK0516/metrics_data/processed
# The datasets rebuilt as video are NOT under $DATA: metrics_data/processed is
# hqi-owned with mode drwxr-sr-x, so this uid cannot mkdir in it and the
# preprocess jobs ran with METRICS_PROCESSED_ROOT pointed at this sibling.
#
# $DATA still holds the PRE-REBUILD ScanNet++ (~143 thinned iPhone frames per
# scene plus DSLR stills, against ~637 contiguous iPhone frames here). Both
# load, so reading ScanNet++ from $DATA silently trains on the old selection.
REBUILT="${REBUILT:-/lustre/isaac24/proj/UTK0516/metrics_data/processed_jd}"
ARKIT_OUT="${ARKIT_OUT:-$REBUILT}"
VKITTI_ROOT="${VKITTI_ROOT:-/lustre/isaac24/proj/UTK0516/metrics_data/vkitti2/processed_vkitti}"
# its own group: four arms, one ladder
EXP_GROUP=metric_scale_token_sweep
CKPT_DIR="${CKPT_DIR:-/lustre/isaac24/proj/UTK0516/metrics_data/checkpoints_jd}"
PRETRAINED=${PRETRAINED:-/lustre/isaac24/proj/UTK0516/ckpt/checkpoints.pth}
BENCH=${BENCH:-1}
BENCH_ROOT=${BENCH_ROOT:-/lustre/isaac24/proj/UTK0516/metrics_data/eval_jd/bench}
BENCH_ARGS=()
[ "$BENCH" = 1 ] && BENCH_ARGS=(--bench.enabled --bench.root "$BENCH_ROOT")
mkdir -p "$CKPT_DIR" "$REPO/logs"

# overrides of the 16-frame, six-dataset recipe in the command below (the
# last occurrence of a flag wins)
LONG=()
if [ "$CLIP" != 16 ]; then
    LONG+=(--train-dataset.num-views "$CLIP"
           --train.depth-dropout-last-start $((CLIP / 2 - 1)))
fi
[ -z "${OFFCENTRE:-}" ] || LONG+=(--train-dataset.aug-offcentre "$OFFCENTRE")
[ -z "${FAULTS:-}" ] || LONG+=(--train.depth-fault-p "$FAULTS")
[ -z "${PLACEMENT:-}" ] || LONG+=(--train.depth-fault-placement "$PLACEMENT")
# two words on purpose: the lowest and the highest density
# shellcheck disable=SC2086
[ -z "${DENSITY_RANGE:-}" ] || LONG+=(--train.depth-density-range $DENSITY_RANGE)
[ -z "${RAY_WEIGHT:-}" ] || LONG+=(--ray-head.weight "$RAY_WEIGHT")
[ -z "${READOUT_WEIGHT:-}" ] || LONG+=(--scale-token.readout-weight "$READOUT_WEIGHT")
# chunks only when there is more than one (a 17-frame clip would leave a
# one-frame chunk, which finetune_depth refuses)
[ "$CLIP" -le 16 ] || LONG+=(--train.bptt-chunk 16)
EPOCH=($((1125 * 16 / CLIP)) $((1125 * 16 / CLIP)) $((1125 * 16 / CLIP)) $((750 * 16 / CLIP)))
if [ "$HIGHRES" = 1 ]; then
    LONG+=(--train-dataset.epoch-size "${EPOCH[@]}" $((375 * 16 / CLIP)) $((1125 * 16 / CLIP)))
else
    LONG+=(--train-dataset.root "$REBUILT/processed_scannetpp" "$DATA/processed_tartanair"
                                "$DATA/processed_scannet" "$ARKIT_OUT/processed_arkitscenes"
                                "$VKITTI_ROOT"
           --train-dataset.dataset SCANNETPP TARTANAIR SCANNET ARKITSCENES_LOWRES VKITTI2
           --train-dataset.stride-range 1 1 1 1 1 1 1 1 1 1
           --train-dataset.epoch-size "${EPOCH[@]}" $((1125 * 16 / CLIP))
           --train-dataset.highres-root None None None "$ARKIT_OUT/processed_arkitscenes_highres"
                                        None)
fi

# environment identical to train_all_datasets.sh (see its comments)
export PATH=/nfs/home/jdosch1/.pyenv/versions/3.11.13/envs/metrics/bin:$PATH
export LD_LIBRARY_PATH=/nfs/home/jdosch1/.local/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
if [ -f "$REPO/.secrets/wandb-personal.env" ]; then
    # shellcheck disable=SC1091
    source "$REPO/.secrets/wandb-personal.env"
else
    echo "[warn] no .secrets/wandb-personal.env -- running wandb offline"
    export WANDB_MODE=offline
fi

[ -f "$PRETRAINED" ] || { echo "[fatal] missing $PRETRAINED"; exit 1; }
for d in "$REBUILT/processed_scannetpp" "$DATA/processed_tartanair" "$DATA/processed_scannet" \
         "$ARKIT_OUT/processed_arkitscenes" "$ARKIT_OUT/processed_arkitscenes_highres"; do
    [ -d "$d" ] || { echo "[fatal] missing dataset root: $d"; exit 1; }
done

if [ "$BENCH" = 1 ]; then
    for d in sintel scannet kitti bonn_all nyuv2; do
        ls "$BENCH_ROOT/$d"/*.json >/dev/null 2>&1 \
            || { echo "[fatal] no benchmark manifest under $BENCH_ROOT/$d (BENCH=0 to skip)"; exit 1; }
    done
fi

ARMS=("${!ARM_NAMES[@]}")
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    [ "$SLURM_ARRAY_TASK_ID" -lt "${#ARM_NAMES[@]}" ] \
        || { echo "[fatal] array task $SLURM_ARRAY_TASK_ID has no arm (0-$((${#ARM_NAMES[@]} - 1)))"; exit 1; }
    ARMS=("$SLURM_ARRAY_TASK_ID")
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$REPO/src"

for i in "${ARMS[@]}"; do
    echo "=== arm $i: ${ARM_NAMES[$i]}  (${ARM_FLAGS[$i]}) ==="
    # ARM_FLAGS[$i] is deliberately unquoted: it word-splits into separate args
    # shellcheck disable=SC2086
    python finetune_depth.py \
        --exp-group "$EXP_GROUP" \
        --pretrained "$PRETRAINED" \
        --save-dir "$CKPT_DIR" \
        ${ARM_FLAGS[$i]} \
        --depth-cond.injection TOKEN \
        --lora.enabled \
        --depth-cond.sim-mode TUBE_MASK \
        --depth-cond.heads DEPTH \
        --train.train-heads DEPTH \
        --loss.depth-log-space \
        --loss.depth-alpha 0.02 \
        --train-dataset.root "$REBUILT/processed_scannetpp" \
                             "$DATA/processed_tartanair" \
                             "$DATA/processed_scannet" \
                             "$ARKIT_OUT/processed_arkitscenes" \
                             "$ARKIT_OUT/processed_arkitscenes_highres" \
                             "$VKITTI_ROOT" \
        --train-dataset.dataset SCANNETPP TARTANAIR SCANNET \
                                ARKITSCENES_LOWRES ARKITSCENES_HIGHRES VKITTI2 \
        --train-dataset.stride-range 1 1 1 1 1 1 1 1 1 1 1 1 \
        --train-dataset.epoch-size 1125 1125 1125 750 375 1125 \
        --train-dataset.highres-root None None None \
                                     "$ARKIT_OUT/processed_arkitscenes_highres" None None \
        --train-dataset.scannet-official-split train \
        --val-dataset.root "$DATA/processed_scannet" \
                           "$ARKIT_OUT/processed_arkitscenes" \
                           "$ARKIT_OUT/processed_arkitscenes_highres" \
                           "$DATA/processed_hammer" \
        --val-dataset.dataset SCANNET ARKITSCENES_LOWRES ARKITSCENES_HIGHRES HAMMER \
        --val-dataset.stride-range 1 1 1 1 1 1 1 1 \
        --val-dataset.epoch-size 1000 1000 1000 1000 \
        --val-dataset.highres-root None "$ARKIT_OUT/processed_arkitscenes_highres" None None \
        --val-dataset.scannet-official-split val \
        --batch-size 1 \
        --accum-iter "$ACCUM" \
        --epochs 10 \
        --lr 1e-5 \
        --min-lr 1e-7 \
        --warmup-epochs 0.5 \
        --weight-decay 0.05 \
        --amp 1 \
        --seed 42 \
        --val-freq 1 \
        --save-freq 0.1 \
        --num-workers 12 \
        --print-freq 10 \
        "${BENCH_ARGS[@]}" \
        "${LONG[@]}" \
        "$@" \
        || echo "=== arm $i did not run to completion (exists or failed); continuing ==="
done

echo "=== sweep loop finished ==="
