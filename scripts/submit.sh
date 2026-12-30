#!/bin/bash
# Queue the whole grid in one go. Each arm's seeds start as soon as its own
# tuning finishes; nothing needs launching by hand.
#
#   bash scripts/submit.sh                 # SPH and Chapman
#   bash scripts/submit.sh chapman         # one dataset
#   bash scripts/submit.sh circor          # CirCor (PCG): baselines only, see below
#   bash scripts/submit.sh --cancel        # cancel every queued grid job
#
# Per dataset:
#   cache                        -> every tune
#   tune <key>                   -> that key's runs (5 seeds, every q)
#   tune offline-penultimate     -> seed-50 encoder bank -> tune crt
#   offline-penultimate q0.50    -> crt runs (cRT retrains on the encoders its 5 seeds bank)
#   none_none runs               -> post-hoc logit adjustment and tau-norm
#
# CirCor first trains its beat segmenter for every split seed (segment, an array over seeds 0-4
# and 50) and builds the cache from those segmentations. On the cluster it then runs the
# baselines only (BASELINE_ONLY in common.sh; the full CirCor grid is scripts/circor_grid.py): cross-entropy, the weighted, focal,
# class-balanced and logit-adjusted losses, and post-hoc logit adjustment and tau-norm.
#
# Safe to rerun after a failure or a time-out: cancel what is still queued (--cancel), then
# submit again. Finished caches, tunes and seeds exit immediately, and an unfinished tune
# resumes its Optuna study where it stopped.

set -euo pipefail
# Meant to be run with bash on the login node. Under sbatch the script runs from a spool copy,
# so fall back to the directory sbatch was called from, which must be the repo root.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    cd "$SLURM_SUBMIT_DIR"
else
    cd "$(dirname "$0")/.."
fi
[[ -f scripts/common.sh ]] || {
    echo "run this from the repo root (no scripts/common.sh in $PWD)" >&2; exit 1; }
source scripts/common.sh

if [[ ${1:-} == --cancel ]]; then
    ids=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^jp_/ {print $1}')
    [[ -n $ids ]] && scancel $ids
    echo "cancelled: ${ids:-nothing queued}"
    exit 0
fi

J=scripts

sb() {   # <job name> <sbatch args...>; prints the job id. Logs: $ROOT/logs/<name>_<id>[_<task>].out
    local name=$1 log=%j
    shift
    [[ " $* " == *" --array="* ]] && log=%A_%a
    sbatch --parsable --job-name="$name" --output="$ROOT/logs/${name}_$log.out" "$@"
}

for DS in ${@:-sph chapman}; do
    [[ -n ${DATA[$DS]:-} ]] || { echo "unknown dataset $DS" >&2; exit 1; }
    mkdir -p "$ROOT/logs" "$ROOT/hparams/$DS" "$ROOT/tune/$DS"
    # Every two-stage L2-L4 run banks its stage-one model in <arm>/stage1/ for the mechanism
    # tests; cRT retrains on the L4 q=0.50 ones.
    BANK=$ROOT/$DS/offline-penultimate-q0.50_none/stage1

    baseline_only=false
    [[ $BASELINE_ONLY == *" $DS "* ]] && baseline_only=true
    if [[ $DS == circor ]]; then
        seg=$(sb "jp_${DS}_segment" --array=0-4,50 $J/segment.sh)
        cache=$(sb "jp_${DS}_cache" --dependency=afterok:$seg $J/cache.sh "$DS")
    else
        cache=$(sb "jp_${DS}_cache" $J/cache.sh "$DS")
    fi
    if $baseline_only; then
        LOSSES="weighted focal class_balanced logit_adjusted"
        KEYS="none_none none_weighted none_focal none_class_balanced none_logit_adjusted"
    else
        LOSSES="weighted focal class_balanced"
        KEYS="none_none none_weighted none_focal none_class_balanced
              offline-raw offline-segment offline-sequence offline-penultimate
              online-segment online-sequence online-penultimate
              random-raw random-penultimate cbs"
    fi
    declare -A TUNE=()
    for KEY in $KEYS; do
        TUNE[$KEY]=$(sb "jp_${DS}_tune_$KEY" --dependency=afterok:$cache $J/tune.sh "$DS" "$KEY")
    done

    seeds() {   # <after job ids> <key> <q or -> <tag> [extra flags]: seeds 0-4 of one arm
        local after=$1 key=$2 q=$3 tag=$4
        shift 4
        sb "jp_${DS}_run_$tag" --array=0-4 --dependency=afterok:$after \
            $J/run.sh "$DS" "$key" "$q" "$tag" "$@"
    }

    # Cross-entropy and the three losses. The CE models are kept for the post-hoc baselines.
    ce=$(seeds ${TUNE[none_none]} none_none - none_none --keep_ckpt)
    sb "jp_${DS}_posthoc" --dependency=afterok:$ce $J/posthoc.sh "$DS"
    for B in $LOSSES; do
        seeds ${TUNE[none_$B]} none_$B - none_$B
    done
    if $baseline_only; then
        echo "$DS: queued (baselines only); logs in $ROOT/logs"
        continue
    fi

    # Interpolation at every depth and q. L2-L4 keep their final models and bank their
    # stage-one models; on-the-fly at q=0.50 also saves the model at six epochs.
    for D in raw segment sequence penultimate; do
        for Q in $QS; do
            tag=offline-$D-q${Q}_none
            if [[ $D == raw ]]; then
                seeds ${TUNE[offline-$D]} offline-$D "$Q" "$tag"
                continue
            fi
            id=$(seeds ${TUNE[offline-$D]} offline-$D "$Q" "$tag" --keep_ckpt \
                 --save_stage1 "$ROOT/$DS/$tag/stage1")
            [[ $D == penultimate && $Q == 0.50 ]] && l4_bank=$id
        done
    done
    for D in segment sequence penultimate; do
        for Q in $QS; do
            if [[ $Q == 0.50 ]]; then
                seeds ${TUNE[online-$D]} online-$D "$Q" "online-$D-q$Q${ONLINE}_none" --keep_ckpt \
                    --snapshot_epochs 1,5,10,15,20,25
            else
                seeds ${TUNE[online-$D]} online-$D "$Q" "online-$D-q$Q${ONLINE}_none" --keep_ckpt
            fi
        done
    done

    # Resampling without synthesis, q=0.50 only.
    for D in raw penultimate; do
        seeds ${TUNE[random-$D]} random-$D 0.50 "random-$D-q0.50_none"
    done
    seeds ${TUNE[cbs]} cbs 0.50 none-cbs-q0.50_none

    # cRT tunes on a seed-50 (tuning split) encoder trained with the tuned L4 settings, then
    # retrains on the five evaluation-seed encoders banked above.
    bank50=$(sb "jp_${DS}_run_tuneseed-bank" --array=50 \
             --dependency=afterok:${TUNE[offline-penultimate]} \
             $J/run.sh "$DS" offline-penultimate 0.50 tuneseed-bank --save_stage1 "$BANK")
    TUNE[crt]=$(sb "jp_${DS}_tune_crt" --dependency=afterok:$bank50 \
                $J/tune.sh "$DS" crt --stage1_ckpt "$BANK" \
                --hparams "$ROOT/hparams/$DS/offline-penultimate.json")
    seeds ${TUNE[crt]}:$l4_bank crt - crt-penultimate_none --stage1_ckpt "$BANK"

    echo "$DS: queued; logs in $ROOT/logs"
done
