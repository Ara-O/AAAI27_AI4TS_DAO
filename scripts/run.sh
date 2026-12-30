#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00

# Train and test one arm on one seed; submitted as an array whose task id is the seed.
# Writes results, validation and test logits, and the parents of every synthetic sample to
# $ROOT/<dataset>/<tag>/seed<seed>/, using
# the tuned $ROOT/hparams/<dataset>/<key>.json. Exits at once if that seed already finished.
#   sbatch --array=0-4 run.sh <dataset> <key> <q or -> <tag> [extra train.py flags]
#   (submit.sh does this)

set -eo pipefail
source "$SLURM_SUBMIT_DIR/scripts/common.sh"
DS=$1 KEY=$2 Q=$3 TAG=$4
shift 4
job_env

SEED=$SLURM_ARRAY_TASK_ID
OUT=$ROOT/$DS/$TAG/seed$SEED
if grep -qs "Averaged Results" "$OUT"/results_*.txt; then
    echo "already finished: $OUT"
    exit 0
fi
QFLAG=""
[[ $Q != - ]] && QFLAG="--smote_q $Q"

python train.py $(common_flags "$DS") $(arm_flags "$KEY") $QFLAG \
    --hparams "$ROOT/hparams/$DS/$KEY.json" \
    --seeds "$SEED" --output_dir "$OUT" --save_logits "$OUT" --save_synth "$OUT" "$@"
