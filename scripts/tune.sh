#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00

# Tune one arm: 30 Optuna trials x 25 epochs on the seed-50 split (train.py defaults), at
# q=0.50. The best settings go to $ROOT/hparams/<dataset>/<key>.json, the fixed path every
# run of that arm reads, so the runs can start the moment this job finishes.
#
# The study lives in $ROOT/tune/<dataset>/<key>.db: if this job hits its 2-day limit (the
# cluster maximum), running submit.sh again resumes it and only runs the missing trials. Exits
# at once if the hparams file already exists.
#   sbatch tune.sh <dataset> <key> [extra train.py flags]     (submit.sh does this)

set -eo pipefail
source "$SLURM_SUBMIT_DIR/scripts/common.sh"
DS=$1 KEY=$2
shift 2
job_env

OUT=$ROOT/hparams/$DS/$KEY.json
if [[ -f $OUT ]]; then
    echo "already tuned: $OUT"
    exit 0
fi

python train.py $(common_flags "$DS") $(arm_flags "$KEY") --smote_q 0.50 \
    --tune --tune_dir "$ROOT/tune/$DS" --hparams_dir "$ROOT/tune/$DS" \
    --tune_storage "$ROOT/tune/$DS/$KEY.db" --hparams_out "$OUT" "$@"
