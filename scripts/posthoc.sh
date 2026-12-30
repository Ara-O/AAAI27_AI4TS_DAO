#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-02:00:00

# Post-hoc baselines on the five cross-entropy models, no training, each with its tau tuned on
# validation: logit adjustment (from the saved logits) and tau-normalization (from the saved
# models). Writes logit_adjust.csv and tau_norm.csv to $ROOT/<dataset>/none_none/.
#   sbatch posthoc.sh <dataset>     (submit.sh does this once the CE seeds finish)

set -eo pipefail
source "$SLURM_SUBMIT_DIR/scripts/common.sh"
DS=$1
job_env

python analysis/posthoc_adjustment/logit_adjust.py --run_dir "$ROOT/$DS/none_none"
python analysis/posthoc_adjustment/tau_norm.py --run_dir "$ROOT/$DS/none_none" \
    --data_cache "$ROOT/cache/$DS.pkl"
