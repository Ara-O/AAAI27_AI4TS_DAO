#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=0-06:00:00

# Denoise and segment one dataset once into $ROOT/cache/<dataset>.pkl, which every later job
# loads with --data_cache instead of redoing the preprocessing. The split files in splits/
# carry a fingerprint of the labels and patient ids, so a cache that does not match them makes
# every job stop with an error rather than train on mismatched folds.
#   sbatch cache.sh <dataset>     (submit.sh does this)
# CPU only, so it runs on the general partition.

set -eo pipefail
source "$SLURM_SUBMIT_DIR/scripts/common.sh"
DS=$1
job_env

if [[ -f $ROOT/cache/$DS.pkl ]]; then
    echo "cache already built: $ROOT/cache/$DS.pkl"
    exit 0
fi
mkdir -p "$ROOT/cache"
python tools/build_cache.py --dataset "$DS" --data_path "${DATA[$DS]}" $(cache_flags "$DS") \
    --out "$ROOT/cache/$DS.pkl.tmp" --load_workers $((SLURM_CPUS_PER_TASK - 1))
mv "$ROOT/cache/$DS.pkl.tmp" "$ROOT/cache/$DS.pkl"
