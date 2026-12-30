#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00

# Train CirCor's beat segmenter for one split seed (five networks, one per dev fold) and segment
# every recording with it: out-of-fold for training and validation recordings, the five networks'
# mean for test. Submitted as an array whose task id is the seed; writes $SEG/circor/seed<seed>/.
# Exits at once if that seed's beats.csv exists, and a rerun resumes from the folds already trained.
#   sbatch --array=0-4,50 segment.sh     (submit.sh does this)

set -eo pipefail
source "$SLURM_SUBMIT_DIR/scripts/common.sh"
job_env
python -c "import soundfile, Cython, pandas"

SEED=$SLURM_ARRAY_TASK_ID
mkdir -p "$SEG/circor"
# Importing the segmenter compiles its Cython Viterbi into ~/.pyxbld on first use; the lock stops
# the array's tasks compiling it at the same time.
flock "$SEG/circor/.pyxbld.lock" python -c \
    "import sys; sys.path.insert(0, 'third_party/parallel_hsmm_murmur'); import segmenter"
python tools/circor_segmenter.py --data_path "${DATA[circor]}" --out_dir "$SEG/circor" --seeds "$SEED"
