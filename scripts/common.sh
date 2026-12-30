# Paths and the arm table shared by every cluster script. Sourced, not run.
# Edit the four paths below for your cluster before submitting anything.

BASE=/path/to/this/repo
ROOT=$BASE/results/grid
DATA_ROOT=/path/to/data      # holds sph/, chapman/ and circor/ (see README)
declare -A DATA=( [sph]=$DATA_ROOT/sph [chapman]=$DATA_ROOT/chapman [circor]=$DATA_ROOT/circor )
SEG=$ROOT/segmentation      # CirCor's per-seed beat segmentations (segment.sh)
# CirCor runs only the baselines on the cluster; its full grid is scripts/circor_grid.py.
BASELINE_ONLY=" circor "
ONLINE=-a1-k5-cap4-pc1      # suffix train.py puts on on-the-fly tags
QS="0.70 0.50 0.35"
# The Python every job runs, put first on PATH so `python` means this one whatever conda
# activation does. Point it at whichever interpreter has the packages.
PYTHON=/path/to/env/bin/python

# Tuning key -> train.py flags. Each key is tuned once (at q=0.50 where q applies) and every
# q of that method and depth reuses the same file, $ROOT/hparams/<dataset>/<key>.json.
arm_flags() {
    case $1 in
        none_none|none_weighted|none_focal|none_class_balanced|none_logit_adjusted)
                   echo "--resample none --balance ${1#none_}" ;;
        offline-*) echo "--resample offline_smote --depth ${1#offline-} --balance none" ;;
        online-*)  echo "--resample online_smote --depth ${1#online-} --balance none" ;;
        random-*)  echo "--resample random_oversample --depth ${1#random-} --balance none" ;;
        cbs)       echo "--resample none --sampler balanced --balance none" ;;
        crt)       echo "--resample offline_smote --depth penultimate --latent_fill cb_sampler --balance none" ;;
        *)         echo "unknown arm key $1" >&2; return 1 ;;
    esac
}

common_flags() {   # <dataset>
    local model=han_fixed
    [[ $1 == circor ]] && model=han_pcg
    echo "--model $model --dataset $1 --data_path ${DATA[$1]} --data_cache $ROOT/cache/$1.pkl --split_dir splits"
}

cache_flags() {    # <dataset>: extra tools/build_cache.py flags
    [[ $1 == circor ]] && echo "--segmentation $SEG/circor"
    return 0
}

job_env() {
    # Activate your environment here if PYTHON alone is not enough (module load / conda).
    [[ -x $PYTHON ]] || { echo "no python at $PYTHON (set PYTHON in common.sh)" >&2; exit 1; }
    export PATH="$(dirname "$PYTHON"):$PATH"
    cd "$BASE"
    echo "$SLURM_JOB_NAME (job ${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+, task $SLURM_ARRAY_TASK_ID}) on $(hostname)"
    echo "python: $(command -v python)"
    # Fail in seconds, naming the package, rather than partway into a job.
    python -c "import numpy, scipy, sklearn, pandas, torch, tqdm, optuna, wfdb, h5py, pywt, joblib"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
}
