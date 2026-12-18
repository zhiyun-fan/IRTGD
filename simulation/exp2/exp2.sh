#!/usr/bin/env bash
#SBATCH --job-name=exp2_currentgram
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --array=0-199
#SBATCH --output=out/exp2_%A_%a.out
#SBATCH --error=out/exp2_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment directory}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?Run as a Slurm array task}"
REP_START="${REP_START:-0}"
QR_EVERY="${EXP2_QR_EVERY:-0}"
CPUS="${SLURM_CPUS_PER_TASK:-5}"
CV_JOBS=5
RESULTS_DIR="${EXP2_RESULTS_DIR:-$PWD/runs/${SLURM_ARRAY_JOB_ID:-manual}/result}"
if [[ ! "$TASK_ID" =~ ^(0|[1-9][0-9]*)$ || ! "$REP_START" =~ ^(0|[1-9][0-9]*)$ || ! "$QR_EVERY" =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf '[ERROR] Invalid SLURM_ARRAY_TASK_ID, REP_START or EXP2_QR_EVERY\n' >&2
    exit 2
fi
if [[ ! "$CPUS" =~ ^[1-9][0-9]*$ ]] || (( CPUS != 5 )); then
    printf '[ERROR] This script requires --cpus-per-task=5 (five CV folds, one core each)\n' >&2
    exit 2
fi
if (( TASK_ID >= 200 )); then
    printf '[ERROR] task=%s outside 0..199; use REP_START for later seed batches\n' "$TASK_ID" >&2
    exit 2
fi
REP_ID=$(( REP_START + TASK_ID ))
printf '[TASK_MAP] task=%s rep_id=%s qr_every_irtgd=%s qr_every_rgd=0 cpus=%s cv_jobs=%s threads_per_worker=1 results=%s\n' \
    "$TASK_ID" "$REP_ID" "$QR_EVERY" "$CPUS" "$CV_JOBS" "$RESULTS_DIR"
# Check task mapping without loading Conda or creating results.
if [[ "${DRY_RUN:-0}" == 1 || "${EXP2_DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi

printf '[JOB_START] experiment=II rep=%s host=%s time=%s cpus=%s\n' \
    "$REP_ID" "$(hostname)" "$(date '+%Y-%m-%dT%H:%M:%S%z')" \
    "$CPUS"

module load miniconda3
source activate IRSTensor
# Five worker processes, one thread each. Final fits are also single-threaded.
export OPENBLAS_NUM_THREADS=1
export OPENBLAS_DEFAULT_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../../algorithms${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sys,numpy,scipy,joblib,functions; print(sys.version); print("numpy",numpy.__version__,"scipy",scipy.__version__,"joblib",joblib.__version__); print("algorithm:",functions.__file__)'

status=0
srun python -u exp2.py --rep-id "$REP_ID" --qr-every "$QR_EVERY" --cv-jobs "$CV_JOBS" --output-dir "$RESULTS_DIR" || status=$?
printf '[JOB_END] experiment=II rep=%s time=%s exit_code=%s\n' \
    "$REP_ID" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$status"
exit "$status"
