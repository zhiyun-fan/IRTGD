#!/usr/bin/env bash
#SBATCH --job-name=runtime_current_gram
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --array=0-99
#SBATCH --output=out/runtime_%A_%a.out
#SBATCH --error=out/runtime_%A_%a.err

# Submit inside this directory: mkdir -p out && sbatch exp_runtime.sh
# Array task j runs repetitions 2*j and 2*j+1, visiting every rank serially.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
task_id="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exec "${PYTHON:-python}" -B exp_runtime.py --task-id "$task_id" --dry-run "$@"
fi
: "${SLURM_ARRAY_TASK_ID:?Use sbatch, or DRY_RUN=1 for a local configuration check}"
if [[ "${SLURM_CPUS_PER_TASK:-2}" != "2" ]]; then
    echo 'This experiment preserves the original two-CPU configuration.' >&2
    exit 2
fi
module load miniconda3
source activate IRSTensor
export OPENBLAS_NUM_THREADS=2 OPENBLAS_DEFAULT_NUM_THREADS=2 OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

printf '[JOB_START] task=%s host=%s time=%s\n' \
    "$task_id" "$(hostname)" "$(date '+%Y-%m-%dT%H:%M:%S%z')"
status=0
srun python -B -u exp_runtime.py --task-id "$task_id" "$@" || status=$?
printf '[JOB_END] task=%s time=%s exit_code=%s\n' \
    "$task_id" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$status"
exit "$status"
