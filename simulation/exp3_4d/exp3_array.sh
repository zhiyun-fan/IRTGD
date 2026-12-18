#!/usr/bin/env bash
#SBATCH --job-name=exp3_4d_current_gram_noqr
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --exclude=node904,node668
#SBATCH --array=0-199
#SBATCH --output=out/exp3_4d_%A_%a.out
#SBATCH --error=out/exp3_4d_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
if (( $# != 0 )); then
    printf 'Submit this script without arguments; use Slurm --array to select tasks.\n' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
export OPENBLAS_DEFAULT_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# Local configuration check: no module, Conda, srun, training, or output files.
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    "${PYTHON:-python}" -B -u exp3.py --task-id "${SLURM_ARRAY_TASK_ID:-0}" --dry-run
    exit 0
fi
: "${SLURM_ARRAY_TASK_ID:?Run as a Slurm array task}"
if [[ ! "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]+$ ]] || (( SLURM_ARRAY_TASK_ID > 199 )); then
    printf 'Array task ID must be between 0 and 199.\n' >&2
    exit 2
fi
if [[ "${SLURM_CPUS_PER_TASK:-}" != 5 ]]; then
    printf 'This launcher requires 5 CPUs: five CV folds, one thread per fold.\n' >&2
    exit 2
fi
printf '[JOB_START] experiment=III_4d task=%s host=%s time=%s cpus=%s\n' \
    "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$SLURM_CPUS_PER_TASK"
module load miniconda3
source activate IRSTensor
status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    python -B -u exp3.py --task-id "$SLURM_ARRAY_TASK_ID" || status=$?
printf '[JOB_END] experiment=III_4d task=%s time=%s exit_code=%s\n' \
    "$SLURM_ARRAY_TASK_ID" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$status"
exit "$status"
