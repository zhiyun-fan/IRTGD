#!/bin/bash
#SBATCH --job-name=logi_finalerrors_currentgram
#SBATCH --array=0-199
#SBATCH --partition=64c512g
#SBATCH --output=out/logi_finalerrors_%A_%a.out
#SBATCH --error=out/logi_finalerrors_%A_%a.err
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1

set -eo pipefail
# Slurm copies the script into its spool; submit from this experiment directory.
TASK_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$TASK_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-$TASK_DIR/runs/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}/result}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        exec "$PYTHON" -B logi_finalerrors.py --rep_id "$SLURM_ARRAY_TASK_ID" --output-dir "$OUTPUT_DIR" --dry-run
    fi
    exec "$PYTHON" -B logi_finalerrors.py --output-dir "$OUTPUT_DIR" --dry-run --all-tasks
fi
REP_ID="${SLURM_ARRAY_TASK_ID:?Submit with sbatch or set SLURM_ARRAY_TASK_ID}"
if [[ ! "$REP_ID" =~ ^[0-9]+$ ]] || (( REP_ID < 0 || REP_ID >= 200 )); then
    echo "Invalid repetition: $REP_ID" >&2
    exit 1
fi
if [[ -e "$OUTPUT_DIR/logi_finalerrors/rep_${REP_ID}.pkl" ]]; then
    echo "Result already exists; choose a fresh OUTPUT_DIR." >&2
    exit 1
fi
module load miniconda3
source activate IRSTensor
printf 'Task starts: %s; node: %s; rep: %s\n' "$(date -Iseconds)" "$(hostname)" "$REP_ID"
"$PYTHON" -c 'import sys,numpy,scipy; print(sys.version); print("numpy",numpy.__version__,"scipy",scipy.__version__)'
"$PYTHON" -B logi_finalerrors.py --rep_id "$REP_ID" --output-dir "$OUTPUT_DIR" --dry-run
/usr/bin/time -p "$PYTHON" -u logi_finalerrors.py --rep_id "$REP_ID" --output-dir "$OUTPUT_DIR"
printf 'Task finished: %s\n' "$(date -Iseconds)"
