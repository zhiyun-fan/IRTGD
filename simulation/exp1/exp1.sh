#!/usr/bin/env bash
#SBATCH --job-name=exp1_currentgram
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --array=0-199
#SBATCH --output=out/exp1_%A_%a.out
#SBATCH --error=out/exp1_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment directory}"

# Formal default: c_tau=0.07 * 200 repetitions = 200 array tasks.
# Script arguments replace this list, so new tau values need no Python edits.
# New tau, 200 repetitions: sbatch exp1.sh 0.15
# Next 200 seeds: REP_START=200 sbatch exp1.sh
if (( $# > 0 )); then
    TAU_FRACS=("$@")
else
    TAU_FRACS=(0.07)
fi
REPS_PER_TAU="${REPS_PER_TAU:-200}"
REP_START="${REP_START:-0}"
RESULTS_DIR="${EXP1_RESULTS_DIR:-$PWD/runs/${SLURM_ARRAY_JOB_ID:-manual}/result}"
QR_EVERY="${EXP1_QR_EVERY:-0}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Run as a Slurm array task}"
export EXP1_RESULTS_DIR="$RESULTS_DIR"

if [[ ! "$REPS_PER_TAU" =~ ^[1-9][0-9]*$ || ! "$REP_START" =~ ^(0|[1-9][0-9]*)$ || ! "$TASK_ID" =~ ^(0|[1-9][0-9]*)$ || ! "$QR_EVERY" =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf '[ERROR] Invalid REPS_PER_TAU, REP_START, SLURM_ARRAY_TASK_ID or EXP1_QR_EVERY\n' >&2
    exit 2
fi
TOTAL_TASKS=$(( ${#TAU_FRACS[@]} * REPS_PER_TAU ))
if (( TASK_ID >= TOTAL_TASKS )); then
    printf '[ERROR] task=%s outside 0..%s; match --array to %s tau values * %s repetitions\n' \
        "$TASK_ID" "$(( TOTAL_TASKS - 1 ))" "${#TAU_FRACS[@]}" "$REPS_PER_TAU" >&2
    exit 2
fi
TAU_INDEX=$(( TASK_ID / REPS_PER_TAU ))
REP_ID=$(( REP_START + TASK_ID % REPS_PER_TAU ))
C_TAU="${TAU_FRACS[$TAU_INDEX]}"
printf '[TASK_MAP] task=%s c_tau=%s rep_id=%s rep_start=%s reps_per_tau=%s results=%s qr_every=%s\n' \
    "$TASK_ID" "$C_TAU" "$REP_ID" "$REP_START" "$REPS_PER_TAU" "$RESULTS_DIR" "$QR_EVERY"

# Mapping check only; does not load Conda, create results or run the experiment.
if [[ "${DRY_RUN:-0}" == 1 || "${EXP1_DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi
printf '[JOB_START] experiment=I task=%s c_tau=%s rep=%s host=%s time=%s cpus=%s\n' \
    "$TASK_ID" "$C_TAU" "$REP_ID" "$(hostname)" \
    "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$SLURM_CPUS_PER_TASK"

module load miniconda3
source activate IRSTensor
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_DEFAULT_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export VECLIB_MAXIMUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../../algorithms${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sys,numpy,scipy,functions; print(sys.version); print("numpy",numpy.__version__,"scipy",scipy.__version__); print("algorithm:",functions.__file__)'

status=0
srun python -u exp1.py --tau-frac "$C_TAU" --rep-id "$REP_ID" --qr-every "$QR_EVERY" --output-dir "$RESULTS_DIR" || status=$?
printf '[JOB_END] experiment=I task=%s time=%s exit_code=%s\n' \
    "$SLURM_ARRAY_TASK_ID" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$status"
exit "$status"
