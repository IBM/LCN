#!/bin/bash
# One SLURM job of the task pool (experiments/slurm/taskpool.py): one worker
# per allocated CPU, each pulling tasks (one instance-run or one endpoint
# re-solve, <= ~1 h, 8 GB) from the task files listed in $QUEUE until the pool
# is empty or less than $MARGIN seconds of wall time remain. Submitted by
# `taskpool.py feed`, which exports QUEUE, MARGIN and WALLTIME_S.
set -u
REPO=/u/radu/git/LCN
ENV=/proj/guardian/radu/envs/lcn
PY=$ENV/bin/python
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMP_ROOT=${TMP_ROOT:-/proj/guardian/radu/data/lcn_tmp}
cd "$REPO" || exit 1

START=$(date +%s)
DEADLINE=$((START + ${WALLTIME_S:-21600} - 120))
NCPU=${SLURM_CPUS_PER_TASK:-1}
echo "=== $(date) job ${SLURM_JOB_ID:-local} restart ${SLURM_RESTART_COUNT:-0} on $(hostname): $NCPU workers, queue $QUEUE"
echo "=== $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), $("$PY" -V 2>&1), $(ipopt --version 2>/dev/null | head -1), $(scip --version 2>/dev/null | head -1 | cut -c1-20)"

"$PY" experiments/slurm/taskpool.py recover-own --queue "$QUEUE"

pids=()
trap 'echo "=== $(date) SIGTERM: stopping workers"; kill -TERM "${pids[@]}" 2>/dev/null; wait; exit 143' TERM
for ((i = 0; i < NCPU; i++)); do
    "$PY" experiments/slurm/taskpool.py worker --queue "$QUEUE" \
        --deadline "$DEADLINE" --margin "${MARGIN:-4800}" --slot "$i" &
    pids+=($!)
done
wait
echo "=== $(date) job ${SLURM_JOB_ID:-local} finished"
