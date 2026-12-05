#!/bin/bash
# Treewidth sweep, offline compilation (TREEWIDTH_SWEEP_PLAN.md Sec. 3): one
# SLURM array element per instance of a set whose compilation alone exceeds
# the hour (ktree_sweep_k78_fr_ar: k = 7, 8 with 2^k rows per family). It runs
# the compile and enumerate stages with --n-jobs = the allocated CPUs and no
# time / memory limit, writing <instance>.cn and <instance>.vtx next to the
# .lcn; the compiled methods then load them (manifest phase4c_tw_cached,
# --use-cache, records in results_tw_cached/). The stage records
# (compile_time, enumeration_time) go to results_tw_cached/<set>/.
#
#   sbatch --array=0-39 experiments/slurm/tw_compile.sh    # via submit_tw_sweep.sh
#SBATCH --account=slurm_grp_big_job_lease
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH -J lcn_tw_compile
#SBATCH -o results/slurm_logs/%x_%A_%a.out
#SBATCH -e results/slurm_logs/%x_%A_%a.err
set -u
REPO=/u/radu/git/LCN
ENV=/proj/guardian/radu/envs/lcn
PY=$ENV/bin/python
SET=${TW_SET:-ktree_sweep_k78_fr_ar}
N=${TW_N:-40}
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
TMP_ROOT=${TMP_ROOT:-/proj/guardian/radu/data/lcn_tmp}
export TMPDIR=$TMP_ROOT/tw_compile_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$TMPDIR" || exit 1
cd "$REPO" || exit 1
I=${SLURM_ARRAY_TASK_ID:-0}
NJ=${SLURM_CPUS_PER_TASK:-32}
echo "=== $(date) $SET shard $I/$N on $(hostname), $NJ threads"
# The stage record skips an instance already in its output file, and the
# enumerate stage loads the .cn the compile stage wrote, so a requeued element
# resumes where it stopped.
"$PY" experiments/run_experiment.py --input-dir "benchmarks/$SET" \
    --benchmark "$SET" --stages compile enumerate --shard "$I/$N" \
    --output-dir results_tw_cached --n-jobs "$NJ" --num-threads 1 \
    --verbosity 1 < /dev/null
rc=$?
rm -rf "$TMPDIR"
echo "=== $(date) exit $rc"
exit $rc
