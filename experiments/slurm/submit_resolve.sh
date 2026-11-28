#!/bin/bash
# Re-solve the uncertified CJT (SCIP) endpoints with a fixed per-endpoint
# budget (review M7), one array element per instance:
#
#   python experiments/resolve_uncertified.py plan --results-dir results \
#       --per-solve-limit 1800 --tasks experiments/slurm/resolve_tasks.jsonl
#   experiments/slurm/submit_resolve.sh experiments/slurm/resolve_tasks.jsonl [WALLTIME] [CONCURRENCY]
#
# then analyze with --resolved cjt_scip_ps1800.
set -eu
REPO=/u/radu/git/LCN
ENV=/proj/guardian/radu/envs/lcn
cd "$REPO"
TASKS=$(realpath "$1")
WALLTIME=${2:-48:00:00}
CONCURRENCY=${3:-40}
LOG_DIR=results/slurm_logs
mkdir -p "$LOG_DIR"
N=$(grep -c . "$TASKS")
echo "resolve: $N task(s) in $TASKS"
sbatch --account=slurm_grp_big_job_lease --partition=cpu --qos=cpu \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=10G \
    --time="$WALLTIME" -J lcn_resolve --array="1-$N%$CONCURRENCY" \
    -o "$LOG_DIR/resolve_%A_%a.out" -e "$LOG_DIR/resolve_%A_%a.err" \
    --wrap "export PATH=$ENV/bin:\$PATH OMP_NUM_THREADS=1; cd $REPO; \
            $ENV/bin/python experiments/resolve_uncertified.py run \
            --tasks $TASKS --index \$SLURM_ARRAY_TASK_ID < /dev/null"
