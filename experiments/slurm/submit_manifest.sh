#!/bin/bash
# Submit an arbitrary grid as one SLURM job array. The grid is a manifest file
# with one "<benchmark dir> <run> [<evidence atoms K>]" line per array element
# (see experiments/slurm/phase2_*.txt). Each grid keeps its own manifest, so
# several grids can run at once (submit_grid.sh rewrites manifest.txt).
#
#   experiments/slurm/submit_manifest.sh experiments/slurm/phase2_dense.txt [WALLTIME] [CONCURRENCY]
set -eu
REPO=/u/radu/git/LCN
cd "$REPO"
MANIFEST=$(realpath "$1")
WALLTIME=${2:-8:00:00}
CONCURRENCY=${3:-20}
LOG_DIR=results/slurm_logs
mkdir -p "$LOG_DIR"
N=$(grep -c . "$MANIFEST")
NAME=lcn_$(basename "$MANIFEST" .txt)
echo "manifest: $N lines in $MANIFEST -> job $NAME"
sbatch --account=slurm_grp_big_job_lease --partition=cpu --qos=cpu \
    --nodes=1 --ntasks=1 --mem-per-cpu=8G --cpus-per-task=16 \
    --time="$WALLTIME" -J "$NAME" --array="1-$N%$CONCURRENCY" \
    -o "$LOG_DIR/%A_%a.out" -e "$LOG_DIR/%A_%a.err" \
    --export=ALL,MANIFEST="$MANIFEST" \
    experiments/slurm/run_job.sh
