#!/bin/bash
# Phase 5: the k-tree-only treewidth sweep, k = 1..10 at n in {20, 50}
# (10 instances per cell). k = 1..8 already has every run below (Phase 2b /
# 4); this adds the set ktree_sweep_k910_fr_ar (k = 9, 10, same recipe as
# k = 7, 8) and runs only its new configurations:
#   cjt_scip (reference), cjt_ipopt, ivbp, cve, cve_eps_1, cdve, ariel
#   at ev0, ev1, ev3 (make_manifests.py phase5a/phase5b).
# Run on the login node of the cluster checkout:
#
#   experiments/slurm/submit_ktree_sweep.sh gen       # sbatch: generate the set + TREEWIDTH.csv
#   experiments/slurm/submit_ktree_sweep.sh prepare   # manifests, task files, queue_phase5.txt
#   experiments/slurm/submit_ktree_sweep.sh feed      # start the feeder (nohup, login node)
#   experiments/slurm/submit_ktree_sweep.sh status
set -eu
REPO=/u/radu/git/LCN
ENV=/proj/guardian/radu/envs/lcn
PY=$ENV/bin/python
cd "$REPO"
SL=experiments/slurm
T=$SL/tasks
Q=$SL/queue_phase5.txt
SET=ktree_sweep_k910_fr_ar
mkdir -p "$T" results/slurm_logs

case "${1:-}" in
gen)
    [ -e "benchmarks/$SET" ] && { echo "benchmarks/$SET exists"; exit 1; }
    sbatch --account=slurm_grp_big_job_lease --partition=cpu --qos=cpu \
        --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=32G --time=8:00:00 \
        -J lcn_gen_k910 -o "results/slurm_logs/%x_%j.out" \
        -e "results/slurm_logs/%x_%j.err" \
        --wrap "cd $REPO && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && \
$PY tools/gen_tw_sweep.py --sets ktree910 csv --csv-sets $SET < /dev/null"
    ;;
prepare)
    n=$(ls "benchmarks/$SET"/*.lcn 2>/dev/null | wc -l)
    [ "$n" = 40 ] || { echo "benchmarks/$SET has $n of 40 instances"; exit 1; }
    [ -s "benchmarks/$SET/TREEWIDTH.csv" ] || { echo "no TREEWIDTH.csv"; exit 1; }
    "$PY" $SL/make_manifests.py
    for m in phase5a_ktree_ev0 phase5b_ktree_ev; do
        if [ -e "$T/$m.tasks.state" ]; then
            echo "$T/$m.tasks.state exists: the pool has started; not rebuilding $m"
        else
            "$PY" $SL/taskpool.py make "$SL/$m.txt" -o "$T/$m.tasks"
            sed -i 's/--verbosity 1 /--verbosity 0 /' "$T/$m.tasks"
        fi
    done
    {
        echo "# k-tree treewidth sweep, k = 9, 10 (submit_ktree_sweep.sh), priority order"
        echo "$T/phase5a_ktree_ev0.tasks"
        echo "$T/phase5b_ktree_ev.tasks"
    } > "$Q"
    wc -l "$T"/phase5*.tasks
    echo "queue: $Q"; cat "$Q"
    ;;
feed)
    nohup "$PY" $SL/taskpool.py feed --queue "$Q" --name lcn_kt \
        > results/slurm_logs/feed_kt_$(date +%Y%m%d_%H%M).log 2>&1 &
    echo "feeder pid $!"
    ;;
status)
    "$PY" $SL/taskpool.py status --queue "$Q"
    ;;
*)
    sed -n 2,13p "$0"; exit 1 ;;
esac
