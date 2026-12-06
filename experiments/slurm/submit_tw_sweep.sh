#!/bin/bash
# Treewidth sweep on bluevela (docs/research-chain-lcn/icml2027/
# TREEWIDTH_SWEEP_PLAN.md). Run on the login node of the cluster checkout,
# after `git pull` brought the code and the new benchmark sets
# (ktree_sweep_k78_fr_ar, lattice_sweep_fr_ar, dag_tw_sweep2_fr_ar).
#
#   experiments/slurm/submit_tw_sweep.sh prepare   # manifests, task files, queue, requeue env failures
#   experiments/slurm/submit_tw_sweep.sh compile   # sbatch the offline compile array (k = 7, 8)
#   experiments/slurm/submit_tw_sweep.sh feed      # start the feeder (nohup, login node)
#   experiments/slurm/submit_tw_sweep.sh status
#   experiments/slurm/submit_tw_sweep.sh evidence  # after checking ev0: queue ev1 / ev3
#   experiments/slurm/submit_tw_sweep.sh cached    # after the compile array: queue the cached runs
#
# Queue order (queue_phase4.txt; the feeder rereads it every 5 minutes, so
# `evidence` and `cached` take effect without a restart):
#   1. phase4_requeue_env    the 15 environmental failures on the old sweep
#                            sets, requeued by `prepare` into their own task
#                            file (their source, phase2b_scale.tasks, has no
#                            pool state: queueing it would rerun all 4,376)
#   2. phase4a_tw_ev0        every method at ev0 (2,995 tasks)
#   3. phase4b_tw_ev         ev1 / ev3 (9,350 tasks)          [evidence]
#   4. phase4c_tw_cached     compiled methods from the offline .cn/.vtx,
#                            records in results_tw_cached/ (240 tasks) [cached]
set -eu
REPO=/u/radu/git/LCN
ENV=/proj/guardian/radu/envs/lcn
PY=$ENV/bin/python
cd "$REPO"
SL=experiments/slurm
T=$SL/tasks
Q=$SL/queue_phase4.txt
mkdir -p "$T" results/slurm_logs results_tw_cached

make_tasks() {   # manifest name
    "$PY" $SL/taskpool.py make "$SL/$1.txt" -o "$T/$1.tasks"
    # as for Phase 1-3: one JSON-friendly log line per instance
    sed -i 's/--verbosity 1 /--verbosity 0 /' "$T/$1.tasks"
}

case "${1:-}" in
prepare)
    for s in ktree_sweep_k78_fr_ar lattice_sweep_fr_ar dag_tw_sweep2_fr_ar; do
        [ -d "benchmarks/$s" ] || { echo "benchmarks/$s missing: git pull"; exit 1; }
    done
    "$PY" $SL/make_manifests.py
    for m in phase4a_tw_ev0 phase4b_tw_ev phase4c_tw_cached; do
        if [ -e "$T/$m.tasks.state" ]; then
            echo "$T/$m.tasks.state exists: the pool has started; not rebuilding $m"
        else
            make_tasks "$m"
        fi
    done
    # once only: the first call moves the records away, so a second one
    # would match nothing and write an empty task file
    RQ=$T/phase4_requeue_env.tasks
    if [ -e "$RQ" ]; then
        echo "$RQ exists: env failures already requeued"
    else
        "$PY" $SL/requeue_records.py --tag tw_env \
            --benchmarks ktree_sweep_fr_ar dag_tw_sweep_fr_ar \
            --error "Worker process exited without result \(exit code 1\)" \
            --write-tasks "$RQ"
    fi
    {
        echo "# Treewidth sweep (TREEWIDTH_SWEEP_PLAN.md), priority order"
        echo "$RQ"
        echo "$T/phase4a_tw_ev0.tasks"
    } > "$Q"
    wc -l "$T"/phase4*.tasks
    echo "queue: $Q"; cat "$Q"
    ;;
compile)
    n=$(ls benchmarks/ktree_sweep_k78_fr_ar/*.lcn | wc -l)
    sbatch --array=0-$((n - 1)) --export=ALL,TW_SET=ktree_sweep_k78_fr_ar,TW_N=$n \
        $SL/tw_compile.sh
    ;;
feed)
    nohup "$PY" $SL/taskpool.py feed --queue "$Q" --name lcn_tw \
        > results/slurm_logs/feed_tw_$(date +%Y%m%d_%H%M).log 2>&1 &
    echo "feeder pid $!"
    ;;
status)
    "$PY" $SL/taskpool.py status --queue "$Q"
    squeue -u "$USER" -n lcn_tw_compile -h -o "%i %T %M" | head
    ;;
evidence)
    grep -qx "$T/phase4b_tw_ev.tasks" "$Q" || echo "$T/phase4b_tw_ev.tasks" >> "$Q"
    cat "$Q"
    ;;
cached)
    # every instance needs its .vtx (the compile array writes .cn, then .vtx)
    missing=0
    for f in benchmarks/ktree_sweep_k78_fr_ar/*.lcn; do
        [ -s "${f%.lcn}.vtx" ] || { echo "no ${f%.lcn}.vtx"; missing=1; }
    done
    if [ $missing = 1 ]; then echo "compile array not finished"; exit 1; fi
    grep -qx "$T/phase4c_tw_cached.tasks" "$Q" || echo "$T/phase4c_tw_cached.tasks" >> "$Q"
    cat "$Q"
    ;;
*)
    sed -n 2,22p "$0"; exit 1 ;;
esac
