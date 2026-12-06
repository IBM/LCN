"""Requeue the tasks whose record matches a filter: move the result file to a
quarantine directory and clear the task's done marker, so the feeder's orphan
sweep runs it again (the mechanism of sweep_global.py). The task file must be
in the queue the feeder reads.

Treewidth sweep (TREEWIDTH_SWEEP_PLAN.md): the 15 records of compiled methods
and ARIEL on the old sweep sets that end with "Worker process exited without
result (exit code 1)" (environmental, EXPERIMENTS.md "Not rerun"):

    python experiments/slurm/requeue_records.py --tag tw_env \\
        --benchmarks ktree_sweep_fr_ar dag_tw_sweep_fr_ar \\
        --error "Worker process exited without result \\(exit code 1\\)" \\
        [--dry-run] [--write-tasks OUT.tasks]

prints the task files that hold requeued tasks (add them to the queue).
With --write-tasks the matched task lines are also written to OUT.tasks, a
fresh task file to queue instead: needed when the source task file was never
run through the pool (no .state, e.g. phase2b_scale.tasks, which Phase 2 ran
as its _cjt_*/_nocjt splits), where queueing it would relaunch every task.
"""
import argparse
import glob
import json
import os
import re
import shutil
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))))
QROOT = "/proj/guardian/radu/data"


def _level(line):
    if "--evidence-sidecar" in line:
        return "evq"
    m = re.search(r"--evidence-frac (\S+)", line)
    if m:
        return f"evp{round(float(m.group(1)) * 100)}"
    k = int(re.search(r"--evidence-atoms (\d+)", line).group(1))
    return f"eva{k}" if "--evidence-mode aligned" in line else f"ev{k}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True,
                   help="quarantine name: <QROOT>/lcn_results_quarantine_"
                        "<date>_<tag>")
    p.add_argument("--benchmarks", nargs="+", required=True)
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--levels", nargs="+", default=None)
    p.add_argument("--error", default=None,
                   help="regex the record's error must match")
    p.add_argument("--status", nargs="+", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--write-tasks", default=None, metavar="OUT",
                   help="also write the matched task lines to this new task "
                        "file (refuses to overwrite one the pool has started)")
    a = p.parse_args()
    err = re.compile(a.error) if a.error else None
    qdir = os.path.join(QROOT, f"lcn_results_quarantine_"
                        f"{time.strftime('%Y-%m-%d')}_{a.tag}")
    if a.write_tasks and os.path.exists(a.write_tasks + ".state"):
        p.error(f"{a.write_tasks}.state exists: the pool has started it")
    n, files, lines = 0, set(), []
    for tf in sorted(glob.glob(os.path.join(REPO, "experiments", "slurm",
                                            "tasks", "*.tasks"))):
        state = tf + ".state"
        for i, line in enumerate(open(tf)):
            b = re.search(r"--benchmark (\S+)", line)
            r = re.search(r"--runs (\S+)", line)
            if not b or not r or b.group(1) not in a.benchmarks:
                continue
            if a.runs and r.group(1) not in a.runs:
                continue
            lev = _level(line)
            if a.levels and lev not in a.levels:
                continue
            s, nn = re.search(r"--shard (\d+)/(\d+)", line).groups()
            od = re.search(r"--output-dir (\S+)", line)
            odir = od.group(1) if od else "results"
            f = os.path.join(REPO, odir, b.group(1), lev,
                             f"{r.group(1)}.shard{s}of{nn}.jsonl")
            if not os.path.exists(f):
                continue
            try:
                recs = [json.loads(x) for x in open(f) if x.strip()]
            except ValueError:
                recs = []
            hit = any((err is None or err.search(str(x.get("error") or "")))
                      and (a.status is None or x.get("status") in a.status)
                      for x in recs)
            if not hit:
                continue
            n += 1
            files.add(tf)
            lines.append(line if line.endswith("\n") else line + "\n")
            print(("would requeue " if a.dry_run else "requeue ")
                  + os.path.relpath(f, REPO))
            if a.dry_run:
                continue
            dst = os.path.join(qdir, os.path.relpath(f, os.path.join(REPO,
                                                                     odir)))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(f, dst)
            done = os.path.join(state, "done", str(i))
            if os.path.exists(done):
                os.remove(done)
    print(f"{n} task(s) {'would be ' if a.dry_run else ''}requeued"
          + (f"; quarantine {qdir}" if n and not a.dry_run else ""))
    for tf in sorted(files):
        print("  task file:", os.path.relpath(tf, REPO))
    if a.write_tasks and not a.dry_run:
        with open(a.write_tasks, "w") as fh:
            fh.writelines(lines)
        print(f"{len(lines)} task line(s) -> {a.write_tasks}")


if __name__ == "__main__":
    main()
