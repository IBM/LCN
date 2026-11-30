"""Consistency sweep of the task pool: every task marked done must have
exited 0 and written exactly one parseable record; a global-solver run
(cjt/exact with SCIP or Couenne) must also carry the current scheduler
(``scheduler == "deepening"``). Otherwise its result file (if any) is moved
to the quarantine directory and its done marker is cleared, so the feeder's
orphan sweep requeues it. ``--all-runs`` checks every run (e.g. after a disk
quota hit: tasks then end with an empty file or exit 1), not only the global
ones.

``--window START END`` (local time, "YYYY-MM-DD HH:MM") also requeues every
done task whose result file was written inside the window, whatever it
contains. A full disk degrades runs SILENTLY: a solver call fails inside the
engine (e.g. SCIP cannot write its temporary files), the engine records the
endpoint as uncertified and the run ends ok or timeout with a well-formed
record (2026-11-28 21:15-22:50: 45% of the SCIP solves ended in an
exception, against 1% outside it), so no content check can see it.

    python experiments/slurm/sweep_global.py [--all-runs] [--dry-run]
        [--window "2026-11-28 21:15" "2026-11-28 22:50"]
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
QUAR = os.path.join(REPO, "results_quarantine_2026-11-28", "sweep_global")
RUNS = re.compile(r"--runs ((?:cjt|exact)_(?:scip|couenne)\S*)")
ANY_RUN = re.compile(r"--runs (\S+)")


def level(line):
    if "--evidence-sidecar" in line:
        return "evq"
    m = re.search(r"--evidence-frac (\S+)", line)
    if m:
        return f"evp{round(float(m.group(1)) * 100)}"
    k = int(re.search(r"--evidence-atoms (\d+)", line).group(1))
    return f"eva{k}" if "--evidence-mode aligned" in line else f"ev{k}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--all-runs", action="store_true")
    p.add_argument("--window", nargs=2, metavar=("START", "END"),
                   help="also requeue results written in this local-time "
                        "window (\"YYYY-MM-DD HH:MM\")")
    args = p.parse_args()
    win = None
    if args.window:
        win = tuple(time.mktime(time.strptime(x, "%Y-%m-%d %H:%M"))
                    for x in args.window)
    n_win = 0
    n_ok = n_bad = 0
    for tf in sorted(glob.glob(os.path.join(REPO, "experiments", "slurm",
                                            "tasks", "*.tasks"))):
        state = tf + ".state"
        if not os.path.isdir(state):
            continue
        for i, line in enumerate(open(tf)):
            m = (ANY_RUN if args.all_runs else RUNS).search(line)
            done = os.path.join(state, "done", str(i))
            if not m or not os.path.exists(done):
                continue
            is_global = bool(RUNS.search(line))
            try:
                with open(done) as fh:
                    rc = fh.read().strip()
            except OSError:
                rc = "?"
            b = re.search(r"--benchmark (\S+)", line).group(1)
            s, n = re.search(r"--shard (\d+)/(\d+)", line).groups()
            od = re.search(r"--output-dir (\S+)", line)
            odir = od.group(1) if od else "results"
            f = os.path.join(REPO, odir, b, level(line),
                             f"{m.group(1)}.shard{s}of{n}.jsonl")
            recs = []
            if os.path.exists(f):
                try:
                    recs = [json.loads(x) for x in open(f) if x.strip()]
                except ValueError:
                    recs = []
            # A watchdog timeout (the run did not stop by its deadline and was
            # killed at the time limit; e.g. Couenne overrunning its own
            # limit) is a final outcome: its record is written by the parent
            # and has no scheduler field.
            watchdog = (len(recs) == 1 and recs[0].get("status") == "timeout"
                        and str(recs[0].get("error", "")).startswith(
                            "Time limit exceeded"))
            # an engine error caused by a full disk (caught and recorded by
            # the runner, so the task exited 0) is damage, not a result
            quota = any("disk quota exceeded" in str(r_.get("error", "")).lower()
                        for r_ in recs)
            in_window = bool(win and os.path.exists(f)
                             and win[0] <= os.path.getmtime(f) <= win[1])
            n_win += int(in_window)
            if rc == "0" and len(recs) == 1 and not quota and not in_window and (
                    not is_global or watchdog
                    or recs[0].get("scheduler") == "deepening"):
                n_ok += 1
                continue
            n_bad += 1
            if args.dry_run:
                continue
            if os.path.exists(f):
                dst = os.path.join(QUAR, os.path.relpath(f, os.path.join(
                    REPO, odir)))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(f, dst)
            os.remove(os.path.join(state, "done", str(i)))
    print(f"{n_ok} done task(s) consistent, {n_bad} "
          f"{'would be ' if args.dry_run else ''}requeued"
          + (f" ({n_win} written in the window)" if win else ""))


if __name__ == "__main__":
    main()
