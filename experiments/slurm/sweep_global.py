"""Consistency sweep for the global-solver runs (cjt/exact with SCIP or
Couenne) of the task pool: every task marked done must have a result file
with a record of the current scheduler (``scheduler == "deepening"``).
Otherwise its result file (if any) is moved to the quarantine directory and
its done marker is cleared, so the feeder's orphan sweep requeues it.

    python experiments/slurm/sweep_global.py [--dry-run]
"""
import argparse
import glob
import json
import os
import re
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))))
QUAR = os.path.join(REPO, "results_quarantine_2026-11-28", "sweep_global")
RUNS = re.compile(r"--runs ((?:cjt|exact)_(?:scip|couenne)\S*)")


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
    args = p.parse_args()
    n_ok = n_bad = 0
    for tf in sorted(glob.glob(os.path.join(REPO, "experiments", "slurm",
                                            "tasks", "*.tasks"))):
        state = tf + ".state"
        if not os.path.isdir(state):
            continue
        for i, line in enumerate(open(tf)):
            m = RUNS.search(line)
            if not m or not os.path.exists(os.path.join(state, "done",
                                                        str(i))):
                continue
            b = re.search(r"--benchmark (\S+)", line).group(1)
            s, n = re.search(r"--shard (\d+)/(\d+)", line).groups()
            f = os.path.join(REPO, "results", b, level(line),
                             f"{m.group(1)}.shard{s}of{n}.jsonl")
            recs = []
            if os.path.exists(f):
                recs = [json.loads(x) for x in open(f) if x.strip()]
            if len(recs) == 1 and recs[0].get("scheduler") == "deepening":
                n_ok += 1
                continue
            n_bad += 1
            if args.dry_run:
                continue
            if os.path.exists(f):
                dst = os.path.join(QUAR, os.path.relpath(f, os.path.join(
                    REPO, "results")))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(f, dst)
            os.remove(os.path.join(state, "done", str(i)))
    print(f"{n_ok} done task(s) consistent, {n_bad} "
          f"{'would be ' if args.dry_run else ''}requeued")


if __name__ == "__main__":
    main()
