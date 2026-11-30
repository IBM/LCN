"""M5 forensics tasks: one per-instance run ``cjt_scip_ft1e-09`` (SCIP
numerics/feastol 1e-9, every primal point re-checked in exact rational
arithmetic, 1 h per instance) for every (instance, evidence level) with a
guarantee violation in a violations CSV (analyze_results.py --violations,
or make_artifacts.py's outputs_v2/csv/violations_realizable.csv).

Each task is the instance's own ``cjt_scip`` task line with the run
replaced, so the instance, evidence level and options are identical.

    python experiments/slurm/make_forensics.py VIOLATIONS.csv \
        -o experiments/slurm/tasks/forensics.tasks
"""
import argparse
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RUN = "cjt_scip_ft1e-09"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("violations")
    p.add_argument("-o", "--out", required=True)
    args = p.parse_args()
    want = set()
    with open(args.violations) as f:
        for row in csv.DictReader(f):
            want.add((row["benchmark"], row["evidence_level"],
                      os.path.basename(row["instance"])))
    # (benchmark, level, basename) -> shard tag, from the cjt_scip records
    shard_of = {}
    for path in glob.glob(os.path.join(REPO, "results", "*", "*",
                                       "cjt_scip.shard*.jsonl")):
        b, lvl = path.split(os.sep)[-3:-1]
        tag = re.search(r"\.(shard\d+of\d+)\.jsonl$", path).group(1)
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                shard_of[(b, lvl, os.path.basename(r["instance"]))] = tag
    lines = {}
    for tf in sorted(glob.glob(os.path.join(HERE, "tasks", "*.tasks"))):
        with open(tf) as fh:
            for line in fh:
                if " --runs cjt_scip " not in line:
                    continue
                b = re.search(r"--benchmark (\S+)", line).group(1)
                s, n = re.search(r"--shard (\d+)/(\d+)", line).groups()
                lines[(b, f"shard{s}of{n}", _level(line))] = line
    out, missing = [], []
    for b, lvl, inst in sorted(want):
        tag = shard_of.get((b, lvl, inst))
        line = lines.get((b, tag, lvl)) if tag else None
        if line is None:
            missing.append((b, lvl, inst))
            continue
        out.append(line.replace(" --runs cjt_scip ", f" --runs {RUN} "))
    with open(args.out, "w") as f:
        f.writelines(sorted(set(out)))
    print(f"{len(set(out))} forensics task(s) -> {args.out}; "
          f"{len(missing)} without a cjt_scip task: {missing[:3]}")


def _level(line):
    if "--evidence-sidecar" in line:
        return "evq"
    m = re.search(r"--evidence-frac (\S+)", line)
    if m:
        return f"evp{round(float(m.group(1)) * 100)}"
    k = int(re.search(r"--evidence-atoms (\d+)", line).group(1))
    return f"eva{k}" if "--evidence-mode aligned" in line else f"ev{k}"


if __name__ == "__main__":
    main()
