"""Targeted forensics re-solves (M5), run locally in parallel.

For every (instance, evidence level) of a CSV with columns benchmark,
evidence_level, instance, atom (a guarantee-violations CSV of
make_artifacts.py, or its engine-disagreement CSV), re-solve only the flagged
atoms with ``cjt_scip_ft1e-09``: SCIP numerics/feastol 1e-9, every primal
point's residuals evaluated in rational arithmetic (``exact_check`` per solve,
with a numerical acceptance tolerance, not an exact-feasibility certificate).
The evidence is taken from the instance's own ``cjt_scip`` record, so the
problem is identical. Records go to

    results_forensics/<benchmark>/<level>/cjt_scip_ft1e-09.atoms.<name>.jsonl

and an existing output is skipped (idempotent). Unlike the per-instance
cluster forensics (slurm/make_forensics.py) this solves only the atoms that
need checking, which keeps an evidence instance within minutes.

    python experiments/forensics_local.py VIOLATIONS.csv [MORE.csv ...] \
        [--jobs 12] [--time-limit 1800] [--run cjt_scip_ft1e-08]

``--run`` picks another tight re-solve, e.g. ``cjt_scip_ft1e-08`` for the
endpoints on which SCIP aborts at 1e-9 (LP Error -6); make_artifacts.py
reads every ``cjt_scip_ft*`` re-solve and prefers a numerically certified one
whose rationally evaluated residuals pass the documented check tolerance.
"""
import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUN = "cjt_scip_ft1e-09"


def _evidence(bench, level, inst):
    """Evidence of the instance's cjt_scip record (None if absent)."""
    for path in glob.glob(os.path.join(REPO, "results", bench, level,
                                       "cjt_scip.shard*.jsonl")):
        with open(path) as f:
            r = json.loads(f.readline())
        if os.path.basename(r["instance"]) == inst:
            return r.get("evidence") or {}, r["instance"]
    return None, None


def tasks(csvs, run=RUN):
    want = collections.defaultdict(set)
    for path in csvs:
        with open(path) as f:
            for row in csv.DictReader(f):
                want[(row["benchmark"], row["evidence_level"],
                      os.path.basename(row["instance"]))].add(row["atom"])
    out = []
    for (bench, level, inst), atoms in sorted(want.items()):
        ev, ipath = _evidence(bench, level, inst)
        if ipath is None:
            print(f"no cjt_scip record for {bench}/{level}/{inst}",
                  file=sys.stderr)
            continue
        dest = os.path.join(REPO, "results_forensics", bench, level,
                            f"{run}.atoms.{inst[:-4]}.jsonl")
        out.append((ipath, ev, sorted(atoms), dest))
    return out


def run_one(task, time_limit, run=RUN):
    ipath, ev, atoms, dest = task
    if os.path.exists(dest):
        return dest, "skip"
    cmd = [sys.executable, os.path.join(HERE, "run_algorithm.py"),
           "--instance", ipath, "--run", run, "--evidence", json.dumps(ev),
           "--atoms", ",".join(atoms), "--time-limit", str(time_limit),
           "--memory-limit", "8", "--num-threads", "1", "--no-cache",
           "--verbosity", "0"]
    p = subprocess.run(cmd, check=False, cwd=REPO, capture_output=True,
                       text=True,
                       stdin=subprocess.DEVNULL)
    try:
        rec = json.loads(p.stdout)
    except json.JSONDecodeError:
        return dest, f"failed: {p.stderr.strip()[-300:]}"
    rec.update(instance=ipath, benchmark=ipath.split("/")[1],
               evidence=ev, evidence_level=dest.split(os.sep)[-2])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(rec) + "\n")
    os.replace(tmp, dest)
    return dest, rec.get("status")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csvs", nargs="+")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--time-limit", type=int, default=1800)
    p.add_argument("--run", default=RUN,
                   help="re-solve run (default %(default)s; e.g. "
                   "cjt_scip_ft1e-08 where SCIP aborts at 1e-9)")
    args = p.parse_args()
    ts = tasks(args.csvs, args.run)
    print(f"{len(ts)} forensics task(s), {args.jobs} in parallel", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        for dest, status in ex.map(
                lambda t: run_one(t, args.time_limit, args.run), ts):
            print(f"{status}: {os.path.relpath(dest, REPO)}", flush=True)


if __name__ == "__main__":
    main()
