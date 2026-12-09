"""Re-solve the uncertified endpoints of earlier global-solver runs with a
larger per-endpoint budget (review M7: the default budget splits the run limit
as 0.9 * T / (2 n), only 16 s per endpoint at n = 100).

Two steps:

    # 1. plan: one task per (instance, atom) with an uncertified endpoint
    python experiments/resolve_uncertified.py plan --results-dir results \
        --reference cjt_scip --per-solve-limit 1800 \
        --tasks experiments/slurm/tasks/resolve_cjt_ps1800.jsonl

    # 2. run task i (1-based), e.g. one per CPU under the task feeder
    python experiments/resolve_uncertified.py run \
        --tasks experiments/slurm/tasks/resolve_cjt_ps1800.jsonl --index 7

A task re-runs the reference run's engine (cjt or exact, same solver and
variant flags, e.g. ``cjt_scip_cut``) on its instance, with the same evidence,
for ONE atom (``--atoms``), with per-solve budget S and a run limit of
2 S / 0.9 + 600 s. That keeps every task under about an hour at S = 1800, so
tasks pack onto CPUs like the grid. It writes one record of run
``<reference>_ps<S>`` (e.g. ``cjt_scip_ps1800``, ``cjt_scip_cut_ps1800``,
``exact_scip_ps1800``) to
``<results>/<benchmark>/<evidence level>/<run>.task<i>.jsonl``, skipping the
solve if that file already holds a record (resume after an eviction).
``analyze_results.py --resolved <run>`` then overlays every endpoint it
certifies onto the reference record.

``--all-endpoints`` plans every atom of every instance, certified or not (the
long-budget reruns of review C2c on the realistic sets).

Violation forensics (review M5): ``plan-violations --violations V.csv --as
cjt_scip_ft1e-09`` plans one task per atom listed in the violations CSV of
``analyze_results.py --violations`` (and the problem endpoints of
``--check-duals``, written with ``--duals-csv``), re-solving it with the given
run variant (``_ft1e-09``: SCIP numerics/feastol 1e-9, and every primal point
residuals evaluated in rational arithmetic with a numerical acceptance
tolerance, ``exact_check`` in ``cjt_solves``; this is not exact feasibility).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_results import certified_endpoints, evidence_level  # noqa: E402
from run_algorithm import run_single  # noqa: E402
from runs import parse_run, run_name  # noqa: E402


def plan(results_dir, reference, per_solve, tasks_path, benchmarks=None,
         all_endpoints=False, levels=None):
    algo, params = parse_run(reference)
    if algo not in ("cjt", "exact") or params.get("solver") == "ipopt":
        raise SystemExit(f"{reference}: only global cjt / exact runs have "
                         "certificates to re-solve")
    if params.get("per_solve") is not None:
        raise SystemExit(f"{reference} already has a per-solve budget")
    tasks = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**",
                                              f"{reference}.*jsonl"),
                                 recursive=True)):
        if ".task" in os.path.basename(path):
            continue
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("run") != reference or rec.get("status") != "ok":
                    continue
                bench = rec.get("benchmark")
                if benchmarks and bench not in benchmarks:
                    continue
                lvl = evidence_level(rec)
                if levels and lvl not in levels:
                    continue
                cert = certified_endpoints(rec) or {}
                atoms = sorted(cert) if all_endpoints else sorted(
                    a for a, (lo, hi) in cert.items() if not (lo and hi))
                for a in atoms:
                    tasks.append({"instance": rec["instance"],
                                  "benchmark": bench,
                                  "evidence_level": lvl,
                                  "evidence_atoms": rec.get("evidence_atoms"),
                                  "evidence": rec.get("evidence") or {},
                                  "atoms": [a], "per_solve": per_solve,
                                  "reference": reference,
                                  "results_dir": results_dir})
    os.makedirs(os.path.dirname(os.path.abspath(tasks_path)), exist_ok=True)
    with open(tasks_path, "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in tasks)
    n_inst = len({(t["benchmark"], t["evidence_level"], t["instance"])
                  for t in tasks})
    print(f"{len(tasks)} task(s) (one atom each) over {n_inst} instance(s) "
          f"-> {tasks_path}")


def plan_violations(results_dir, violations_csv, as_run, per_solve,
                    tasks_path):
    import csv
    algo, params = parse_run(as_run)
    if algo not in ("cjt", "exact") or params.get("per_solve") is not None:
        raise SystemExit(f"--as {as_run}: a global cjt / exact run without "
                         "a per-solve suffix")
    want = set()
    with open(violations_csv) as f:
        for row in csv.DictReader(f):
            lvl = row.get("evidence_level") or f"ev{row.get('evidence_atoms')}"
            want.add((row["benchmark"], lvl, row["instance"], row["atom"]))
    # Instance path and evidence from any record of the instance.
    where = {}
    for path in glob.glob(os.path.join(results_dir, "**", "*.jsonl"),
                          recursive=True):
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "instance" not in rec:
                    continue
                key = (rec.get("benchmark"), evidence_level(rec),
                       os.path.basename(rec["instance"]))
                if key not in where:
                    where[key] = rec
    tasks, missing = [], 0
    for bench, lvl, inst, atom in sorted(want):
        rec = where.get((bench, lvl, inst))
        if rec is None:
            missing += 1
            continue
        tasks.append({"instance": rec["instance"], "benchmark": bench,
                      "evidence_level": lvl,
                      "evidence_atoms": rec.get("evidence_atoms"),
                      "evidence": rec.get("evidence") or {},
                      "atoms": [atom], "per_solve": per_solve,
                      "reference": as_run, "results_dir": results_dir})
    os.makedirs(os.path.dirname(os.path.abspath(tasks_path)), exist_ok=True)
    with open(tasks_path, "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in tasks)
    print(f"{len(tasks)} forensic task(s) ({missing} endpoint(s) without a "
          f"record) -> {tasks_path}")


def run(tasks_path, index, memory_limit_gb=8.0):
    with open(tasks_path) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    t = tasks[index - 1]
    algo, params = parse_run(t.get("reference", "cjt_scip"))
    kw = {k: v for k, v in params.items() if v is not None}
    kw.update({"per_solve": t["per_solve"], "atoms": t["atoms"],
               "cache": False})
    name = run_name(algo, kw)
    level = t.get("evidence_level") or f"ev{t['evidence_atoms']}"
    out_dir = os.path.join(t["results_dir"], t["benchmark"], level)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.task{index}.jsonl")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"task {index}: already done -> {out}")
        return
    limit = 2 * len(t["atoms"]) * float(t["per_solve"]) / 0.9 + 600
    rec = run_single(t["instance"], algo, evidence=t["evidence"],
                     verbosity=0, time_limit=limit,
                     memory_limit_gb=memory_limit_gb, **kw)
    rec.update({"instance": t["instance"], "benchmark": t["benchmark"],
                "evidence_atoms": t["evidence_atoms"],
                "evidence_level": level,
                "evidence": t["evidence"], "resolve_task": index})
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(rec) + "\n")
    os.replace(tmp, out)
    print(f"task {index}: {rec.get('status')} -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--results-dir", default="results")
    a.add_argument("--reference", default="cjt_scip")
    a.add_argument("--per-solve-limit", type=float, required=True)
    a.add_argument("--tasks", required=True)
    a.add_argument("--benchmarks", nargs="+", default=None)
    a.add_argument("--levels", nargs="+", default=None,
                   help="evidence levels to include (ev0, ev3, evp10, ...)")
    a.add_argument("--all-endpoints", action="store_true",
                   help="every atom, not only the uncertified ones")
    v = sub.add_parser("plan-violations")
    v.add_argument("--results-dir", default="results")
    v.add_argument("--violations", required=True)
    v.add_argument("--as", dest="as_run", default="cjt_scip_ft1e-09")
    v.add_argument("--per-solve-limit", type=float, default=1800)
    v.add_argument("--tasks", required=True)
    b = sub.add_parser("run")
    b.add_argument("--tasks", required=True)
    b.add_argument("--index", type=int, required=True, help="1-based")
    b.add_argument("--memory-limit", type=float, default=8.0)
    args = p.parse_args()
    if args.cmd == "plan":
        plan(args.results_dir, args.reference, args.per_solve_limit,
             args.tasks, args.benchmarks, args.all_endpoints, args.levels)
    elif args.cmd == "plan-violations":
        plan_violations(args.results_dir, args.violations, args.as_run,
                        args.per_solve_limit, args.tasks)
    else:
        run(args.tasks, args.index, args.memory_limit)


if __name__ == "__main__":
    main()
