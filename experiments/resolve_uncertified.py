"""Re-solve the uncertified CJT (SCIP) endpoints of earlier runs with a larger
per-endpoint budget (review M7: the default budget splits the run limit as
0.9 * T / (2 n), only 16 s per endpoint at n = 100).

Two steps:

    # 1. plan: one task per instance with at least one uncertified endpoint
    python experiments/resolve_uncertified.py plan --results-dir results \
        --per-solve-limit 1800 --tasks experiments/slurm/resolve_tasks.jsonl

    # 2. run task i (e.g. as a SLURM array element, i = 1..N)
    python experiments/resolve_uncertified.py run \
        --tasks experiments/slurm/resolve_tasks.jsonl --index $SLURM_ARRAY_TASK_ID

Each task re-runs CJT (SCIP) on its instance, with the same evidence, for the
uncertified atoms only (``--atoms``), with the given per-solve budget and a run
limit of 2 * |atoms| * S / 0.9 seconds. It writes one record of run
``cjt_scip_ps<S>`` to ``<results>/<benchmark>/ev<K>/cjt_scip_ps<S>.task<i>.jsonl``.
``analyze_results.py --resolved cjt_scip_ps<S>`` then overlays every endpoint
it certifies onto the reference record.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_results import certified_endpoints
from run_algorithm import run_single
from runs import run_name


def plan(results_dir, reference, per_solve, tasks_path, benchmarks=None):
    tasks = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**",
                                              f"{reference}*.jsonl"),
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
                cert = certified_endpoints(rec) or {}
                bad = sorted(a for a, (lo, hi) in cert.items()
                             if not (lo and hi))
                if not bad:
                    continue
                k = len(rec.get("evidence") or {})
                tasks.append({"instance": rec["instance"], "benchmark": bench,
                              "evidence_atoms": k,
                              "evidence": rec.get("evidence") or {},
                              "atoms": bad, "per_solve": per_solve,
                              "results_dir": results_dir})
    with open(tasks_path, "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in tasks)
    n_end = sum(len(t["atoms"]) for t in tasks)
    print(f"{len(tasks)} task(s), {n_end} atom(s) with an uncertified "
          f"endpoint -> {tasks_path}")


def run(tasks_path, index, memory_limit_gb=8.0):
    with open(tasks_path) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    t = tasks[index - 1]
    kw = {"solver": "scip", "per_solve": t["per_solve"], "atoms": t["atoms"],
          "cache": False}
    name = run_name("cjt", kw)
    limit = 2 * len(t["atoms"]) * float(t["per_solve"]) / 0.9 + 600
    rec = run_single(t["instance"], "cjt", evidence=t["evidence"],
                     verbosity=0, time_limit=limit,
                     memory_limit_gb=memory_limit_gb, **kw)
    rec.update({"instance": t["instance"], "benchmark": t["benchmark"],
                "evidence_atoms": t["evidence_atoms"],
                "evidence": t["evidence"]})
    out_dir = os.path.join(t["results_dir"], t["benchmark"],
                           f"ev{t['evidence_atoms']}")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.task{index}.jsonl")
    with open(out, "w") as f:
        f.write(json.dumps(rec) + "\n")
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
    b = sub.add_parser("run")
    b.add_argument("--tasks", required=True)
    b.add_argument("--index", type=int, required=True, help="1-based")
    b.add_argument("--memory-limit", type=float, default=8.0)
    args = p.parse_args()
    if args.cmd == "plan":
        plan(args.results_dir, args.reference, args.per_solve_limit,
             args.tasks, args.benchmarks)
    else:
        run(args.tasks, args.index, args.memory_limit)


if __name__ == "__main__":
    main()
