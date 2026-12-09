"""Small, fixed current-implementation checks; independent of the archived grid.

Run from the repository root with .venv/bin/python. Each measurement uses a
fresh process, no cache and one numerical-library thread. Raw records include
failures/timeouts. Timings from this machine must not be pooled with Xeon data.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "data/current_checks"
WIDTHS = (1, 3, 5, 7, 10)
MODELS = (
    "benchmarks/tree_small_fr_ar/tree_fr_ar_n5_1.lcn",
    "benchmarks/ktree_small_fr_ar/ktree_fr_k3_ar_n5_1.lcn",
    "benchmarks/nr_ktree/ktree_nrmix_m2_d10_n10_1.lcn",
    "benchmarks/chain_graph_tau/clinic_referral_chain_stages2_team2_seed0001.lcn",
)


def worker(args):
    sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
    from lcn.core.model import LCN
    from lcn.inference.marginal.cn.credal_network import CredalNetwork
    import analyze_results as ar
    import run_algorithm as runner
    path = ROOT / args.instance
    rec = dict(instance=args.instance, kind=args.kind, mode=args.mode,
               evidence_level=args.level,
               input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        if args.kind == "compile":
            t = time.perf_counter()
            lcn = LCN(); lcn.from_lcn(file_name=str(path))
            rec["parse_time"] = time.perf_counter() - t
            t = time.perf_counter()
            cn = CredalNetwork.from_lcn(lcn, verbosity=0,
                                       direct_intervals=args.mode == "direct")
            rec.update(status="ok", compile_time=time.perf_counter() - t,
                       compilation_method=cn.compilation_method)
            rec["bounds"] = sorted([
                [e["child"], list(e["interpretation"]), e["lobo"], e["upbo"]]
                for factor in cn.factors for e in factor.values()])
        else:
            atoms = sorted(ar.instance_atoms(str(path)))
            evidence = {atoms[0]: 1} if args.level == "ev1" else {}
            kwargs = dict(solver="scip") if args.mode == "cjt" else {}
            rec.update(runner.run_single(str(path), args.mode, evidence=evidence,
                       cache=False, verbosity=0, time_limit=30, **kwargs))
            rec.update(evidence=evidence, requested_atoms=atoms,
                       instance=args.instance)
    Path(args.output).write_text(json.dumps(rec, indent=2, default=str) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("compile", "inference"))
    p.add_argument("--mode"); p.add_argument("--instance")
    p.add_argument("--level", default="ev0"); p.add_argument("--output")
    p.add_argument("--only", choices=("compile", "inference"))
    p.add_argument("--cpu", default=platform.machine())
    args = p.parse_args()
    if args.kind:
        worker(args)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="0")
    packages = {}
    for name in ("numpy", "scipy", "pyomo", "pyagrum", "networkx"):
        packages[name] = importlib.metadata.version(name)
    source_paths = sorted((ROOT / "lcn").rglob("*.py")) + [ROOT / "experiments/run_algorithm.py"]
    metadata = dict(platform=platform.platform(), python=sys.version,
        cpu=args.cpu,
        packages=packages, numerical_library_thread_env=1, workers=1,
        scip_version=subprocess.check_output(["scip", "--version"], text=True).splitlines()[0],
        compile_wall_limit=60, inference_wall_limit=30,
        selection="seed 1; compile k=1,3,5,7,10; infer k=5,7,10; n=20,50; fixed four inference models",
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source_paths})
    (OUT / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tasks = []
    for k in WIDTHS:
        group = "ktree_sweep_fr_ar" if k <= 6 else (
            "ktree_sweep_k78_fr_ar" if k <= 8 else "ktree_sweep_k910_fr_ar")
        for n in (20, 50):
            instance = f"benchmarks/{group}/ktree_fr_k{k}_ar_n{n}_1.lcn"
            for mode in ("direct", "generic"):
                tasks.append(("compile", instance, mode, "ev0", 60))
    for k in (5, 7, 10):
        group = "ktree_sweep_fr_ar" if k <= 6 else (
            "ktree_sweep_k78_fr_ar" if k <= 8 else "ktree_sweep_k910_fr_ar")
        for n in (20, 50):
            instance = f"benchmarks/{group}/ktree_fr_k{k}_ar_n{n}_1.lcn"
            for mode in ("ivbp", "cdve"):
                tasks.append(("inference", instance, mode, "ev0", 40))
    for instance in MODELS:
        for level in ("ev0", "ev1"):
            for mode in ("cjt", "cve", "ivbp", "cdve"):
                tasks.append(("inference", instance, mode, level, 40))
    for kind, instance, mode, level, limit in tasks:
        if args.only and kind != args.only:
            continue
        output = OUT / f"{kind}-{Path(instance).stem}-{mode}-{level}.json"
        if output.exists():
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--kind", kind,
               "--mode", mode, "--instance", instance, "--level", level,
               "--output", str(output)]
        print(output.name, flush=True)
        start = time.perf_counter()
        try:
            result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                                    text=True, timeout=limit)
            if result.returncode:
                raise RuntimeError(result.stderr[-3000:])
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            output.write_text(json.dumps(dict(kind=kind, instance=instance, mode=mode,
                evidence_level=level, status="timeout" if isinstance(exc, subprocess.TimeoutExpired)
                else "error", wall_time=time.perf_counter()-start,
                input_sha256=hashlib.sha256((ROOT / instance).read_bytes()).hexdigest(),
                error=(f"Process wall limit {limit}s exceeded" if isinstance(exc, subprocess.TimeoutExpired)
                       else str(exc))), indent=2)+"\n")


if __name__ == "__main__":
    main()
