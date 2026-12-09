"""Run a single inference algorithm on a single LCN instance.

Core building block for the experimental pipeline. Can be used standalone
or called from run_experiment.py.

Runs (see experiments/runs.py for the registry and the naming rules):
    exact_scip / exact_ipopt   2^n joint NLP            --algorithm exact --solver scip|ipopt
    exact_couenne              2^n joint NLP, Couenne   --algorithm exact --solver couenne
    exact_<S>_ord              ... with CJT's ordered rows    --lmc ordered
    ariel                      ARIEL (ipopt)            --algorithm ariel
    cjt_scip / cjt_ipopt       Credal Junction Tree     --algorithm cjt --solver scip|ipopt
    cjt_<S>_cut                ... + CVE objective cuts under evidence  --cve-cut
    consistency_<S>            is D_LCN empty? (one CJT solve)  --algorithm consistency
    cve                        credal VE (exact)        --algorithm cve
    cve_eps_<E>                credal VE, FPTAS         --algorithm cve --epsilon E
    ivbp                       interval (credal) BP     --algorithm ivbp
    cdve                       coordinate descent + VE  --algorithm cdve
``--run NAME`` is the same as the corresponding --algorithm/flags. ``--solver``
is required for exact and cjt.

Build stages (``STAGES``, run with --stage instead of --algorithm) write the
caches the credal-network algorithms load: ``compile`` (the .cn interval
credal network) and ``enumerate`` (the .vtx extreme points).

Usage:
    python experiments/run_algorithm.py \
        --instance benchmarks/tree_small_fr/tree_fr_n5_1.lcn --run cjt_scip
    python experiments/run_algorithm.py --instance ... --run cve_eps_0.1
    python experiments/run_algorithm.py --instance ... --algorithm cjt --solver ipopt
"""

import os
import argparse
import json
import math
import multiprocessing
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import (ALGORITHMS, SOLVERS, SOLVER_ALGORITHMS,  # noqa: E402
                  guarantee, params_of, parse_run, run_name)

from lcn.core.model import LCN
from lcn.inference.marginal.exact import ExactInference
from lcn.inference.marginal.ariel import ArielInference
from lcn.inference.marginal.cn.credal_network import CredalNetwork
from lcn.inference.marginal.cn.vertices import CredalNetworkVertices
from lcn.inference.marginal.cn.ivbp import IntervalBP
from lcn.inference.marginal.cn.cdve import CDVE
from lcn.inference.marginal.cn.cve import CredalVE
from lcn.inference.marginal.cn.cjt import CredalJT
from lcn.inference.utils.global_solvers import (GLOBAL_SOLVERS, deadline_passed,  # noqa: E402
                                                set_deadline)


def set_num_threads(n):
    """Pin BLAS/LAPACK/OpenMP thread count. Must be called before
    importing numpy, pyomo, or any numerical library."""
    t = str(n)
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["VECLIB_MAXIMUM_THREADS"] = t
    os.environ["NUMEXPR_NUM_THREADS"] = t


# Default to 1 thread for reproducible benchmarking.
# Can be overridden by calling set_num_threads() before _ensure_imports(),
# or via the --num-threads CLI flag.
_DEFAULT_NUM_THREADS = 1
if "OMP_NUM_THREADS" not in os.environ:
    set_num_threads(_DEFAULT_NUM_THREADS)

STAGES = ["compile", "enumerate"]

# Algorithms that run on a (compiled) credal network built from the chain-graph
# factorization. CJT uses only its structure (no interval solves, no vertices).
_CN_ALGORITHMS = {"cjt", "ivbp", "cve", "cdve", "l2u", "cnmc", "consistency"}

# CVE objective cut of cjt_*_cut: CVE gets this share of the run limit (at
# most _CUT_CVE_MAX seconds); the endpoint budget is split over the rest.
_CUT_CVE_SHARE = 0.1
_CUT_CVE_MAX = 600.0

# Engine backends for the algorithms that solve a nonlinear program (no
# default: the solver is part of the run name, see runs.py).
ENGINE_SOLVERS = SOLVERS


def identity(algorithm, kwargs):
    """Fields identifying a run in every record: the canonical ``run`` name,
    the ``algorithm``, its name-relevant ``params`` and its ``guarantee``.
    Build stages are their own run."""
    if algorithm in STAGES:
        return {"run": algorithm, "algorithm": algorithm, "params": {},
                "guarantee": None}
    name = run_name(algorithm, kwargs)
    return {"run": name, "algorithm": algorithm,
            "params": params_of(algorithm, kwargs),
            "guarantee": guarantee(name)}


def _compilation_method(cnv):
    """Compiler provenance of the intervals/vertices used by this run.

    Legacy .vtx files do not record their compiler mode. Their companion .cn
    (if any) supplies structure on a vertex-cache hit, but cannot establish
    how the cached vertices were compiled.
    """
    if cnv.loaded_vertices_from_cache:
        return "cached_or_unknown"
    return getattr(cnv.cn, "compilation_method", "cached_or_unknown")


def _compute_induced_width(cn):
    """Compute the induced width (treewidth upper bound) from a CredalNetwork.

    Accepts either a CredalNetwork or a CredalNetworkVertices (the latter's
    ``.cn`` is used), so it works for a vertex-free build (e.g. CredalJT) and
    for the compile-only path that never builds vertices.

    Replays the min-fill elimination on the interaction graph built from
    the potential scopes.  The induced width is the maximum number of
    neighbours a variable has at the moment it is eliminated.
    """
    # Unwrap a CredalNetworkVertices to its CredalNetwork.
    if hasattr(cn, "cn"):
        cn = cn.cn

    # Collect the per-node CPT scopes [node] + parents from the CredalNetwork
    # factors. The factor/child order and parents match the pyAgrum bn_min arcs,
    # so the induced width is identical to a vertex-based derivation.
    scopes = []
    for factor in cn.factors:
        entry = factor[0]
        scopes.append([entry["child"]] + list(entry["parents"]))

    # Build interaction graph
    all_vars = set()
    for s in scopes:
        all_vars.update(s)
    adj = {v: set() for v in all_vars}
    for s in scopes:
        for i, u in enumerate(s):
            for v in s[i + 1:]:
                adj[u].add(v)
                adj[v].add(u)

    # Min-fill elimination, tracking max cluster size
    remaining = set(all_vars)
    max_width = 0
    for _ in range(len(all_vars)):
        # Pick variable with fewest fill edges
        best_var = None
        best_fill = float('inf')
        for v in remaining:
            nbrs = [u for u in adj[v] if u in remaining]
            fill = sum(1 for i, u in enumerate(nbrs)
                       for w in nbrs[i + 1:] if w not in adj[u])
            if fill < best_fill or (fill == best_fill and
                    (best_var is None or v < best_var)):
                best_fill = fill
                best_var = v

        # The cluster at this step = {best_var} + its remaining neighbors
        nbrs = [u for u in adj[best_var] if u in remaining]
        max_width = max(max_width, len(nbrs))

        # Add fill edges
        for i, u in enumerate(nbrs):
            for w in nbrs[i + 1:]:
                adj[u].add(w)
                adj[w].add(u)

        # Remove variable
        remaining.remove(best_var)
        for u in adj[best_var]:
            adj[u].discard(best_var)
        del adj[best_var]

    return max_width


def _run_pyagrum_cn(algorithm, cnv, evidence, max_time=None):
    """Marginal bounds from pyAgrum's CNLoopyPropagation (``l2u``) or
    CNMonteCarloSampling (``cnmc``) on the compiled credal network, in the
    engines' result format {node: (lower vector, upper vector)}. Evidence is
    keyed by atom; only single-atom nodes can be observed (and L2U needs every
    node binary), otherwise ValueError."""
    import pyagrum as gum
    cn = cnv.credal_net
    if cn is None:
        raise ValueError(f"{algorithm}: no pyAgrum CredalNet (vertex cache "
                         "hit); rerun with --no-cache")
    bn = cnv.bn_min
    if algorithm == "l2u":
        if any(bn.variable(n).domainSize() != 2 for n in bn.nodes()):
            raise ValueError("l2u needs binary nodes (no compound component)")
        cn.computeBinaryCPTMinMax()
        eng = gum.CNLoopyPropagation(cn)
    else:
        eng = gum.CNMonteCarloSampling(cn)
        eng.setMaxTime(float(max_time) if max_time is not None else 600.0)
    for atom, val in evidence.items():
        try:
            nid = bn.idFromName(atom)
        except Exception as e:
            raise ValueError(f"{algorithm}: evidence on {atom!r}, which is "
                             "part of a compound node") from e
        vec = [0.0, 0.0]
        vec[int(val)] = 1.0
        eng.addEvidence(nid, vec)
    eng.makeInference()
    out = {}
    for n in bn.nodes():
        k = bn.variable(n).domainSize()
        lo, hi = eng.marginalMin(n), eng.marginalMax(n)
        out[bn.variable(n).name()] = ([float(lo[i]) for i in range(k)],
                                      [float(hi[i]) for i in range(k)])
    return out


def _filter_singletons(results):
    """Keep only singleton variables (no '-' in name) from a results dict."""
    return {k: v for k, v in results.items() if "-" not in k}


def _marginals_to_dict(results):
    """Convert numpy marginals to JSON-serializable dict."""
    out = {}
    for var, (lo, hi) in results.items():
        out[var] = {
            "lower": [round(float(x), 8) for x in lo],
            "upper": [round(float(x), 8) for x in hi],
        }
    return out


def _set_memory_limit(memory_limit_gb):
    """Cap this process's virtual address space (RLIMIT_AS) at
    ``memory_limit_gb`` gigabytes. Best-effort: on platforms where RLIMIT_AS is
    unsupported or ignored (some macOS configurations) this silently degrades to
    no limit. Authoritative on Linux/RHEL 9.

    The limit is enforced *per process*. For ``compile``/``enumerate``'s
    per-family interval solves this now bounds the whole build directly: those
    solves run on a ``ThreadPoolExecutor`` in this one interpreter (not a process
    pool), so ``--n-jobs K`` no longer multiplies the resident Python heap. The
    ``enumerate`` step's LRS vertex enumeration also runs in-process (serial), so
    it too is bounded. The one out-of-band allocator RLIMIT_AS does not cover is
    the ipopt subprocess each solve spawns.

    Exceeding the limit makes Python allocations raise ``MemoryError``; native
    allocations may instead abort the process (SIGKILL/SIGSEGV/SIGABRT), which
    the parent classifies as an out-of-memory outcome.
    """
    if memory_limit_gb is None:
        return
    try:
        import resource
        nbytes = int(memory_limit_gb * (1024 ** 3))
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        # Do not raise the hard limit; clamp the soft limit to it if needed.
        if hard != resource.RLIM_INFINITY:
            nbytes = min(nbytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (nbytes, hard))
    except (ImportError, ValueError, OSError) as e:
        print(f"[warn] could not set memory limit ({memory_limit_gb} GB): {e}")


def _maxrss_mb(who="self"):
    """Peak resident set size in MiB of this process (``self``) or of its
    waited-for children (``children``, e.g. the ipopt/SCIP subprocesses, or
    the worker as seen from run_single). None where unavailable."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF if who == "self"
                               else resource.RUSAGE_CHILDREN).ru_maxrss
    except (ImportError, ValueError, OSError):
        return None
    # ru_maxrss is in KiB on Linux, in bytes on macOS
    return round(r / (2**20 if sys.platform == "darwin" else 2**10), 1)


def _run_single_worker(queue, lcn_file, algorithm, evidence, verbosity, kwargs,
                       memory_limit_gb=None):
    """Worker function for multiprocessing time/memory limit enforcement."""
    # Set the address-space cap FIRST, before any numerical allocation.
    _set_memory_limit(memory_limit_gb)
    try:
        result = _run_single_impl(
            lcn_file, algorithm, evidence, verbosity, **kwargs)
    except MemoryError:
        result = {
            **identity(algorithm, kwargs),
            "build_time": 0.0,
            "run_time": 0.0,
            "total_time": 0.0,
            "induced_width": None,
            "status": "memory",
            "marginals": {},
            "error": f"Memory limit exceeded ({memory_limit_gb} GB)",
        }
    # Peak memory of the run (treewidth sweep: memory-outs get a growth
    # curve, not just a failure): the worker itself, and its solver
    # subprocesses (ipopt / SCIP / the LRS worker) that it waited for.
    result["max_rss_mb"] = _maxrss_mb("self")
    result["max_rss_children_mb"] = _maxrss_mb("children")
    queue.put(result)


# Share of the per-instance time limit the exact engines may use before they
# stop (the rest covers writing the record before the watchdog fires).
DEADLINE_SHARE = 0.95


def _apply_timeout_rule(result, algorithm, kwargs):
    """A run of a GLOBAL solver (exact / cjt with scip or couenne) counts as a
    timeout unless every marginal it solved is certified within the time
    limit. The partial bounds stay in the record; ``timeout_reason`` is
    "deadline" (the run deadline was reached) or "uncertified" (a solve ended
    uncertified before it, e.g. a numerical stop or a non-exact route)."""
    if algorithm not in ("exact", "cjt") or result.get("status") != "ok":
        return result
    if kwargs.get("solver") not in GLOBAL_SOLVERS:
        return result
    if algorithm == "cjt":
        ok = bool(result.get("cjt_certified"))
    else:
        st = result.get("exact_status") or {}
        ok = bool(st) and all(v == "confirmed" for e in st.values()
                              for v in e.values())
    if not ok:
        result["status"] = "timeout"
        result["timeout_reason"] = ("deadline" if deadline_passed()
                                    else "uncertified")
        result["error"] = ("not every marginal certified within the time "
                           f"limit ({result['timeout_reason']})")
    return result


def _validate_requested_output(result, requested_atoms, tol=1e-6):
    """Reject incomplete or invalid probability intervals, preserving raw data.

    In particular an untouched sampler sentinel [1, 0] is not an inner
    interval. Checking both binary states also catches malformed adapters.
    """
    requested = set(requested_atoms)
    marginals = result.get("marginals") or {}
    issues = [f"missing atom: {a}" for a in sorted(requested - set(marginals))]
    for atom, marginal in marginals.items():
        try:
            lower, upper = marginal["lower"], marginal["upper"]
            valid = len(lower) == len(upper) == 2
            values = [float(v) for v in list(lower) + list(upper)]
            valid = valid and all(math.isfinite(v) and -tol <= v <= 1 + tol
                                  for v in values)
            valid = valid and all(float(lo) <= float(hi) + tol
                                  for lo, hi in zip(lower, upper))
            valid = valid and sum(map(float, lower)) <= 1 + tol \
                and sum(map(float, upper)) >= 1 - tol
        except (KeyError, TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            issues.append(f"invalid probability interval: {atom}")
    result["requested_atoms"] = sorted(requested)
    result["output_validation"] = {"valid": not issues, "issues": issues,
                                   "tolerance": tol}
    if issues:
        result["status"] = "error"
        result["error"] = "; ".join(issues)
    return result


def _cve_cut(lcn_file, evidence, budget, memory_limit_gb=None):
    """Numerical CVE objective cuts for cjt_*_cut, when
    D_LCN provably factorizes (``cn_factorizing`` True, always for DAG-
    structured LCNs). Then every member of D_LCN is in the strong extension
    (prop:inclusion), so CVE's exact strong-extension interval contains the
    D_LCN interval of P(a | e) in exact arithmetic. The floating-point CVE
    interval and fixed padding are not validated outward-error certificates;
    these runs are numerical assists, not independent validation of CVE.
    Only under evidence (without it CJT certifies readily). CVE runs in its
    own process with ``budget`` seconds; any failure means no cut.

    Returns {"used", "reason", "time", "factorizing", "bounds"}, bounds =
    {atom: (lo, hi)} of P(atom=1 | e) or None."""
    info = {"used": False, "reason": None, "time": None,
            "factorizing": None, "bounds": None,
            "source": "floating_point_cve", "independently_validated": False,
            "padding_is_error_bound": False}
    if not evidence:
        info["reason"] = "no evidence"
        return info
    t0 = time.time()
    rec = run_single(lcn_file, "cve", evidence=evidence, verbosity=0,
                     time_limit=budget, memory_limit_gb=memory_limit_gb,
                     cache=False)
    info["time"] = round(time.time() - t0, 4)
    info["factorizing"] = rec.get("cn_factorizing")
    if rec.get("status") != "ok":
        info["reason"] = f"cve {rec.get('status')}"
        return info
    if rec.get("cn_factorizing") is not True:
        info["reason"] = "not certified factorizing"
        return info
    bounds = {}
    for a, m in (rec.get("marginals") or {}).items():
        if a in evidence:
            continue
        try:
            lo, hi = float(m["lower"][1]), float(m["upper"][1])
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi <= 1):
                continue
            bounds[a] = (lo, hi)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    info["bounds"] = bounds or None
    info["used"] = bool(bounds)
    info["reason"] = "ok" if bounds else "no marginals"
    return info


def run_single(lcn_file, algorithm, evidence=None, verbosity=0,
               time_limit=None, memory_limit_gb=None, **kwargs):
    """
    Run one algorithm on one LCN instance, with optional time limit.

    Args:
        lcn_file: path to .lcn file
        algorithm: one of ALGORITHMS, or a build stage of STAGES
        evidence: dict of evidence (default: {})
        verbosity: 0=silent
        time_limit: max wall-clock seconds (None=unlimited). Enforced by
                    running the algorithm in a subprocess that is killed
                    if it exceeds the limit.
        memory_limit_gb: max virtual address space per process, in GB
                    (None=unlimited). Enforced via RLIMIT_AS inside the
                    subprocess (best-effort; authoritative on Linux). The
                    per-family solves are now threaded (one interpreter), so
                    n_jobs>1 no longer multiplies the resident Python heap;
                    ipopt subprocesses and the enumerate step's process-based
                    LRS remain out of RLIMIT_AS scope.
        **kwargs: algorithm-specific params

    Returns:
        dict with keys: algorithm, build_time, run_time, total_time,
        induced_width, status, marginals, error, plus the identity fields
        run / algorithm / params / guarantee (see ``identity``). status is
        one of {ok, error, timeout, memory}.

    Raises:
        ValueError for an unknown algorithm or a missing / invalid solver of
        exact and cjt (a usage error, not a failed run).
    """
    if evidence is None:
        evidence = {}
    if algorithm not in ALGORITHMS and algorithm not in STAGES:
        raise ValueError(f"unknown algorithm {algorithm!r}; use one of "
                         f"{ALGORITHMS} or stages {STAGES}")
    if algorithm not in STAGES:
        run_name(algorithm, kwargs)          # validates the solver

    # The time limit is PER INSTANCE (one run on one instance). The exact
    # engines (exact, cjt) solve two endpoints per atom one after another;
    # every solve may use the time left before a run deadline at
    # DEADLINE_SHARE * time_limit (set in the worker, global_solvers.set_deadline),
    # so the engine stops cleanly -- with sound partial bounds -- before the
    # watchdog kills the run. A run of a global solver whose endpoints are not
    # all certified by then is a TIMEOUT (_apply_timeout_rule). An explicit
    # --per-solve-limit (runs *_ps<S>) additionally caps each solve.
    if algorithm == "cjt" and kwargs.get("cut") and evidence:
        kwargs["cut_cve_budget"] = (
            min(_CUT_CVE_MAX, _CUT_CVE_SHARE * time_limit)
            if time_limit is not None else _CUT_CVE_MAX)
    if algorithm in ("exact", "cjt") and kwargs.get("per_solve") is not None:
        kwargs["engine_time_limit"] = float(kwargs["per_solve"])
    if time_limit is not None and algorithm in ("exact", "cjt"):
        kwargs.setdefault("engine_time_limit", float(time_limit))
        kwargs["_deadline"] = time.time() + DEADLINE_SHARE * float(time_limit)
    if algorithm == "consistency" and "engine_time_limit" not in kwargs:
        kwargs["engine_time_limit"] = (0.9 * time_limit if time_limit
                                       is not None else 3600.0)

    # Fast path: no isolation needed when neither limit is set.
    if time_limit is None and memory_limit_gb is None:
        return _run_single_impl(
            lcn_file, algorithm, evidence, verbosity, **kwargs)

    # Run in a subprocess so both the wall-clock watchdog (parent-side join) and
    # the memory cap (RLIMIT_AS set inside the worker) can be enforced.
    queue = multiprocessing.Queue()
    proc = multiprocessing.Process(
        target=_run_single_worker,
        args=(queue, lcn_file, algorithm, evidence, verbosity, kwargs,
              memory_limit_gb))
    proc.start()
    proc.join(timeout=time_limit)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return _with_child_rss({
            **identity(algorithm, kwargs),
            "build_time": 0.0,
            "run_time": 0.0,
            "total_time": round(time_limit, 4) if time_limit else 0.0,
            "induced_width": None,
            "status": "timeout",
            "marginals": {},
            "error": (f"Time limit exceeded ({time_limit}s)"
                      if time_limit else "Time limit exceeded"),
        })

    if not queue.empty():
        return queue.get_nowait()

    # The worker exited without putting a result. When a memory limit is in
    # effect and the process was killed by a signal (native allocation abort or
    # the OOM killer), classify it as an out-of-memory outcome; RLIMIT_AS
    # breaches typically surface as SIGKILL/SIGSEGV/SIGABRT.
    exitcode = proc.exitcode
    killed_by_signal = exitcode is not None and exitcode < 0
    oom_signals = {-signal.SIGKILL, -signal.SIGSEGV, -signal.SIGABRT}
    if memory_limit_gb is not None and killed_by_signal \
            and exitcode in oom_signals:
        return _with_child_rss({
            **identity(algorithm, kwargs),
            "build_time": 0.0,
            "run_time": 0.0,
            "total_time": 0.0,
            "induced_width": None,
            "status": "memory",
            "marginals": {},
            "error": (f"Memory limit exceeded ({memory_limit_gb} GB); "
                      f"worker killed by signal {-exitcode}"),
        })

    sig_note = (f" (killed by signal {-exitcode})" if killed_by_signal
                else f" (exit code {exitcode})")
    return _with_child_rss({
        **identity(algorithm, kwargs),
        "build_time": 0.0,
        "run_time": 0.0,
        "total_time": 0.0,
        "induced_width": None,
        "status": "error",
        "marginals": {},
        "error": f"Worker process exited without result{sig_note}",
    })


def _with_child_rss(result):
    """Records written by the parent (the worker died or was killed): the peak
    RSS of the waited-for children, an upper bound on the worker's (exact in
    a task, which runs one instance per process)."""
    result["max_rss_mb"] = _maxrss_mb("children")
    return result


def _run_single_impl(lcn_file, algorithm, evidence=None, verbosity=0, **kwargs):
    """Run one algorithm on one LCN instance (no timeout enforcement)."""
    if evidence is None:
        evidence = {}
    deadline = kwargs.pop("_deadline", None)
    set_deadline(deadline)

    # Load LCN
    lcn_model = LCN()
    lcn_model.from_lcn(file_name=lcn_file)

    result = {
        **identity(algorithm, kwargs),
        "build_time": 0.0,
        "run_time": 0.0,
        "total_time": 0.0,
        "induced_width": None,
        "status": "ok",
        "marginals": {},
        "error": None,
    }
    # Budget of the exact engines (exact, cjt): the per-instance deadline, and
    # an explicit per-endpoint cap (--per-solve-limit) when given.
    if deadline is not None:
        result["engine_budget"] = round(deadline - time.time(), 1)
        # endpoints solved by iterative deepening (cjt.solve_endpoints)
        result["scheduler"] = "deepening"
    if kwargs.get("per_solve") is not None:
        result["per_solve_limit"] = float(kwargs["per_solve"])

    try:
        t_start = time.time()

        if algorithm == "compile":
            # Compile the LCN into its credal network (chain-graph factorization
            # + interval local credal sets) and save it alongside the .lcn as a
            # .cn, recording the per-family solve wall-clock as compile_time.
            # The expensive per-family interval solves parallelize over n_jobs
            # worker threads (each min/max solve is one task; ipopt runs as a
            # GIL-releasing subprocess).
            fact_method = kwargs.get("factorization_method", "linear")
            n_jobs = kwargs.get("n_jobs", 1)
            cn_solver = kwargs.get("cn_solver", "ipopt")
            cn_time_limit = kwargs.get("solver_time_limit", None)
            cn_gap_tol = kwargs.get("gap_tol", 0.0)
            merge_budget = kwargs.get("merge_budget", 1)
            use_highs = kwargs.get("use_highs", True)

            t_compile = time.perf_counter()
            cn = CredalNetwork.from_lcn(
                lcn_model, method=fact_method, solver=cn_solver,
                time_limit=cn_time_limit, gap_tol=cn_gap_tol,
                n_jobs=n_jobs, merge_budget=merge_budget,
                solve_families=True, verbosity=verbosity, use_highs=use_highs)
            compile_time = time.perf_counter() - t_compile

            cn_path = os.path.splitext(lcn_file)[0] + ".cn"
            cn.save_cn(cn_path, method=fact_method, merge_budget=merge_budget,
                       solver=cn_solver, compile_time=round(compile_time, 4),
                       n_jobs=n_jobs)

            result["build_time"] = round(compile_time, 4)
            result["compilation_method"] = cn.compilation_method
            result["run_time"] = 0.0
            result["induced_width"] = _compute_induced_width(cn)
            result["cn_path"] = cn_path
            result["compile_time"] = round(compile_time, 4)
            result["total_time"] = round(compile_time, 4)
            # No marginals for a compile step.
            result["marginals"] = {}
            return result

        elif algorithm == "enumerate":
            # Enumerate (LRS) the extreme points of every local credal set and
            # save them alongside the .lcn as a .vtx, recording the enumeration
            # wall-clock. The LRS enumeration runs serially (it is cheap and
            # treewidth-bounded, and pyAgrum's LRS holds the GIL and is not
            # thread-safe); n_jobs affects only the compile-time per-family
            # solves. Records both compile_time and enumeration_time so downstream
            # engines can report build_time = compile_time + enumeration_time.
            fact_method = kwargs.get("factorization_method", "linear")
            n_jobs = kwargs.get("n_jobs", 1)
            cn_solver = kwargs.get("cn_solver", "ipopt")
            cn_time_limit = kwargs.get("solver_time_limit", None)
            cn_gap_tol = kwargs.get("gap_tol", 0.0)
            merge_budget = kwargs.get("merge_budget", 1)
            use_cache = kwargs.get("cache", True)
            use_highs = kwargs.get("use_highs", True)

            cn_path = os.path.splitext(lcn_file)[0] + ".cn"

            # Step 1: ensure a matching .cn exists on disk (so both artifacts are
            # produced and the .vtx carries a real compile_time). Reuse a valid
            # cached .cn; otherwise compile once and save it.
            compile_time = None
            cn_meta = (CredalNetwork.cn_metadata(cn_path) if use_cache else None)
            if cn_meta is not None and cn_meta.get("method") == fact_method \
                    and (cn_meta.get("merge_budget") or 1) == (merge_budget or 1) \
                    and cn_meta.get("solver") == cn_solver:
                compile_time = cn_meta.get("compile_time")
            else:
                t_compile = time.perf_counter()
                cn_obj = CredalNetwork.from_lcn(
                    lcn_model, method=fact_method, solver=cn_solver,
                    time_limit=cn_time_limit, gap_tol=cn_gap_tol,
                    n_jobs=n_jobs, merge_budget=merge_budget,
                    solve_families=True, verbosity=verbosity, use_highs=use_highs)
                compile_time = time.perf_counter() - t_compile
                cn_obj.save_cn(cn_path, method=fact_method,
                               merge_budget=merge_budget, solver=cn_solver,
                               compile_time=round(compile_time, 4), n_jobs=n_jobs)

            # Step 2: enumerate. With the .cn now present, from_lcn hits the .cn
            # cache (sets cnv.compile_time) and runs the parallel LRS.
            cnv = CredalNetworkVertices.from_lcn(
                lcn_model, method=fact_method, solver=cn_solver,
                time_limit=cn_time_limit, gap_tol=cn_gap_tol,
                n_jobs=n_jobs, merge_budget=merge_budget,
                enumerate_vertices=True, solve_families=True,
                lcn_file=lcn_file, cache=use_cache, verbosity=verbosity,
                use_highs=use_highs)
            # Fall back to the locally-measured compile_time if the cache path
            # did not populate it (e.g. --no-cache).
            if cnv.compile_time is None:
                cnv.compile_time = (round(compile_time, 4)
                                    if compile_time is not None else None)

            vtx_path = os.path.splitext(lcn_file)[0] + ".vtx"
            cnv.save_vtx(
                vtx_path, method=fact_method, merge_budget=merge_budget,
                solver=cn_solver,
                enumeration_time=(round(cnv.enumeration_time, 4)
                                  if cnv.enumeration_time is not None else None),
                compile_time=(round(cnv.compile_time, 4)
                              if cnv.compile_time is not None else None),
                n_jobs=n_jobs)

            n_vertices = sum(len(vs) for cfgs in cnv.extreme_points.values()
                             for vs in cfgs.values())
            result["build_time"] = round(cnv.build_time, 4)
            result["compilation_method"] = _compilation_method(cnv)
            result["run_time"] = 0.0
            result["induced_width"] = _compute_induced_width(cnv)
            result["vtx_path"] = vtx_path
            result["enumeration_time"] = (round(cnv.enumeration_time, 4)
                                          if cnv.enumeration_time is not None
                                          else None)
            result["compile_time"] = (round(cnv.compile_time, 4)
                                      if cnv.compile_time is not None else None)
            result["n_vertices"] = n_vertices
            result["loaded_vertices_from_cache"] = bool(
                cnv.loaded_vertices_from_cache)
            result["total_time"] = round(cnv.build_time, 4)
            result["marginals"] = {}
            return result

        elif algorithm == "exact":
            # Direct optimization over the 2^n joint: --solver scip (spatial
            # branch-and-bound, certified per endpoint) or ipopt (local, with
            # the SLSQP fallback; uncertified).
            pe = params_of("exact", kwargs)
            solver = pe["solver"]
            algo = ExactInference(lcn=lcn_model)
            ex_kw = {}
            if solver != "ipopt":
                ex_kw = {"lmc": pe["lmc"], "feastol": pe["feastol"],
                         "atoms": kwargs.get("atoms")}
            if kwargs.get("atoms") is not None:
                result["atoms_subset"] = sorted(kwargs["atoms"])
            raw = algo.run(
                evidence=evidence, solver=solver, verbosity=verbosity,
                debug=(solver == "ipopt"),
                time_limit=kwargs.get("engine_time_limit", 3600.0), **ex_kw)
            marginals = _filter_singletons(raw)
            if solver != "ipopt":
                result["exact_lmc"] = getattr(algo, "lmc_info", None)
            if solver != "ipopt" and getattr(algo, "status", None):
                # Per-endpoint certification, used by the analysis to restrict
                # a reference to certified bounds.
                result["exact_status"] = {
                    a: {s: algo.status[a][s][2] for s in ("min", "max")}
                    for a in algo.status}
                result["exact_details"] = getattr(algo, "solve_details", None)
                result["exact_schedule"] = getattr(algo, "schedule", None)
            t_end = time.time()
            result["run_time"] = round(t_end - t_start, 4)

        elif algorithm == "ariel":
            n_iters = params_of("ariel", kwargs)["n_iters"]
            threshold = kwargs.get("threshold", 1e-6)
            algo = ArielInference(lcn=lcn_model)
            raw = algo.run(
                n_iters=n_iters, threshold=threshold,
                evidence=evidence, verbosity=verbosity)
            marginals = _filter_singletons(raw)
            result["ariel_iterations"] = getattr(algo, "iterations", None)
            result["ariel_converged"] = getattr(algo, "converged", None)
            result["ariel_delta"] = getattr(algo, "final_delta", None)
            t_end = time.time()
            result["run_time"] = round(t_end - t_start, 4)

        elif algorithm in _CN_ALGORITHMS:
            # Build the credal network vertices (chain-graph factorization +
            # interval local credal sets + extreme-point enumeration). The
            # whole pipeline is timed by CredalNetworkVertices.from_lcn via
            # perf_counter; build_time is reported in the experiments.
            fact_method = kwargs.get("factorization_method", "linear")
            n_jobs = kwargs.get("n_jobs", 1)
            cn_solver = kwargs.get("cn_solver", "ipopt")
            cn_time_limit = kwargs.get("solver_time_limit", None)
            cn_gap_tol = kwargs.get("gap_tol", 0.0)
            merge_budget = kwargs.get("merge_budget", 1)
            # CredalJT formulates its NLP from the LCN sentences and LMC
            # equalities and needs only the chain-graph STRUCTURE -- not the
            # per-family interval local credal sets and not the enumerated
            # extreme points. So for cjt skip both the per-family min/max
            # interval solves (solve_families=False) and the LRS vertex
            # enumeration (which solve_families=False forces off anyway). This
            # keeps the reported build_time to just the symbolic factorization.
            is_cjt = algorithm in ("cjt", "consistency")
            enumerate_vertices = not is_cjt
            solve_families = not is_cjt
            # Transparent .cn cache: reuse a compiled network next to the .lcn
            # when its (method, merge_budget, solver) match. Disabled via
            # --no-cache (kwargs["cache"]=False) and inherently off for cjt
            # (structure-only build carries no cacheable intervals).
            # The pyAgrum baselines need the gum.CredalNet, which a vertex-
            # cache hit does not rebuild.
            use_cache = kwargs.get("cache", True) and solve_families and \
                algorithm not in ("l2u", "cnmc")
            use_highs = kwargs.get("use_highs", True)
            cnv = CredalNetworkVertices.from_lcn(
                lcn_model, method=fact_method, solver=cn_solver,
                time_limit=cn_time_limit, gap_tol=cn_gap_tol,
                n_jobs=n_jobs, merge_budget=merge_budget,
                enumerate_vertices=enumerate_vertices,
                solve_families=solve_families,
                lcn_file=lcn_file, cache=use_cache, verbosity=verbosity,
                use_highs=use_highs)
            result["build_time"] = round(cnv.build_time, 4)
            result["compilation_method"] = _compilation_method(cnv)
            result["induced_width"] = _compute_induced_width(cnv)
            # Surface cache provenance for analysis (both cache layers).
            result["loaded_from_cache"] = bool(cnv.loaded_from_cache)
            result["loaded_vertices_from_cache"] = bool(
                cnv.loaded_vertices_from_cache)
            if cnv.compile_time is not None:
                result["compile_time"] = round(cnv.compile_time, 4)
            if cnv.enumeration_time is not None:
                result["enumeration_time"] = round(cnv.enumeration_time, 4)
            # Whether D_LCN provably factorizes along the component DAG: True
            # (certified, always for DAG-structured LCNs) or None (unknown).
            # Transferring exact/outer compiled bounds also requires an LCN
            # member with positive evidence probability (consistency for
            # marginals) and validated outer local sets (prop:inclusion).
            try:
                from lcn.inference.marginal.cn.realizability import (
                    factorizing_certified,
                )
                result["cn_factorizing"] = factorizing_certified(lcn_model,
                                                                 cnv)
            except Exception:  # noqa: BLE001 -- diagnostic only
                result["cn_factorizing"] = None

            # Run the algorithm — timed separately
            t_run_start = time.time()
            if algorithm == "ivbp":
                algo = IntervalBP(cnv=cnv)
                raw = algo.run(
                    evidence=evidence,
                    n_iters=params_of("ivbp", kwargs)["n_iters"],
                    threshold=kwargs.get("threshold", 1e-6),
                    verbosity=verbosity)
                # Exact iff the credal network is a polytree (and the sweeps
                # reached the fixed point); otherwise loopy, no guarantee.
                result["ivbp_exact"] = bool(algo.exact)
                result["ivbp_converged"] = bool(algo.converged)
                result["ivbp_zero_mass"] = bool(getattr(algo, "zero_mass", False))
                result["ivbp_iterations"] = int(algo.iterations)
            elif algorithm == "cdve":
                v = params_of("cdve", kwargs)
                algo = CDVE(cnv=cnv)
                raw = algo.run(
                    evidence=evidence, n_iters=v["n_iters"],
                    n_restarts=v["n_restarts"], verbosity=verbosity)
                result["cdve_sweeps"] = int(algo.sweeps)
                result["cdve_eliminations"] = int(algo.n_eliminations)
            elif algorithm in ("l2u", "cnmc"):
                # pyAgrum's own credal-network engines on the compiled
                # network: L2U (loopy 2U, binary nodes only, no guarantee) and
                # Monte-Carlo vertex sampling (inner for D_SE). Baselines for
                # review M6.
                raw = _run_pyagrum_cn(algorithm, cnv, evidence or {},
                                      kwargs.get("time_limit_hint"))
            elif algorithm == "cve":
                # epsilon None/0 -> exact CVE; > 0 -> the FPTAS (inner bounds
                # within a factor 1 + epsilon of the exact ones).
                v = params_of("cve", kwargs)
                algo = CredalVE(cnv=cnv)
                raw = algo.run(evidence=evidence, epsilon=v["epsilon"],
                               verbosity=verbosity)
                result["cve_alpha"] = algo.alpha
                result["cve_quotient_ops"] = algo.n_quotient_ops
                result["cve_guarantee"] = algo.guarantee
                result["max_potential_size"] = algo.max_potential_size
            elif algorithm == "consistency":
                algo = CredalJT(cnv=cnv)
                rep_c = algo.check_consistency(
                    solver=params_of("consistency", kwargs)["solver"],
                    time_limit=kwargs.get("engine_time_limit", 3600.0),
                    verbosity=verbosity)
                result["consistency"] = rep_c["status"]
                result["consistency_report"] = rep_c
                result["induced_width"] = rep_c.get("width")
                raw = {}
            elif algorithm == "cjt":
                algo = CredalJT(cnv=cnv)
                pc = params_of("cjt", kwargs)
                cjt_kw = {}
                if pc.get("feastol") is not None:
                    # Forensics runs (review M5): tighter tolerance AND an
                    # exact-arithmetic check of every primal point.
                    cjt_kw["feastol"] = pc["feastol"]
                    cjt_kw["verify"] = True
                if pc.get("cut"):
                    cut_info = _cve_cut(lcn_file, evidence,
                                        kwargs.get("cut_cve_budget"),
                                        kwargs.get("memory_limit_gb"))
                    result["cjt_cut"] = {k: v for k, v in cut_info.items()
                                         if k != "bounds"}
                    if cut_info.get("bounds"):
                        cjt_kw["objective_bounds"] = cut_info["bounds"]
                if kwargs.get("engine_time_limit") is not None:
                    cjt_kw["time_limit"] = kwargs["engine_time_limit"]
                if kwargs.get("cert_tol") is not None:
                    cjt_kw["cert_tol"] = kwargs["cert_tol"]
                if kwargs.get("atoms") is not None:
                    cjt_kw["atoms"] = list(kwargs["atoms"])
                    result["atoms_subset"] = sorted(kwargs["atoms"])
                raw = algo.run(
                    evidence=evidence,
                    solver=params_of("cjt", kwargs)["solver"],
                    verbosity=verbosity, **cjt_kw)
                result["induced_width"] = algo.induced_width
                # Size of the shared constraint NLP (None on exact fallback).
                result["nlp_stats"] = algo.nlp_stats
                # Guarantees: H3 triage, per-solve certification, and whether
                # the reported bounds are certified EXACT over D_LCN.
                result["cjt_h3"] = algo.h3
                result["cjt_structurally_exact"] = algo.d5_exact
                # Conditional queries: "fixed" when the sentences pin P(e)
                # (unconditional program / P(e)), else "charnes-cooper".
                result["cjt_evidence_route"] = getattr(algo, "evidence_route", None)
                result["cjt_certified"] = algo.certified
                result["cjt_exact"] = algo.exact
                result["cjt_certificate_kind"] = "numerical_solver_tolerances"
                result["cjt_independently_validated_dual"] = False
                result["cjt_atom_guarantees"] = {
                    a: st.get("bound_character") for a, st in algo.atom_status.items()}
                # Per atom: is the atom's own route (shared tree or augmented
                # tree) structurally exact (H1-H4)? A certified endpoint is a
                # valid reference only if this holds too.
                result["cjt_atom_structural"] = {
                    a: bool(st.get("structural"))
                    for a, st in algo.atom_status.items()}
                result["cjt_solves"] = [
                    {k: s.get(k) for k in ("atom", "sense", "value", "primal", "dual",
                                           "gap", "termination", "certified",
                                           "cut", "cut_binding", "cut_applied",
                                           "cut_provenance_schema",
                                           "cert_tol", "feasibility_tolerance",
                                           "certificate_kind", "dual_validated",
                                           "cut_validated", "independent_of_cve",
                                           "reported_policy",
                                           "exact_check", "attempts",
                                           "seconds")
                     if k in s}
                    for s in algo.solve_status]
                result["cjt_schedule"] = getattr(algo, "schedule", None)
            t_run_end = time.time()
            result["run_time"] = round(t_run_end - t_run_start, 4)

            marginals = _filter_singletons(raw)

        else:
            raise ValueError(f"Unknown algorithm: {algorithm} "
                             f"(choose from {ALGORITHMS} or stages {STAGES})")

        result["total_time"] = round(
            result["build_time"] + result["run_time"], 4)
        result["marginals"] = _marginals_to_dict(marginals)
        if algorithm not in STAGES and algorithm != "consistency":
            requested = set(lcn_model.atoms) - set(evidence)
            if kwargs.get("atoms") is not None:
                requested &= set(kwargs["atoms"])
            _validate_requested_output(result, requested)
        _apply_timeout_rule(result, algorithm, kwargs)

    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        result["total_time"] = round(time.time() - t_start, 4)

    return result


def add_algorithm_arguments(parser):
    """Variant / build flags shared by run_algorithm.py and run_experiment.py."""
    g = parser.add_argument_group("engine and variant parameters")
    g.add_argument(
        "--solver", type=str, default=None, choices=ENGINE_SOLVERS,
        help="NLP backend for exact, cjt and consistency, REQUIRED for them: "
             "scip or couenne (global, certified per endpoint) or ipopt "
             "(local, uncertified)")
    g.add_argument(
        "--lmc", type=str, default=None, choices=["full", "ordered"],
        help="exact (global solvers): impose the full LMC (default) or CJT's "
             "ordered-Markov rows (run exact_<S>_ord)")
    g.add_argument(
        "--cve-cut", action="store_true",
        help="cjt (global solvers), with evidence: objective cuts from CVE's "
             "interval when D_LCN provably factorizes (run cjt_<S>_cut)")
    g.add_argument(
        "--feastol", type=float, default=None,
        help="exact / cjt with SCIP: numerics/feastol (run suffix _ft<F>)")
    g.add_argument(
        "--per-solve-limit", type=float, default=None,
        help="exact / cjt: cap on each endpoint solve (run suffix _ps<S>). "
             "Default: none -- the time limit is per instance, and every "
             "solve may use the time left before the run deadline (0.95 of "
             "the limit)")
    g.add_argument(
        "--atoms", type=str, default=None,
        help="cjt: comma-separated query atoms to solve (default: all); used "
             "to re-solve the uncertified endpoints of an earlier run")
    g.add_argument(
        "--cert-tol", type=float, default=None,
        help="cjt: primal-dual tolerance under which a SCIP endpoint counts as "
             "certified (default: 1e-4)")
    g.add_argument(
        "--epsilon", type=float, default=None,
        help="cve: FPTAS of Maua, de Campos & Zaffalon (2012) -- inner bounds "
             "within a factor 1 + EPSILON of the exact ones (default: exact)")
    g.add_argument(
        "--n-iters", type=int, default=None,
        help="ivbp / cdve / ariel: iteration cap (defaults 100 / 50 / 10)")
    g.add_argument(
        "--n-restarts", type=int, default=None,
        help="cdve: random-vertex restarts besides the centre start "
             "(default: 8; 0 = centre start only)")
    b = parser.add_argument_group(
        "credal-network build (cjt, cve, ivbp, cdve, stages)")
    b.add_argument(
        "--factorization-method", type=str, default="linear",
        choices=["linear", "linear-tight"],
        help="Factorization method: linear (LP) or linear-tight (LP + "
             "scope-restricted LMC equalities) (default: linear)")
    b.add_argument(
        "--merge-budget", type=int, default=1,
        help="Scope-merge budget: max flattened scope of a merged "
             "super-family (1 = no merging). Default: 1.")
    b.add_argument(
        "--cn-solver", type=str, default="ipopt", choices=["ipopt", "scip"],
        help="Solver for the per-family local credal-set problems "
             "(default: ipopt)")
    b.add_argument(
        "--n-jobs", type=int, default=1,
        help="Worker threads for the per-family credal-set solves (default: 1)")
    b.add_argument(
        "--no-cache", action="store_true",
        help="Ignore any compiled .cn/.vtx next to the .lcn and recompute")
    b.add_argument(
        "--no-highs", action="store_true",
        help="Use the ipopt subprocess instead of in-process HiGHS for the "
             "per-family LPs (numerically identical, slower)")


def kwargs_from_args(args):
    """Translate the shared CLI flags into run_single keyword arguments."""
    kwargs = {}
    for name in ("solver", "cert_tol", "epsilon", "n_iters", "n_restarts",
                 "lmc", "feastol"):
        if getattr(args, name, None) is not None:
            kwargs[name] = getattr(args, name)
    if getattr(args, "cve_cut", False):
        kwargs["cut"] = True
    if getattr(args, "per_solve_limit", None) is not None:
        kwargs["per_solve"] = args.per_solve_limit
    if getattr(args, "atoms", None):
        kwargs["atoms"] = [a for a in args.atoms.split(",") if a]
    if args.factorization_method != "linear":
        kwargs["factorization_method"] = args.factorization_method
    if args.merge_budget != 1:
        kwargs["merge_budget"] = args.merge_budget
    if args.cn_solver != "ipopt":
        kwargs["cn_solver"] = args.cn_solver
    if args.n_jobs != 1:
        kwargs["n_jobs"] = args.n_jobs
    if args.no_cache:
        kwargs["cache"] = False
    if args.no_highs:
        kwargs["use_highs"] = False
    return kwargs


def main():
    parser = argparse.ArgumentParser(
        description="Run a single inference algorithm on an LCN instance.")
    parser.add_argument(
        "--instance", type=str, required=True,
        help="Path to the .lcn file")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "--algorithm", type=str, choices=ALGORITHMS,
        help="Inference algorithm to run (with its flags)")
    what.add_argument(
        "--run", type=str, default=None,
        help="Canonical run name, e.g. cjt_scip, exact_ipopt, cve_eps_0.1, "
             "cdve (see experiments/runs.py)")
    what.add_argument(
        "--stage", type=str, choices=STAGES,
        help="Build stage to run instead (writes the .cn / .vtx cache)")
    parser.add_argument(
        "--evidence", type=str, default="{}",
        help="Evidence as JSON string (default: {})")
    add_algorithm_arguments(parser)
    parser.add_argument(
        "--time-limit", type=float, default=None,
        help="Wall-clock time limit in seconds per instance (default: unlimited)")
    parser.add_argument(
        "--memory-limit", type=float, default=None,
        help="Memory limit in GB per process, enforced via RLIMIT_AS "
             "(default: unlimited; best-effort off Linux)")
    parser.add_argument(
        "--num-threads", type=int, default=1,
        help="Number of threads for BLAS/LAPACK/ipopt (default: 1)")
    parser.add_argument(
        "--verbosity", type=int, default=2,
        help="Verbosity level (default: 2)")
    args = parser.parse_args()
    kwargs = kwargs_from_args(args)
    algorithm = args.algorithm or args.stage
    if args.run:
        try:
            algorithm, params = parse_run(args.run)
        except ValueError as e:
            parser.error(str(e))
        kwargs.update({k: v for k, v in params.items() if v is not None})
    if algorithm in SOLVER_ALGORITHMS and kwargs.get("solver") is None:
        parser.error(f"--solver {{scip,couenne,ipopt}} is required for "
                     f"{algorithm}")

    set_num_threads(args.num_threads)
    # stdout carries exactly one JSON document. The library prints progress
    # (e.g. LCN parsing) unconditionally, and with a time/memory limit the run
    # happens in a child process, so stdout is redirected to stderr at the file
    # descriptor level (inherited by children) and restored for the result.
    import sys
    sys.stdout.flush()
    saved_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        result = run_single(
            args.instance, algorithm,
            evidence=json.loads(args.evidence), verbosity=args.verbosity,
            time_limit=args.time_limit, memory_limit_gb=args.memory_limit,
            **kwargs)
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
