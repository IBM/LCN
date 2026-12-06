"""Per-record and per-cell tables of the treewidth sweep
(docs/research-chain-lcn/icml2027/TREEWIDTH_SWEEP_PLAN.md Sec. 5): status,
time split, peak memory, engine widths and CJT program size against the exact
moral treewidth (benchmarks/<set>/TREEWIDTH.csv). Accuracy comes from
analyze_results.py:

    python experiments/analyze_results.py --group-by benchmark,evidence,tw,size \\
        --sandwich-inner cdve --output tw_accuracy.csv --runs ...
    python experiments/tw_sweep_table.py [--results-dir results] \\
        [--cached-dir results_tw_cached] --out-dir tw_sweep_out

writes records.csv (one row per record) and cells.csv (one row per sweep,
tw, n, evidence level, run, offline). Records from --cached-dir (compiled
offline, inference from the cache) are flagged offline = 1 and must not
enter solved counts or MAE tables.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEPS = {"ktree_sweep_fr_ar": "A", "ktree_sweep_k78_fr_ar": "A",
          "ktree_sweep_k910_fr_ar": "A",
          "lattice_sweep_fr_ar": "B", "dag_tw_sweep_fr_ar": "C",
          "dag_tw_sweep2_fr_ar": "C"}


def _tw_tables():
    out = {}
    for s in SWEEPS:
        p = os.path.join(REPO, "benchmarks", s, "TREEWIDTH.csv")
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    out[(s, r["file"])] = int(r["tw"]) if r["tw"] not in (
                        "", "None") else None
    return out


def failure_class(rec):
    """ok / timeout / memory / crash. A MemoryError caught by the engine is
    an 'error' record but a memory-out, and so is the numpy axis limit that
    the CVE CPT build hit at 2^64 functions before its size check
    (pair_potentials.build_cpt_pairs, fixed for the sweep)."""
    st_ = rec.get("status")
    err = str(rec.get("error") or "")
    if st_ in ("ok", "timeout", "memory"):
        return st_
    if "MemoryError" in err or "Unable to allocate" in err or \
            "maximum supported dimension for an ndarray" in err:
        return "memory"
    if "Worker process exited without result" in err:
        return "crash"
    return "error"


def load(results_dir, offline):
    rows = []
    tw = _tw_tables()
    for s, sweep in SWEEPS.items():
        for f in glob.glob(os.path.join(REPO, results_dir, s, "ev*", "*.jsonl")):
            for line in open(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                if "run" not in r:
                    continue
                base = os.path.basename(r["instance"])
                ns = r.get("nlp_stats") or {}
                solves = r.get("cjt_solves") or []
                rows.append({
                    "sweep": sweep, "benchmark": s, "instance": base,
                    "tw": tw.get((s, base)), "n": r.get("num_vars"),
                    "level": r.get("evidence_level"), "run": r["run"],
                    "offline": int(offline), "status": r.get("status"),
                    "class": failure_class(r),
                    "build_time": r.get("build_time"),
                    "enumeration_time": r.get("enumeration_time"),
                    "run_time": r.get("run_time"),
                    "total_time": r.get("total_time"),
                    "max_rss_mb": r.get("max_rss_mb"),
                    "max_rss_children_mb": r.get("max_rss_children_mb"),
                    "engine_width": r.get("induced_width"),
                    "cjt_cluster_atoms": ns.get("max_cluster_atoms"),
                    "cjt_variables": ns.get("n_variables"),
                    "cjt_constraints": ns.get("n_constraints"),
                    "cjt_nonlinear": ns.get("n_nonlinear"),
                    "cjt_endpoints": len(solves) or None,
                    "cjt_certified": (sum(bool(x.get("certified"))
                                          for x in solves) if solves else None),
                    "cjt_structural": r.get("cjt_structurally_exact"),
                    "cve_max_potential": r.get("max_potential_size"),
                    "ivbp_iterations": r.get("ivbp_iterations"),
                    "ariel_converged": r.get("ariel_converged"),
                })
    return rows


def _num(xs):
    return [x for x in xs if isinstance(x, (int, float))]


def cells(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["sweep"], r["tw"] if r["tw"] is not None else -1, r["n"],
           r["level"], r["run"], r["offline"])].append(r)
    out = []
    for key in sorted(g, key=lambda k: tuple(str(x) for x in k)):
        rs = g[key]
        ok = [r for r in rs if r["class"] == "ok"]
        row = dict(zip(("sweep", "tw", "n", "level", "run", "offline"), key))
        row["runs"] = len(rs)
        for c in ("ok", "timeout", "memory", "crash", "error"):
            row[c] = sum(r["class"] == c for r in rs)
        for f in ("total_time", "build_time", "run_time", "enumeration_time"):
            v = _num(r[f] for r in ok)
            row[f"{f}_mean"] = round(st.mean(v), 3) if v else None
            row[f"{f}_median"] = round(st.median(v), 3) if v else None
        # timeouts and memory-outs count at their recorded time, as in the
        # engine tables (an unfinished run at the hour)
        v = _num(r["total_time"] for r in rs)
        row["total_time_all_mean"] = round(st.mean(v), 3) if v else None
        v = _num(r["max_rss_mb"] for r in rs)
        row["max_rss_mb_median"] = round(st.median(v), 1) if v else None
        row["max_rss_mb_max"] = max(v) if v else None
        for f in ("engine_width", "cjt_cluster_atoms", "cjt_variables",
                  "cjt_constraints", "cjt_nonlinear", "cve_max_potential",
                  "ivbp_iterations"):
            v = _num(r[f] for r in rs)
            row[f"{f}_mean"] = round(st.mean(v), 2) if v else None
        e = sum(r["cjt_endpoints"] or 0 for r in rs)
        row["cjt_cert_share"] = (round(sum(r["cjt_certified"] or 0
                                           for r in rs) / e, 4) if e else None)
        row["cjt_full"] = (sum(1 for r in rs if r["cjt_endpoints"] and
                               r["cjt_certified"] == r["cjt_endpoints"])
                           if e else None)
        out.append(row)
    return out


def _write(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} row(s) -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--cached-dir", default="results_tw_cached")
    p.add_argument("--out-dir", default="tw_sweep_out")
    a = p.parse_args()
    rows = load(a.results_dir, False)
    if os.path.isdir(os.path.join(REPO, a.cached_dir)):
        rows += load(a.cached_dir, True)
    os.makedirs(a.out_dir, exist_ok=True)
    _write(rows, os.path.join(a.out_dir, "records.csv"))
    _write(cells(rows), os.path.join(a.out_dir, "cells.csv"))


if __name__ == "__main__":
    main()
