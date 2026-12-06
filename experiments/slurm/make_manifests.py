"""Write the grid manifests of the ICML-revision experimental plan
(docs/research-chain-lcn/icml2027/EXPERIMENTS.md).

A manifest line is "<benchmark dir> <run> [<evidence token>]" (see
taskpool.py for the tokens). Phase 1 reruns the synthetic experiments the
paper reports; Phase 2 adds what the review asks for, plus every realistic
set. Run on the login node (no solving):

    python experiments/slurm/make_manifests.py
    python experiments/slurm/taskpool.py make experiments/slurm/phase1.txt \
        -o experiments/slurm/tasks/phase1.tasks      # etc., see EXPERIMENTS.md
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

TOPOS = ("tree", "polytree", "ktree", "dag")
FR = [f"{t}_{s}_fr" for t in TOPOS for s in ("small", "large")]
NR = ["nr_dag", "nr_tree", "nr_dag_ablation"]
DENSE = [f"{t}_{s}_fr_ar" for t in TOPOS for s in ("small", "large")]
DENSE_E3 = [f"{t}_{s}_fr_ar_e3" for t in TOPOS for s in ("small", "large")]
DENSE_SMALL = [f"{t}_small_fr_ar" for t in TOPOS]
FR_SMALL = [f"{t}_small_fr" for t in TOPOS]
SWEEPS = ["ktree_sweep_fr_ar", "dag_tw_sweep_fr_ar", "nr_tree_large_ar",
          "nr_dag_large_ar"]
CG_NONCONVEX = ["cg_nonconvex", "cg_random"]
# Realistic sets. benchmarks/junkyu (the older lcn_chain_graph export: the 9
# judicial models and 7 application chains) is superseded by the newly
# generated lcn_chain_graph sets (cg_*, chain_graph, chain_graph_tau) and is
# not run.
REAL = ["real", "chain_graph", "chain_graph_tau", "cg_lp", "cg_court",
        "prior_work"]
COMPOUND = ["compound_examples"]

# Phase 1: the runs of the current paper.
PHASE1_RUNS = ["exact_scip", "exact_ipopt", "ariel", "cjt_scip", "cjt_ipopt",
               "cve", "cve_eps_0.01", "ivbp", "cdve"]
# The full grid of the Phase 2 sets.
ALL_RUNS = ["exact_scip", "exact_ipopt", "ariel", "cjt_scip", "cjt_ipopt",
            "cve", "cve_eps_0.1", "ivbp", "cdve", "l2u", "cnmc"]
# Evidence runs: CJT with and without the CVE objective cut, the 2^n program
# (n <= 15) as a second reference, every compiled method.
EV_RUNS = ["exact_scip", "cjt_scip", "cjt_scip_cut", "cjt_ipopt", "ariel",
           "cve", "cve_eps_0.1", "ivbp", "cdve", "l2u", "cnmc"]
GLOBAL_ALT = ["exact_couenne", "cjt_couenne"]


def lines(sets, runs, ev=None):
    return [f"{d} {r}" + (f" {ev}" if ev else "") for d in sets for r in runs]


def phase1():
    return lines(FR + NR, PHASE1_RUNS)


def phase2a_dense():
    # C2a: dense realizable sets; the e3 sets with the core runs.
    out = lines(DENSE, [r for r in ALL_RUNS if r != "exact_scip"
                        and r != "exact_ipopt"])
    out += lines(DENSE_SMALL, ["exact_scip"])
    out += lines(DENSE_E3, ["cjt_scip", "ariel", "cve", "ivbp", "cdve"])
    return out


def phase2b_scale():
    # C2b: treewidth sweeps, non-realizable at scale, nonconvex chain graphs.
    runs = ["cjt_scip", "cjt_ipopt", "ariel", "cve", "cve_eps_0.1", "ivbp",
            "cdve", "l2u"]
    return lines(SWEEPS + CG_NONCONVEX, runs)


def phase2c_realistic():
    # C2c / m15: every realistic set with the full grid, a second global
    # solver, and the certified consistency check.
    out = lines(REAL, ALL_RUNS + GLOBAL_ALT)
    out += lines(REAL + CG_NONCONVEX + COMPOUND, ["consistency_scip"])
    return out


def phase2d_evidence():
    # C3a: K in {1, 3, ceil(0.1 n)} (p10 only where n > 10 occurs), the
    # family queries of the cg sets, and aligned (strong) evidence.
    small = ["tree_small_fr_ar", "polytree_small_fr_ar", "ktree_small_fr_ar",
             "dag_small_fr_ar", "tree_small_fr", "dag_small_fr"]
    large = ["tree_large_fr_ar", "dag_large_fr_ar", "nr_dag_large_ar"]
    real = ["real", "chain_graph_tau"]
    out = []
    for k in ("1", "3"):
        out += lines(small + large + real + COMPOUND, EV_RUNS, k)
    out += lines(large + real, EV_RUNS, "p10")
    out += lines(["cg_lp", "cg_nonconvex", "cg_court"], EV_RUNS, "q")
    for k in ("a10", "a30"):
        out += lines(["tree_large_fr_ar", "polytree_large_fr_ar"],
                     ["cjt_scip_cut", "cjt_ipopt", "cve", "ivbp", "cdve",
                      "ariel"], k)
    for k in ("a40", "a80"):
        out += lines(["strong_evidence"],
                     ["cjt_scip_cut", "cjt_ipopt", "cve", "ivbp", "cdve",
                      "ariel"], k)
    return out


def phase2e_compound():
    # C3: compound components (ev0; K = 1 is in 2d), both global solvers.
    return lines(COMPOUND, ALL_RUNS + GLOBAL_ALT)


def phase2g_baselines():
    # M6: pyAgrum baselines on the Phase 1 sets, the ordered-rows ablation of
    # the 2^n program, Couenne on the small sets, ARIEL iteration sweep.
    small = FR_SMALL + NR + DENSE_SMALL + ["real"]
    out = lines(FR + NR, ["l2u", "cnmc"])
    out += lines(small + COMPOUND, ["exact_scip_ord"])
    out += lines(FR_SMALL + DENSE_SMALL, GLOBAL_ALT)
    out += lines(FR + NR + DENSE_SMALL, ["ariel_it20", "ariel_it50"])
    return out


def phase2h_sweeps():
    # m14: CVE_eps and CDVE restarts.
    out = lines(FR, ["cve_eps_0.1"])          # 2a runs it on the dense sets
    out += lines(FR + DENSE_SMALL, ["cve_eps_1", "cdve_r0"])
    out += lines(DENSE_SMALL, ["cve_eps_0.01"])
    return out


# ----------------------------------------------------------------------
# Phase 3: complete the grid of the paper's problem classes (Table 3 of
# docs/research-chain-lcn/icml2027/main.tex): every R / D / NR set of every
# topology and every realistic application set, without evidence and at
# K in {1, 3, ceil(0.1 n)}, with every method and every global engine.
# Each Phase 3 manifest is "the full grid of its part MINUS every line
# already in an earlier manifest", so it holds exactly the missing runs.
# Supreme Court (cg_court) is left out until the vertex-enumeration bug on
# its compound voter node is fixed; random chain graphs, the sweeps, the
# dense-wide (e3) sets and aligned evidence are not reported in the paper.
# ----------------------------------------------------------------------

NR_NEW = ["nr_polytree", "nr_ktree", "nr_polytree_large_ar",
          "nr_ktree_large_ar"]        # lcn.benchmarks.gen_nonrealizable
NR_ALL = NR + ["nr_tree_large_ar", "nr_dag_large_ar"] + NR_NEW
APPS = ["chain_graph_tau", "cg_lp", "cg_nonconvex"]   # application domains
GRID_SETS = FR + DENSE + NR_ALL + ["real"] + APPS
SMALL_ONLY = set(FR_SMALL + DENSE_SMALL)   # n <= 10: ceil(0.1 n) = 1 = K=1
ENGINES_ALT = GLOBAL_ALT + ["exact_scip_ord"]
EV_TOKENS = ("1", "3", "p10")


def _key(line):
    """(dir, run, evidence token, output dir): lines with the same key write
    the same files."""
    toks = line.split()
    out = toks[toks.index("--output-dir") + 1] if "--output-dir" in toks \
        else "results"
    return tuple((toks + ["0"])[:3]) + (out,)


def _earlier(before="phase3"):
    """Keys of every line of the manifests of the phases before ``before``."""
    return {_key(r) for name, fn in MANIFESTS.items()
            if name < before for r in fn()}


def _missing(rows, before="phase3"):
    done = _earlier(before)
    return [r for r in rows if _key(r) not in done]


def _ev_lines(sets, runs):
    out = []
    for tok in EV_TOKENS:
        out += lines([d for d in sets if tok != "p10" or d not in SMALL_ONLY],
                     runs, tok)
    return out


def phase3a_evidence():
    # Missing evidence runs of every class (K = 1, 3, ceil(0.1 n)).
    return _missing(_ev_lines(GRID_SETS, EV_RUNS))


def phase3b_nr_new():
    # The new almost-realizable sets (polytree / k-tree bases), no evidence:
    # every method and every global engine (their evidence runs are in 3a/3d).
    return lines(NR_NEW, ALL_RUNS + ENGINES_ALT)


def phase3c_methods():
    # Method gaps without evidence on the existing sets: e.g. CVE_eps and
    # CN-MC on the NR sets, Exact (ipopt) on the dense sets, Couenne and the
    # ordered-rows program beyond the small sets.
    existing = [d for d in GRID_SETS if d not in NR_NEW]
    return _missing(lines(existing, ALL_RUNS + ENGINES_ALT))


def phase3d_engines_evidence():
    # Optional, the most expensive: the second global solver and the
    # ordered-rows program under evidence (Table 10(b)).
    return _missing(_ev_lines(GRID_SETS, ENGINES_ALT))


# ----------------------------------------------------------------------
# Phase 4: the treewidth sweep (docs/research-chain-lcn/icml2027/
# TREEWIDTH_SWEEP_PLAN.md). Sets (tools/gen_tw_sweep.py):
#   A  ktree_sweep_fr_ar (k = 1-6), ktree_sweep_k78_fr_ar (k = 7, 8)
#   B  lattice_sweep_fr_ar (r x c lattice, in-degree <= 2, tw = r = 1-8)
#   C  dag_tw_sweep_fr_ar (caps 4-6), dag_tw_sweep2_fr_ar (exact tw 4-8)
# Every method but Couenne (never certifies under evidence; decided
# 2026-12-05) and the 2^n program (n >= 20), at ev0 / ev1 / ev3. Each Phase 4
# manifest is its grid minus every earlier line (phase2b ran 8 runs on the
# two old sets at ev0, records reused).
# ----------------------------------------------------------------------

TW_SETS = ["ktree_sweep_fr_ar", "ktree_sweep_k78_fr_ar", "lattice_sweep_fr_ar",
           "dag_tw_sweep_fr_ar", "dag_tw_sweep2_fr_ar"]
TW_RUNS = ["cjt_scip", "cjt_ipopt", "cve", "cve_eps_0.1", "cve_eps_1", "ivbp",
           "cdve", "cdve_r0", "ariel", "l2u", "cnmc"]
TW_COMPILED = ["cve", "cve_eps_0.1", "cve_eps_1", "ivbp", "cdve", "cdve_r0"]
# Compiled offline (tw_compile.sh: --stages compile enumerate --n-jobs 32, no
# time limit), then the compiled methods from the .cn/.vtx cache under the
# usual hour; records in results_tw_cached/, never in solved counts or MAE.
TW_OFFLINE = ["ktree_sweep_k78_fr_ar"]
TW_CACHED_OUT = "results_tw_cached"


def phase4a_tw_ev0():
    return _missing(lines(TW_SETS, TW_RUNS), before="phase4")


def phase4b_tw_ev():
    out = []
    for tok in ("1", "3"):
        out += lines(TW_SETS, TW_RUNS, tok)
    return _missing(out, before="phase4")


def phase4c_tw_cached():
    return [f"{d} {r} 0 --use-cache --output-dir {TW_CACHED_OUT}"
            for d in TW_OFFLINE for r in TW_COMPILED]


# ----------------------------------------------------------------------
# Phase 5: the k-tree-only treewidth sweep (2026-12-06), k = 1..10 at
# n in {20, 50}. The new set ktree_sweep_k910_fr_ar (k = 9, 10;
# tools/gen_tw_sweep.py --sets ktree910) gets the seven runs of the paper's
# sweep at ev0 / ev1 / ev3; k = 1..8 already has them (Phase 2b / 4), so
# _missing() drops those lines. No L2U, CN-MC, cve_eps_0.1 or cdve_r0.
# ----------------------------------------------------------------------

KT_SETS = ["ktree_sweep_fr_ar", "ktree_sweep_k78_fr_ar",
           "ktree_sweep_k910_fr_ar"]
KT_RUNS = ["cjt_scip", "cjt_ipopt", "ivbp", "cve", "cve_eps_1", "cdve",
           "ariel"]


def phase5a_ktree_ev0():
    return _missing(lines(KT_SETS, KT_RUNS), before="phase5")


def phase5b_ktree_ev():
    out = []
    for tok in ("1", "3"):
        out += lines(KT_SETS, KT_RUNS, tok)
    return _missing(out, before="phase5")


MANIFESTS = {
    "phase1.txt": phase1,
    "phase2a_dense.txt": phase2a_dense,
    "phase2b_scale.txt": phase2b_scale,
    "phase2c_realistic.txt": phase2c_realistic,
    "phase2d_evidence.txt": phase2d_evidence,
    "phase2e_compound.txt": phase2e_compound,
    "phase2g_baselines.txt": phase2g_baselines,
    "phase2h_sweeps.txt": phase2h_sweeps,
    "phase3a_evidence.txt": phase3a_evidence,
    "phase3b_nr_new.txt": phase3b_nr_new,
    "phase3c_methods.txt": phase3c_methods,
    "phase3d_engines_evidence.txt": phase3d_engines_evidence,
    "phase4a_tw_ev0.txt": phase4a_tw_ev0,
    "phase4b_tw_ev.txt": phase4b_tw_ev,
    "phase4c_tw_cached.txt": phase4c_tw_cached,
    "phase5a_ktree_ev0.txt": phase5a_ktree_ev0,
    "phase5b_ktree_ev.txt": phase5b_ktree_ev,
}


def main():
    bench = os.path.join(HERE, "..", "..", "benchmarks")
    seen = {}
    for name, fn in MANIFESTS.items():
        for r in fn():
            key = _key(r)
            if key in seen:
                raise SystemExit(f"{r!r} is in {seen[key]} and {name}: two "
                                 "task files would share its output files")
            seen[key] = name
    for name, fn in MANIFESTS.items():
        rows = fn()
        missing = sorted({r.split()[0] for r in rows
                          if not os.path.isdir(os.path.join(bench,
                                                            r.split()[0]))})
        if missing:
            raise SystemExit(f"{name}: missing benchmark dirs {missing}")
        if len(set(rows)) != len(rows):
            raise SystemExit(f"{name}: duplicate lines")
        with open(os.path.join(HERE, name), "w") as f:
            f.writelines(r + "\n" for r in rows)
        print(f"{name:26s} {len(rows):4d} lines")


if __name__ == "__main__":
    main()
