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


MANIFESTS = {
    "phase1.txt": phase1,
    "phase2a_dense.txt": phase2a_dense,
    "phase2b_scale.txt": phase2b_scale,
    "phase2c_realistic.txt": phase2c_realistic,
    "phase2d_evidence.txt": phase2d_evidence,
    "phase2e_compound.txt": phase2e_compound,
    "phase2g_baselines.txt": phase2g_baselines,
    "phase2h_sweeps.txt": phase2h_sweeps,
}


def main():
    bench = os.path.join(HERE, "..", "..", "benchmarks")
    seen = {}
    for name, fn in MANIFESTS.items():
        for r in fn():
            key = tuple((r.split() + ["0"])[:3])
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
