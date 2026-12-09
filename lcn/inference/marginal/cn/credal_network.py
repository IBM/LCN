# coding=utf-8
# Copyright 2023-present the International Business Machines.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# CredalNetwork: the imprecise Bayesian network induced by an LCN chain graph.
#
# A CredalNetwork pairs the directed graph of the chain-graph factorization
# (the symbolic factors P(child | parents)) with the *interval* local credal
# sets computed from the LCN constraints. For each symbolic factor it
# enumerates the 2^|scope| interpretations and solves the corresponding
# (fractional) optimization problems to obtain the lower/upper bound of each
# conditional probability.
#
# This class is pure data: it holds the graph and the interval factors and has
# NO pyAgrum coupling. Enumerating the extreme points of the local credal sets
# is the job of `CredalNetworkVertices` (see vertices.py).

import itertools
import warnings
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np

from lcn.core.model import LCN
from lcn.inference.marginal.cn.factorization import ChainGraphFactorization
from lcn.inference.marginal.cn.local_credal_sets import (
    LocalCredalSetSolver, direct_dag_row_intervals)
from lcn.inference.marginal.cn.row_polytopes import (
    RowPolytope, row_polytope_vertices)


def _row_key(parents: List[str], pi) -> str:
    """Key of a parent assignment over the parent ATOMS (the .cn format)."""
    return "|".join(f"{p}:{int(v)}" for p, v in zip(parents, pi))


def _compound_row_vertices(symbolic_factor: Dict,
                           solver: "LocalCredalSetSolver") -> Dict:
    """Exact local credal sets of a family whose child is a compound block.

    For every assignment pi of the parent atoms, the vertices of the exact
    projection of the local program onto the row P(child block | pi)
    (row_polytopes), the child states ordered MSB first over the block's
    atoms. Uses the linear rows of the in-scope sentences (for "linear-tight"
    the LP part of its program). Rows whose program is infeasible are left
    out (the factor entries carry the ``infeasible`` flag and the vacuous
    box); rows where the exact computation fails are left out too and keep
    the (outer) box. Returns {"rows": {key: vertices}, "inexact": [keys]}.
    """
    child = symbolic_factor["child_lst"]
    parents = symbolic_factor["parents_lst"]
    scope = symbolic_factor["scope"]
    rows_out, inexact = {}, []
    for pi in itertools.product([0, 1], repeat=len(parents)):
        literals = dict(zip(scope, [0] * len(child) + list(pi)))
        rows = solver._linear_rows_and_obj(scope, literals, parents,
                                           symbolic_factor["sentences"])
        if not solver.locally_feasible(rows):
            continue
        n, interps, constraint_rows, _, E = rows
        idx = [i for i, it in enumerate(interps)
               if all(it[p] == v for p, v in zip(parents, pi))]
        idx.sort(key=lambda i: tuple(interps[i][c] for c in child))
        A = np.asarray([r[0] for r in constraint_rows], dtype=float)
        b = np.asarray([r[1] for r in constraint_rows], dtype=float)
        verts, exact = row_polytope_vertices(RowPolytope(A, b, E, idx, n))
        key = _row_key(parents, pi)
        if exact:
            rows_out[key] = [[float(x) for x in v] for v in verts]
        else:
            inexact.append(key)
    return {"rows": rows_out, "inexact": inexact}


def _set_bounds(entry: Dict, lobo, upbo, feasible: bool) -> None:
    """Write one interpretation's bounds into its entry. An infeasible local
    program (no joint satisfies the in-scope sentences with the parent
    configuration at positive probability) gives the vacuous interval and the
    flag ``infeasible``: every member of D_LCN gives that configuration
    probability 0, so the row is unconstrained, and the outer guarantee holds.
    A missing bound of a feasible program (solver failure) is vacuous too."""
    if not feasible:
        entry["lobo"], entry["upbo"] = 0.0, 1.0
        entry["infeasible"] = True
        return
    entry["lobo"] = lobo if lobo is not None else 0.0
    entry["upbo"] = upbo if upbo is not None else 1.0


def _entry_shell(symbolic_factor: Dict, interpretation) -> Dict:
    """Build the structural (bound-less) skeleton of one interval-factor entry.

    Shared by the serial and threaded solve paths so both produce byte-identical
    factor dicts; callers fill in ``lobo``/``upbo`` afterwards.
    """
    return {
        "interpretation": interpretation,
        "scope": symbolic_factor["scope"],
        "child": symbolic_factor["child"],
        "parents": symbolic_factor["parents"],
        "parents_lst": symbolic_factor["parents_lst"],
        "child_lst": symbolic_factor["child_lst"],
        "lobo": 0.0,
        "upbo": 1.0,
    }


def _solve_family(symbolic_factor: Dict, solver: "LocalCredalSetSolver") -> Dict:
    """
    Compute the interval local credal set for one symbolic factor, serially.

    Enumerates all 2^|scope| interpretations of the family scope and solves the
    min/max problems for each with the supplied (stateless, shareable)
    :class:`LocalCredalSetSolver`, returning the interval factor dict keyed by
    interpretation index. Used by the ``n_jobs <= 1`` path; the threaded path
    dispatches the same per-interpretation solves individually across a
    :class:`~concurrent.futures.ThreadPoolExecutor` (see
    :meth:`CredalNetwork.from_lcn`).
    """
    child = symbolic_factor["child"]
    parents_lst = symbolic_factor["parents_lst"]
    scope = symbolic_factor["scope"]
    sentences = symbolic_factor["sentences"]

    factor = {}
    interpretations = list(itertools.product([0, 1], repeat=len(scope)))
    for i, interpretation in enumerate(interpretations):
        literals = dict(zip(scope, interpretation))
        # Solve both senses from one shared row build (see solve_both).
        lobo, upbo, feasible = solver.solve_both(
            scope, literals, child, parents_lst, sentences)
        entry = _entry_shell(symbolic_factor, interpretation)
        _set_bounds(entry, lobo, upbo, feasible)
        factor[i] = entry
    return factor


def _solve_families_threaded(symbolic_factors: List[Dict],
                             solver: "LocalCredalSetSolver",
                             n_jobs: int) -> List[Dict]:
    """
    Compute every family's interval local credal set concurrently on a thread
    pool, at *per-solve* granularity.

    Each family contributes ``2^|scope|`` independent tasks -- one per
    interpretation, each solving BOTH the min and max bound from a single shared
    row build (see :meth:`LocalCredalSetSolver.solve_both`). All tasks across all
    families are flattened into one task list and dispatched to a single
    ``ThreadPoolExecutor(max_workers=n_jobs)``. This load-balances across families
    -- a large family no longer serializes one worker while the others idle -- and
    keeps a bounded ``n_jobs`` concurrent solves in flight. Results are written
    back by (family, interpretation) index, so the returned list is in the
    original family order and numerically identical to the serial path.

    On the default HiGHS "linear" path each task is a cheap in-process LP, so
    threads mainly overlap the per-interpretation row build. On the ipopt/scip
    fallback path (linear-tight, solver="scip", or a declined HiGHS solve) the
    dominant cost is a solver subprocess (Pyomo NL/AMPL interface) that blocks on
    subprocess I/O and thus releases the GIL, so the threads make real progress in
    parallel. The scipy SLSQP fallback runs in-process (it is only reached on
    suspicious/failed ipopt results and is always re-verified against the real
    constraints); see the LCN_ISOLATE_SLSQP note below.
    """
    # Pre-shape the output: one dict per family, each pre-populated with the
    # structural entry skeletons so worker threads only write scalar bounds.
    factors: List[Dict] = []
    interps_per_family: List[list] = []
    for sf in symbolic_factors:
        interpretations = list(itertools.product([0, 1], repeat=len(sf["scope"])))
        interps_per_family.append(interpretations)
        factors.append({i: _entry_shell(sf, interp)
                        for i, interp in enumerate(interpretations)})

    # Flatten to individual (family_idx, interp_idx) tasks; each solves BOTH
    # senses from one shared row build (solve_both).
    tasks = []
    for fi, sf in enumerate(symbolic_factors):
        for ii, interpretation in enumerate(interps_per_family[fi]):
            literals = dict(zip(sf["scope"], interpretation))
            tasks.append((fi, ii, sf, literals))

    def _one(task):
        fi, ii, sf, literals = task
        lobo, upbo, feasible = solver.solve_both(
            sf["scope"], literals, sf["child"], sf["parents_lst"],
            sf["sentences"])
        return fi, ii, lobo, upbo, feasible

    # Threads must not fork: the SLSQP crash-isolation (run_isolated) forks via
    # multiprocessing on Linux, and forking from a worker thread of a live pool is
    # a deadlock hazard. Force it in-process for the duration of the pool. This is
    # sound: the SLSQP fallback re-verifies every optimum against the real
    # constraints and degrades to a "no result" sentinel on failure, so we lose
    # only a native-SIGABRT guard that no longer applies without a child process.
    prev_isolate = os.environ.get("LCN_ISOLATE_SLSQP")
    os.environ["LCN_ISOLATE_SLSQP"] = "0"
    try:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            for fut in as_completed(executor.submit(_one, t) for t in tasks):
                fi, ii, lobo, upbo, feasible = fut.result()
                _set_bounds(factors[fi][ii], lobo, upbo, feasible)
    finally:
        if prev_isolate is None:
            os.environ.pop("LCN_ISOLATE_SLSQP", None)
        else:
            os.environ["LCN_ISOLATE_SLSQP"] = prev_isolate

    return factors


def _build_structural_factor(symbolic_factor: Dict) -> Dict:
    """
    Build a STRUCTURE-ONLY interval factor for one symbolic factor: the same
    per-interpretation dict shape as :func:`_solve_family`, but with placeholder
    ``lobo=0.0``/``upbo=1.0`` bounds and NO solver calls.

    Used by the ``solve_families=False`` build path (scheme D5 / CredalJT), whose
    NLP is formulated from the LCN sentences and LMC equalities and never reads
    the local-credal-set intervals -- only the structural keys (child, parents,
    parents_lst, child_lst, scope, interpretation). The bounds here are junk and
    MUST NOT be consumed by any engine that reasons over the intervals.
    """
    child = symbolic_factor["child"]
    parents = symbolic_factor["parents"]
    parents_lst = symbolic_factor["parents_lst"]
    child_lst = symbolic_factor["child_lst"]
    scope = symbolic_factor["scope"]

    factor = {}
    interpretations = list(itertools.product([0, 1], repeat=len(scope)))
    for i, interpretation in enumerate(interpretations):
        factor[i] = {
            "interpretation": interpretation,
            "scope": scope,
            "child": child,
            "parents": parents,
            "parents_lst": parents_lst,
            "child_lst": child_lst,
            "lobo": 0.0,
            "upbo": 1.0,
        }
    return factor


class CredalNetwork:
    """
    An imprecise Bayesian network derived from an LCN chain graph: the directed
    graph of the chain-graph factorization together with the interval local
    credal sets P(child | parents) computed from the LCN constraints.

    Build with :meth:`from_lcn`. The resulting object exposes:
        - factors:    list of interval factors (one per family); each is a dict
                      keyed by interpretation index, with per-entry "lobo"/"upbo"
        - nodes:      list of node names in the simplified structure graph
        - node_atoms: dict node_name -> list of atoms (compound nodes split "-")
        - node_card:  dict node_name -> cardinality (2^len(atoms))
        - lcn:        the source LCN
    """

    def __init__(self, lcn: LCN, factorization: ChainGraphFactorization,
                 factors: List[Dict], nodes: List[str],
                 node_atoms: Dict[str, List[str]], node_card: Dict[str, int]):
        self.lcn = lcn
        self.factorization = factorization
        self.factors = factors
        self.nodes = nodes
        self.node_atoms = node_atoms
        self.node_card = node_card
        # Wall-clock cost of the per-family interval solves. Populated by
        # from_lcn (freshly compiled) or load_cn (read from the .cn header);
        # None when unknown.
        self.compile_time = None
        self.compilation_method = "unknown"
        # Exact vertices of the local credal sets of compound families:
        # {child node: {parent-atom key: [[vertex], ...]}} (see
        # _compound_row_vertices). Empty for networks without compound
        # children; rows missing here use the interval box.
        self.row_vertices = {}

    @classmethod
    def from_lcn(cls, lcn: LCN, method: str = "linear",
                 solver: str = "ipopt", time_limit: float = None,
                 gap_tol: float = 0.0, n_jobs: int = 1,
                 merge_budget: int = 1,
                 solve_families: bool = True,
                 verbosity: int = 1,
                 use_highs: bool = True,
                 direct_intervals: bool = True) -> "CredalNetwork":
        """
        Build a CredalNetwork from an LCN: derive the chain-graph structure,
        build the symbolic factorization and compute the interval local credal
        sets for every family.

        Args:
            lcn: LCN
                The source model.
            method: str
                Factorization method: "linear" (in-scope-sentence LP /
                fractional LP) or "linear-tight" (scheme D1: additionally
                imposes the scope-restricted Local Markov Condition equalities,
                a bilinear program).
            solver: str
                Solver backend for the per-family solves: "ipopt" (default,
                hardened local solver) or "scip" (global solver; requires the
                SCIP CLI on PATH).
            time_limit: float or None
                Per-solve wall-clock limit in seconds (passed to the solver).
            gap_tol: float
                SCIP relative optimality gap to stop at (ignored by ipopt).
            n_jobs: int
                Number of worker threads for the per-family solves. 1 (the
                default) solves serially. When > 1, the per-family
                interpretation solves are dispatched across a thread pool.
                Under the default HiGHS "linear" path each solve is a cheap
                in-process LP (GIL-bound), so threads mainly help by overlapping
                the row build; under the ipopt/scip fallback path each solve
                spends most of its time in a GIL-releasing solver subprocess, so
                threads give real parallelism -- without the K x interpreter
                memory, pickling cost, or fork-inside-worker hang of a process
                pool. The result is order-preserving and numerically identical
                to the serial path.
            merge_budget: int
                Scheme D2: maximum flattened scope of a merged super-family. 1
                (the default) performs no merging (the factors are the LCN
                families); a larger budget merges adjacent families whose
                combined scope is at most this size, so cross-family constraints
                tighten the local credal sets. See
                ``ChainGraphFactorization.build``.
            solve_families: bool
                When True (default), compute the interval local credal set of
                every family by solving the min/max problems (the expensive
                Step 3). When False, SKIP those solves: the factors carry only
                the structural keys (child, parents, scope, interpretations)
                with placeholder ``lobo=0.0``/``upbo=1.0`` bounds. Intended for
                the CredalJT (scheme D5) engine, whose junction-tree NLP is
                formulated from the LCN sentences and LMC equalities and never
                reads the intervals -- so the per-family solves are pure
                overhead there. Any engine that reasons over the intervals
                (CredalVE, IntervalBP, CDVE) MUST
                keep this True.
            verbosity: int
                Verbosity level (0 is silent).
            use_highs: bool
                When True (default) and method="linear", solver="ipopt", solve
                each per-family LP in-process with the HiGHS backend
                (scipy.optimize.linprog) instead of launching ipopt as an
                AMPL/NL subprocess. The "linear" program is an exact LP, so the
                result is numerically identical; a non-clean HiGHS result falls
                through to the hardened ipopt/SLSQP path. Set False to force the
                legacy ipopt path (A/B testing). No effect for method
                "linear-tight" or solver "scip". Not part of the .cn provenance
                key (a build detail, like n_jobs).
            direct_intervals: bool
                Extract explicit literal R1/R2 intervals without optimization
                on binary DAGs admitting a full-support witness. Repeated and
                negated row bounds are intersected. Unsupported or degenerate
                cases use the generic local program. False allows an LP check
                of the same compilation; it does not change the target sets.

        Returns:
            A CredalNetwork holding the interval factors.
        """
        assert method in ("linear", "linear-tight"), \
            f"Unknown method '{method}'. Use 'linear' or 'linear-tight'."
        assert solver in ("ipopt", "scip"), \
            f"Unknown solver '{solver}'. Use 'ipopt' or 'scip'."

        # Step 1: Ensure the LCN chain-graph structure is built
        if lcn.primal_graph is None:
            lcn.build_primal_graph()
        if lcn.structure_graph is None:
            lcn.build_structure_graph()
        if lcn.simplified_structure_graph is None:
            lcn.simplify_structure_graph()
        assert lcn.is_chain_graph(), "The LCN must be a chain graph."
        if lcn.families is None:
            lcn.process_chain_graph()

        # Step 2: Build the symbolic chain-graph factorization (optionally
        # merging adjacent families per the D2 merge_budget).
        factorization = ChainGraphFactorization(lcn)
        symbolic_factors = factorization.build(
            verbosity=verbosity, merge_budget=merge_budget)

        if verbosity > 0:
            print(f"[CredalNetwork] Chain-graph factorization produced "
                  f"{len(symbolic_factors)} symbolic factors.")

        # Step 3: Compute the interval local credal set for each family.
        # When solve_families is False (e.g. CredalJT / scheme D5), skip the
        # min/max solves entirely and build structure-only factors -- the
        # consumer formulates its NLP from the LCN sentences/LMC, not the
        # intervals, so the per-family solves would be pure overhead.
        direct_rows = None
        if not solve_families:
            if verbosity > 0:
                print("[CredalNetwork] solve_families=False: skipping per-family "
                      "interval solves (structure-only factors).")
            factors = [_build_structural_factor(sf) for sf in symbolic_factors]
        else:
            # Suppress the benign Pyomo solver warnings unless full solver
            # progress was requested (verbosity >= 2). All solves now run in this
            # interpreter (serial or threaded), so a single set here suffices.
            if verbosity < 2:
                logging.getLogger('pyomo').setLevel(logging.ERROR)

            # The "linear-tight" path reads the Local Markov Condition, which the
            # LCN computes lazily and memoizes. Force that compute now (before any
            # threading) so the workers never race on the lazy initialization.
            if method == "linear-tight":
                if lcn.primal_graph is None:
                    lcn.build_primal_graph()
                if lcn.independencies is None:
                    lcn.local_markov_condition()

            # A single stateless LocalCredalSetSolver is shared across all solves
            # (serial and threaded): it holds only the LCN + config, and each
            # .solve() builds its own Pyomo model, so there is no shared mutable
            # solver state to race on.
            lcs = LocalCredalSetSolver(
                lcn, method=method, solver=solver, time_limit=time_limit,
                gap_tol=gap_tol, verbosity=verbosity, use_highs=use_highs)
            if direct_intervals and method == "linear":
                direct_rows = direct_dag_row_intervals(lcn, symbolic_factors)
                lcs.direct_rows = direct_rows

            if n_jobs and n_jobs > 1 and len(symbolic_factors) > 1:
                factors = _solve_families_threaded(
                    symbolic_factors, lcs, n_jobs)
            else:
                factors = [_solve_family(sf, lcs) for sf in symbolic_factors]

            # Compound children: the per-state interval box is wider than the
            # local credal set; compute the exact polytope of every row.
            row_vertices, row_inexact = {}, {}
            for sf in symbolic_factors:
                if len(sf["child_lst"]) < 2:
                    continue
                res = _compound_row_vertices(sf, lcs)
                row_vertices[sf["child"]] = res["rows"]
                if res["inexact"]:
                    row_inexact[sf["child"]] = res["inexact"]
            if row_inexact:
                warnings.warn(
                    f"exact local credal sets could not be computed for "
                    f"{sum(map(len, row_inexact.values()))} compound row(s) "
                    f"{dict(row_inexact)}; their interval boxes (outer) are "
                    f"used instead.", stacklevel=2)

        # Step 4: Collect node info from the (possibly merged) symbolic factors,
        # NOT from the simplified structure graph -- under a merge_budget > 1 the
        # factor children are merged super-nodes that the structure graph does
        # not contain. With merge_budget == 1 the factor children are exactly the
        # structure-graph nodes, so this is identical to the unmerged behavior.
        node_names = [sf["child"] for sf in symbolic_factors]
        node_atoms = {}
        node_card = {}
        for name in node_names:
            atoms = name.split("-") if "-" in name else [name]
            node_atoms[name] = atoms
            node_card[name] = 2 ** len(atoms)

        cn = cls(lcn, factorization, factors, node_names,
                 node_atoms, node_card)
        cn.compilation_method = ("structure_only" if not solve_families else
                                 "direct_dag_intervals" if direct_rows is not None
                                 else "local_programs")
        if solve_families:
            cn.row_vertices = row_vertices
        bad = cn.infeasible_rows
        if bad:
            warnings.warn(
                f"{len(bad)} local program(s) are infeasible (no joint on the "
                f"family scope satisfies the in-scope sentences with the parent "
                f"configuration at positive probability), e.g. {bad[0]}. Their "
                f"rows are vacuous; the LCN is not locally feasible, so the "
                f"strong extension may be strictly larger than D_LCN.",
                stacklevel=2)
        return cn

    @property
    def infeasible_rows(self) -> List[Tuple[str, Dict[str, int]]]:
        """[(child node, {parent atom: value})] of the parent configurations
        whose local program is infeasible (flag ``infeasible`` on an entry).
        Empty iff the compiled LCN is locally feasible (paper, def:lf)."""
        out, seen = [], set()
        for factor in self.factors:
            for entry in factor.values():
                if not entry.get("infeasible"):
                    continue
                n_child = len(entry["child_lst"])
                pa = dict(zip(entry["scope"][n_child:],
                              list(entry["interpretation"])[n_child:]))
                key = (entry["child"], tuple(sorted(pa.items())))
                if key not in seen:
                    seen.add(key)
                    out.append((entry["child"], pa))
        return out

    @property
    def inexact_rows(self) -> List[Tuple[str, Dict[str, int]]]:
        """[(child node, {parent atom: value})] of the feasible rows of a
        COMPOUND child whose exact local polytope could not be computed, so
        the (outer) per-state interval box is used. Empty iff every local
        credal set is exact. Meaningful only for a network compiled with
        solve_families=True (otherwise there are no local sets at all)."""
        out, seen = [], set()
        for factor in self.factors:
            for entry in factor.values():
                n_child = len(entry["child_lst"])
                if n_child < 2 or entry.get("infeasible"):
                    continue
                parents = entry["scope"][n_child:]
                pi = list(entry["interpretation"])[n_child:]
                key = _row_key(parents, pi)
                stored = self.row_vertices.get(entry["child"], {})
                if key in stored or (entry["child"], key) in seen:
                    continue
                seen.add((entry["child"], key))
                out.append((entry["child"], dict(zip(parents, pi))))
        return out

    # ------------------------------------------------------------------
    # Serialization: the compiled credal network as a portable .cn file
    # ------------------------------------------------------------------

    # Bump when the on-disk schema changes in a backward-incompatible way.
    # Version 2: infeasible local programs are flagged and vacuous (version 1
    # could store a meaningless row for them), so version-1 caches are stale.
    # Version 3: compound families also store the exact vertices of their
    # local credal sets ("row_vertices"); version-2 files lack them.
    CN_FORMAT_VERSION = 3

    def save_cn(self, file_name: str, method: str = None,
                merge_budget: int = None, solver: str = None,
                compile_time: float = None, n_jobs: int = None) -> None:
        """
        Serialize this compiled credal network to a JSON ``.cn`` file.

        The document stores the directed structure (nodes/atoms/cardinalities)
        and the *interval* local credal sets (each factor's per-interpretation
        ``lobo``/``upbo`` bounds). It does NOT store extreme points -- those are
        derived cheaply on demand by :class:`CredalNetworkVertices`, so the
        ``.cn`` stays pyAgrum-free.

        The ``method``/``merge_budget``/``solver`` header is provenance AND the
        cache-match key: an engine reuses a ``.cn`` only when these match its
        requested build (see :meth:`cn_metadata`). ``compile_time`` records the
        wall-clock cost of the per-family interval solves (the expensive step),
        so a cache hit can report it as build time. ``n_jobs`` is informational
        only -- results are worker-count invariant, so it is NOT part of the
        cache-match key.

        Args:
            file_name: str
                Full path to the output ``.cn`` file.
            method, merge_budget, solver:
                Compilation parameters recorded in the header; the cache-match
                key.
            compile_time: float or None
                Wall-clock seconds spent on the per-family interval solves.
            n_jobs: int or None
                Worker-process count used for the solves (informational).
        """
        # itertools.product yields tuples; JSON round-trips them to lists.
        # We keep lists on disk and normalize back to tuples on load so the
        # in-memory shape stays bit-identical to a freshly built CredalNetwork.
        doc = {
            "format": "lcn-credal-network",
            "version": self.CN_FORMAT_VERSION,
            "source_lcn": getattr(self.lcn, "file_name", None),
            "method": method,
            "merge_budget": merge_budget,
            "solver": solver,
            "compile_time": compile_time,
            "compilation_method": self.compilation_method,
            "n_jobs": n_jobs,
            "nodes": self.nodes,
            "node_atoms": self.node_atoms,
            "node_card": self.node_card,
            "factors": self.factors,
            "row_vertices": self.row_vertices,
        }
        with open(file_name, "w") as f:
            json.dump(doc, f, indent=2)

    @classmethod
    def cn_metadata(cls, file_name: str) -> Dict:
        """
        Read only the header of a ``.cn`` file -- format/version and the
        compilation provenance (method/merge_budget/solver/compile_time/n_jobs)
        -- WITHOUT reconstructing the network. Cheap enough to call before every
        cached build to decide whether the file matches the requested settings.

        Returns:
            The header dict on success, or ``None`` if the file is absent,
            unreadable, not valid JSON, or not a recognized ``.cn`` of the
            current format version.
        """
        if not file_name or not os.path.exists(file_name):
            return None
        try:
            with open(file_name) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(doc, dict):
            return None
        if doc.get("format") != "lcn-credal-network":
            return None
        if doc.get("version") != cls.CN_FORMAT_VERSION:
            return None
        return {
            "format": doc.get("format"),
            "version": doc.get("version"),
            "method": doc.get("method"),
            "merge_budget": doc.get("merge_budget"),
            "solver": doc.get("solver"),
            "compile_time": doc.get("compile_time"),
            "compilation_method": doc.get("compilation_method", "unknown"),
            "n_jobs": doc.get("n_jobs"),
        }

    @classmethod
    def load_cn(cls, file_name: str, lcn: LCN) -> "CredalNetwork":
        """
        Reconstruct a CredalNetwork from a ``.cn`` file (produced by
        :meth:`save_cn`) plus its source LCN.

        The symbolic :class:`ChainGraphFactorization` is rebuilt from the LCN
        (it is cheap and purely structural); the interval factors are read from
        the file, so the expensive per-family solves are NOT repeated. The
        resulting object is bit-identical to the one that produced the file.

        Args:
            file_name: str
                Full path to the input ``.cn`` file.
            lcn: LCN
                The source LCN the file was compiled from.

        Returns:
            A CredalNetwork holding the deserialized interval factors.
        """
        with open(file_name) as f:
            doc = json.load(f)

        if doc.get("format") != "lcn-credal-network":
            raise ValueError(f"{file_name} is not an LCN credal-network file.")
        if doc.get("version") != cls.CN_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported .cn format version {doc.get('version')} "
                f"(expected {cls.CN_FORMAT_VERSION}).")

        # Rebuild the structural symbolic factorization from the LCN so the
        # engines that read cn.factorization (e.g. D4 coupling) keep working.
        if lcn.primal_graph is None:
            lcn.build_primal_graph()
        if lcn.structure_graph is None:
            lcn.build_structure_graph()
        if lcn.simplified_structure_graph is None:
            lcn.simplify_structure_graph()
        if lcn.families is None:
            lcn.process_chain_graph()
        factorization = ChainGraphFactorization(lcn)
        factorization.build(verbosity=0, merge_budget=doc.get("merge_budget") or 1)

        # JSON keys are strings and product-tuples became lists; normalize.
        factors = []
        for factor in doc["factors"]:
            entries = {}
            for k, entry in factor.items():
                entry = dict(entry)
                entry["interpretation"] = tuple(entry["interpretation"])
                entries[int(k)] = entry
            factors.append(entries)

        cn = cls(lcn, factorization, factors, doc["nodes"],
                 doc["node_atoms"],
                 {k: int(v) for k, v in doc["node_card"].items()})
        cn.compile_time = doc.get("compile_time")
        cn.compilation_method = doc.get("compilation_method", "unknown")
        cn.row_vertices = doc.get("row_vertices") or {}
        return cn


if __name__ == "__main__":

    file_name = "examples/alarm.lcn"
    lcn_model = LCN()
    lcn_model.from_lcn(file_name=file_name)
    print(lcn_model)

    cn = CredalNetwork.from_lcn(lcn_model, method="linear", verbosity=1, n_jobs=5)

    print(f"\n[CredalNetwork] nodes: {cn.nodes}")
    print("[CredalNetwork] interval factors:")
    for factor in cn.factors:
        child = factor[0]["child"]
        parents = factor[0]["parents"]
        scope = factor[0]["scope"]
        print(f"\nFactor: {child} | parents={parents}, scope={scope}")
        for i, entry in factor.items():
            interp = entry["interpretation"]
            lobo = entry["lobo"]
            upbo = entry["upbo"]
            literals = dict(zip(scope, interp))
            lit_str = ", ".join(f"{k}={v}" for k, v in literals.items())
            print(f"  {lit_str}  =>  [{abs(lobo):.4f}, {abs(upbo):.4f}]")
