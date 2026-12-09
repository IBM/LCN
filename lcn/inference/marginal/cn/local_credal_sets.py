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

# Local credal-set solver for the chain-graph factorization.
#
# Given a symbolic factor P(child | parents) and one interpretation of its
# scope, these routines solve the (fractional) optimization problem induced
# by the LCN constraints to obtain the lower/upper bound of the corresponding
# local credal set. The solving was previously embedded in the factorization
# class; it now lives here so that `ChainGraphFactorization` stays purely
# symbolic and `CredalNetwork` calls this module to compute the intervals.
#
# Two factorization methods are supported:
#   - "linear": treat each family in isolation. With no parents this is a plain
#     LP; with parents it is a linear-fractional program P(child,parents) /
#     P(parents), solved exactly via the Charnes-Cooper transformation. Note
#     that the family already carries every LCN sentence whose atom scope lies
#     inside the family scope (process_chain_graph collects these), so "linear"
#     is the in-scope-sentence LP; what it omits are the LMC independence
#     equalities, which couple states the per-family LP cannot see.
#   - "linear-tight" (scheme D1 of docs/tighter_approximation.tex): the "linear"
#     program PLUS the Local Markov Condition bilinear equalities for every LMC
#     assertion whose full atom set is contained in the family scope. Those
#     equalities make the program nonconvex (bilinear), so it is solved on the
#     hardened ipopt path or, under solver="scip", to certified global optimality
#     (scheme D3). Families with no in-scope LMC assertion fall back to the fast
#     pure-"linear" path, so "linear-tight" == "linear" there.
#
# Two solver backends are supported:
#   - "ipopt" (default): a local NLP solver. Because the "linear-tight" program
#     (and the nonconvex corners of the "linear" fractional program) can trap a
#     local solver at a wrong/vacuous point, the ipopt path is *hardened* with
#     the same multi-restart + vacuous-bound detection + SLSQP-fallback strategy
#     as `ExactInference._robust_solve` (lcn/inference/marginal/exact.py).
#   - "scip": SCIP's spatial branch-and-bound global solver (Pyomo AMPL/NL
#     interface), which solves the fractional / bilinear programs to certified
#     global optimality. SCIP is fed the raw fractional objective directly (no
#     Charnes-Cooper needed). Requires the SCIP CLI on PATH (`brew install scip`).

import itertools
import math
import re
import warnings

import numpy as np
from scipy.optimize import linprog
from pyomo.environ import (
    ConcreteModel,
    Set, NonNegativeReals,
    Var, ConstraintList,
    Objective, minimize, maximize,
    SolverStatus,
    value,
    TerminationCondition
)

# Local
from lcn.core.model import LCN, SentenceType
from lcn.inference.marginal.exact import make_scip, _read_gap, _OPTIMAL
from lcn.inference.utils.common import (
    make_conjunction, make_ipopt,
    eval_indicator, dot,
    find_feasible_points,
    optimize_marginal_slsqp, optimize_marginal_ratio_slsqp,
    build_truth_table, lmc_constraint_groups_vec,
)

# Number of random restarts for the hardened ipopt path before giving up.
_N_RESTARTS = 4
# A solved bound this close to 0 (min) or 1 (max) is treated as suspicious
# (likely a vacuous local-solver artifact) and triggers the fallback.
_VACUOUS_TOL = 1e-6
# Constraint-residual tolerance when re-verifying a HiGHS optimum against the
# `constraint_rows`. A HiGHS solution that violates any row beyond this is
# rejected and falls through to the hardened ipopt/SLSQP path.
_HIGHS_FEAS_TOL = 1e-7


def _highs_available() -> bool:
    """True if the installed scipy exposes the HiGHS linprog backend."""
    try:
        r = linprog(
            c=[1.0], A_ub=[[1.0]], b_ub=[1.0], bounds=[(0.0, 1.0)],
            method="highs")
        return bool(r.success)
    except Exception:
        return False


# Cache the one-time capability probe (module import happens once per process).
_HIGHS_OK = _highs_available()
# Minimum denominator P(parents) for the SCIP raw-fractional objective. The
# conditional P(child | parents) is undefined when P(parents)=0, and SCIP's
# spatial branch-and-bound will otherwise drive the denominator to ~0 and report
# an unbounded ratio. Constraining P(parents) >= floor restricts the search to
# the region where the conditional is defined (cf. exact.py's den_floor).
_SCIP_DEN_FLOOR = 1e-6


def direct_dag_row_intervals(lcn, symbolic_factors):
    """Exact extraction for literal R1/R2 DAGs with a full-support witness.

    Every sentence must be a child literal, unconditioned at a root or
    conditioned on a conjunction fixing all its parents. Intersect repeated
    restrictions, including complemented literals. Each row must admit a
    probability strictly between zero and one: choosing such rows constructs
    a positive Bayesian network satisfying every sentence. Thus every parent
    configuration is attainable, and ancestors' attached constraints cannot
    further restrict a child's row. If any check fails, return None and use
    the general local program (in particular for impossible parent rows).
    """
    families = {}
    for sf in symbolic_factors:
        if len(sf["child_lst"]) != 1:
            return None
        atom = sf["child_lst"][0]
        parents = tuple(sf["parents_lst"])
        families[atom] = (parents, {
            pi: [0.0, 1.0] for pi in itertools.product((0, 1), repeat=len(parents))})

    def literal(text):
        # Deliberately narrow grammar; equivalent, more general formulas use LP.
        text = text.strip()
        while text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        match = re.fullmatch(r"(!?)\s*([A-Za-z_][A-Za-z0-9_]*)", text)
        return (match[2], not bool(match[1])) if match else None

    for sentence in lcn.sentences.values():
        head = literal(sentence.phi)
        if head is None or head[0] not in families:
            return None
        atom, positive = head
        parents, intervals = families[atom]
        if sentence.type == SentenceType.Type1:
            if parents:
                return None
            pi = ()
        else:
            # Removing parentheses is safe only after validating that every
            # remaining token is a literal and the sole connective is `and`.
            if re.search(r"!\s*\(", sentence.psi):
                return None
            terms = re.split(r"\band\b", sentence.psi.replace("(", "").replace(")", ""))
            assignment = {}
            for term in terms:
                item = literal(term)
                if item is None or (item[0] in assignment and assignment[item[0]] != int(item[1])):
                    return None
                assignment[item[0]] = int(item[1])
            if set(assignment) != set(parents):
                return None
            pi = tuple(assignment[p] for p in parents)
        lo, hi = sentence.lower_prob, sentence.upper_prob
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi <= 1):
            return None
        if not positive:
            lo, hi = 1.0 - hi, 1.0 - lo
        intervals[pi][0] = max(intervals[pi][0], lo)
        intervals[pi][1] = min(intervals[pi][1], hi)
    if any(lo > hi or hi <= 0 or lo >= 1
           for _, rows in families.values() for lo, hi in rows.values()):
        return None
    return families


def _dot_var(vec: np.ndarray, var, items):
    """Build Pyomo linear expression: vec @ var over items."""
    return sum(float(vec[i]) * var[i] for i in items)


def _init_p(model, N, rng=None):
    """Initialize the simplex variables: uniform, or a random point if rng given."""
    if rng is None:
        start = np.full(N, 1.0 / N)
    else:
        start = rng.random(N)
        start = start / start.sum()
    for i in model.ITEMS:
        model.p[i].value = float(start[i])


class LocalCredalSetSolver:
    """
    Solves the per-interpretation optimization problems that define the local
    credal sets of a chain-graph factorization. One solver instance is bound to
    an :class:`LCN`, a factorization ``method`` ("linear" or "linear-tight") and
    a ``solver`` backend ("ipopt" or "scip"); its :meth:`solve` method returns
    the min/max bound for a single factor interpretation.

    The instance holds only the LCN and small config and each :meth:`solve` call
    builds its own Pyomo model, so a single instance is safe to share (read-only)
    across the worker threads that drive the parallel per-family solving.
    """

    def __init__(self, lcn: LCN, method: str = "linear", solver: str = "ipopt",
                 time_limit: float = None, gap_tol: float = 0.0,
                 verbosity: int = 1, use_highs: bool = True):
        assert method in ("linear", "linear-tight"), \
            f"Unknown method '{method}'. Use 'linear' or 'linear-tight'."
        assert solver in ("ipopt", "scip"), \
            f"Unknown solver '{solver}'. Use 'ipopt' or 'scip'."
        self.lcn = lcn
        self.method = method
        self.solver = solver
        self.time_limit = time_limit
        self.gap_tol = gap_tol
        self.verbosity = verbosity
        self.direct_rows = None  # populated only after the global R1/R2 check
        # In-process HiGHS LP fast path for method="linear", solver="ipopt".
        # The per-family "linear" program is an exact LP (a plain LP without
        # parents, the Charnes-Cooper LP with parents), so HiGHS solves it to
        # global optimality in-process -- far cheaper than launching ipopt as
        # an AMPL/NL subprocess per solve. Auto-disabled if the installed scipy
        # lacks the HiGHS backend; a clean HiGHS optimum is trusted, anything
        # else falls through to the hardened ipopt/SLSQP path unchanged.
        self.use_highs = bool(use_highs) and _HIGHS_OK

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, scope, literals, child, parents, sentences, sense):
        """
        Solve a single factor interpretation for the configured method/solver.

        Args:
            scope: full (flattened) atom scope of the family.
            literals: dict mapping each scope atom to its 0/1 value.
            child: child node name (possibly compound "A-B").
            parents: flattened list of parent atoms.
            sentences: sentence ids attached to the family.
            sense: "min" or "max".
        """
        if self.method == "linear":
            return self._solve_linear(
                scope, literals, child, parents, sentences, sense)
        else:  # "linear-tight"
            return self._solve_linear_tight(
                scope, literals, child, parents, sentences, sense)

    def solve_both(self, scope, literals, child, parents, sentences):
        """
        Solve both the min (lower) and max (upper) bound for one factor
        interpretation, returning ``(lobo, upbo, feasible)``: the bounds (each
        a float or None) and whether the local program is feasible (see
        :meth:`locally_feasible`; an infeasible program returns
        ``(None, None, False)``).

        For ``method="linear"`` this builds the shared program pieces ONCE
        (:meth:`_linear_rows_and_obj`) and solves both senses from them -- the
        min and max programs have identical constraint rows, objective numerator
        A and denominator E, so rebuilding them per sense (as two separate
        :meth:`solve` calls do) is wasted work. With the LP itself now solved
        in-process by HiGHS, this per-interpretation row build is the dominant
        cost, so hoisting it roughly halves the total compile work.

        For ``method="linear-tight"`` the enriched model is built per sense
        anyway (the bilinear LMC equalities are not shared across senses), so
        this simply calls :meth:`solve` twice.
        """
        if self.method == "linear" and self.direct_rows is not None:
            row_parents, intervals = self.direct_rows[child]
            lo, hi = intervals[tuple(literals[p] for p in row_parents)]
            return (lo, hi, True) if literals[child] else (1.0 - hi, 1.0 - lo, True)
        rows = self._linear_rows_and_obj(scope, literals, parents, sentences)
        if not self.locally_feasible(rows):
            # No joint on the family scope satisfies the in-scope sentences
            # and gives this parent configuration positive probability (e.g.
            # two contradictory sentences on the row): every member of D_LCN
            # gives the configuration probability 0, so the row is
            # unconstrained -- report it as infeasible instead of letting a
            # local fallback solver return a meaningless value.
            return None, None, False
        if self.method == "linear":
            lo = self._solve_linear_from_rows(rows, "min")
            hi = self._solve_linear_from_rows(rows, "max")
            return lo, hi, True
        else:  # "linear-tight"
            lo = self._solve_linear_tight(
                scope, literals, child, parents, sentences, "min")
            hi = self._solve_linear_tight(
                scope, literals, child, parents, sentences, "max")
            return lo, hi, True

    def locally_feasible(self, rows) -> bool:
        """Phase-1 LP: is the local program feasible? With parents this is
        the Charnes-Cooper system  coeffs @ y - rhs * t <= 0,  E @ y = 1,
        y, t >= 0  (any feasible point has t > 0, i.e. a joint with
        P(parents = pi) > 0 satisfying the in-scope sentences); without
        parents, the in-scope sentence rows over the simplex. The
        "linear-tight" program adds constraints, so infeasibility of these
        linear rows implies its infeasibility too. Without the HiGHS backend
        the check is skipped (assumed feasible)."""
        if not _HIGHS_OK:
            warnings.warn("HiGHS is unavailable: local feasibility is not "
                          "checked (every row is assumed feasible).",
                          stacklevel=2)
            return True
        N, _, constraint_rows, _, E = rows
        A = np.asarray([r[0] for r in constraint_rows], dtype=float)
        b = np.asarray([r[1] for r in constraint_rows], dtype=float)
        try:
            if E is None:
                res = linprog(np.zeros(N), A_ub=A, b_ub=b,
                              bounds=[(0.0, 1.0)] * N, method="highs")
            else:
                A_ub = np.hstack([A, -b[:, None]])
                A_eq = np.concatenate([np.asarray(E, float), [0.0]])[None, :]
                res = linprog(np.zeros(N + 1), A_ub=A_ub,
                              b_ub=np.zeros(len(b)), A_eq=A_eq,
                              b_eq=np.array([1.0]),
                              bounds=[(0.0, None)] * (N + 1), method="highs")
        except Exception as exc:  # noqa: BLE001
            # Unknown. Treating the row as feasible keeps the solved interval
            # (which is still an outer bound when the program is feasible);
            # warn so an unchecked row is never silent.
            warnings.warn(f"local feasibility check failed ({exc!r}); "
                          f"the row is assumed feasible.", stacklevel=2)
            return True
        return res.status != 2           # 2 = infeasible

    # ------------------------------------------------------------------
    # Linear factorization (LP / Charnes-Cooper fractional LP)
    # ------------------------------------------------------------------

    def _linear_rows_and_obj(self, scope, literals, parents, sentences):
        """
        Build the shared pieces of the "linear" model for one interpretation:
        the <= constraint rows (coeffs, rhs), the objective numerator A, and
        (when there are parents) the denominator E. Returns
        (N, interpretations, constraint_rows, A, E_or_None).
        """
        items_tuples = list(itertools.product([0, 1], repeat=len(scope)))
        interpretations = [dict(zip(scope, t)) for t in items_tuples]
        N = len(interpretations)

        # Build constraint rows: each row is (coeffs, rhs) for a <= constraint
        constraint_rows = []

        # Probability simplex: sum(p) = 1 encoded as two <= rows
        constraint_rows.append((-np.ones(N), -1.0))  # -sum(p) <= -1 i.e. sum(p) >= 1
        constraint_rows.append((np.ones(N), 1.0))     # sum(p) <= 1

        for sid in sentences:
            s = self.lcn.sentences.get(sid)
            if s.type == SentenceType.Type1:  # P(phi)
                A = eval_indicator(s.phi_formula, interpretations)
                lobo = s.get_lower_bound()
                upbo = s.get_upper_bound()
                # sum(A*p) >= lobo  =>  -sum(A*p) <= -lobo
                constraint_rows.append((-A, -lobo))
                # sum(A*p) <= upbo
                constraint_rows.append((A, upbo))
            else:  # Type 2 sentence P(phi | psi)
                Aqr = eval_indicator(s.phi_and_psi_formula, interpretations)
                Ar = eval_indicator(s.psi_formula, interpretations)
                lobo = s.get_lower_bound()
                upbo = s.get_upper_bound()
                # sum((Aqr - lobo*Ar)*p) >= 0  =>  sum((lobo*Ar - Aqr)*p) <= 0
                constraint_rows.append((lobo * Ar - Aqr, 0.0))
                # sum((Aqr - upbo*Ar)*p) <= 0
                constraint_rows.append((Aqr - upbo * Ar, 0.0))

        # Objective numerator vector: indicator of the full interpretation
        Fq = make_conjunction(variables=scope, literals=literals)
        A = eval_indicator(Fq, interpretations)

        E = None
        if len(parents) > 0:
            Fe = make_conjunction(variables=parents, literals=literals)
            E = eval_indicator(Fe, interpretations)

        return N, interpretations, constraint_rows, A, E

    def _solve_linear(self, scope, literals, child, parents, sentences, sense):
        rows = self._linear_rows_and_obj(scope, literals, parents, sentences)
        return self._solve_linear_from_rows(rows, sense)

    def _solve_linear_from_rows(self, rows, sense):
        """
        Solve the "linear" bound for one sense from prebuilt rows, i.e. the tuple
        (N, interpretations, constraint_rows, A, E) returned by
        :meth:`_linear_rows_and_obj`. Split out so :meth:`solve_both` can build
        the rows once and solve both senses (the min/max programs share identical
        rows, A and E -- only the objective sense differs).

        For solver="ipopt" the in-process HiGHS LP is tried first (the program is
        an exact LP), and only a non-clean HiGHS result falls through to the
        hardened ipopt-multistart + SLSQP path.
        """
        N, interpretations, constraint_rows, A, E = rows

        if self.solver == "scip":
            return self._scip_linear(N, constraint_rows, A, E, sense)

        # ipopt path -> prefer in-process HiGHS, fall back to hardened ipopt/SLSQP
        if E is None:
            # No parents: standard LP, linear objective A @ p
            if self.use_highs:
                val, ok = self._highs_linear_lp(N, A, constraint_rows, sense)
                if self._highs_accept(val, ok, N, constraint_rows, A=A):
                    return val
            return self._robust_linear_lp(N, A, constraint_rows, sense)
        else:
            # With parents: fractional objective (A*E @ p) / (E @ p)
            AE = A * E
            if self.use_highs:
                val, ok = self._highs_fractional_lp(N, AE, E, constraint_rows, sense)
                if self._highs_accept(val, ok, N, constraint_rows, AE=AE, E=E):
                    return val
            return self._robust_fractional_lp(N, AE, E, constraint_rows, sense)

    # ------------------------------------------------------------------
    # In-process HiGHS LP fast path (solver="ipopt", method="linear")
    # ------------------------------------------------------------------

    def _highs_linear_lp(self, N, c, constraint_rows, sense):
        """
        Solve the parentless LP min/max c @ p s.t. constraint_rows, p in [0,1]
        with the in-process HiGHS backend. The two simplex rows in
        constraint_rows already encode sum(p)=1, so they are fed as inequalities
        (no separate equality). Returns (value_in_original_sense, ok).
        """
        cc = np.asarray(c, dtype=float)
        obj = -cc if sense == "max" else cc
        A_ub = np.asarray([row[0] for row in constraint_rows], dtype=float)
        b_ub = np.asarray([row[1] for row in constraint_rows], dtype=float)
        try:
            res = linprog(obj, A_ub=A_ub, b_ub=b_ub,
                          bounds=[(0.0, 1.0)] * N, method="highs")
        except Exception as ex:
            if self.verbosity > 1:
                print(f"[LocalCredalSetSolver] highs exception: {ex}")
            return None, False
        ok = bool(res.success and res.status == 0 and res.x is not None)
        if not ok:
            return None, False
        return float(cc @ res.x), True

    def _highs_fractional_lp(self, N, AE, E, constraint_rows, sense):
        """
        Solve the Charnes-Cooper transform of (AE @ p) / (E @ p) with HiGHS:
        min/max AE @ y s.t. coeffs @ y - rhs*t <= 0, E @ y == 1, y,t >= 0.
        The homogenized variable vector is z = [y_0..y_{N-1}, t] (dim N+1).
        Returns (value_in_original_sense, ok).
        """
        AE = np.asarray(AE, dtype=float)
        E = np.asarray(E, dtype=float)
        obj = np.zeros(N + 1)
        obj[:N] = -AE if sense == "max" else AE
        A_ub = np.zeros((len(constraint_rows), N + 1))
        b_ub = np.zeros(len(constraint_rows))
        for r, (coeffs, rhs) in enumerate(constraint_rows):
            A_ub[r, :N] = coeffs
            A_ub[r, N] = -float(rhs)
        A_eq = np.zeros((1, N + 1))
        A_eq[0, :N] = E
        b_eq = np.array([1.0])
        try:
            res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                          bounds=[(0.0, None)] * (N + 1), method="highs")
        except Exception as ex:
            if self.verbosity > 1:
                print(f"[LocalCredalSetSolver] highs exception: {ex}")
            return None, False
        ok = bool(res.success and res.status == 0 and res.x is not None)
        if not ok:
            return None, False
        # At the optimum E @ y == 1, so the ratio value equals AE @ y.
        return float(AE @ res.x[:N]), True

    def _highs_accept(self, value, ok, N, constraint_rows, A=None, AE=None, E=None):
        """
        Decide whether to trust a HiGHS result. Accept iff it reports a clean
        optimum (ok) and a finite value. Crucially, the 0/1-extreme
        ``_VACUOUS_TOL`` "suspicious" test is NOT applied here: that heuristic
        only detects ipopt *local-solver* artifacts, whereas HiGHS is a globally
        exact LP solver and a true optimum may legitimately sit at 0 or 1.

        The value already comes verified feasible by HiGHS; we do not re-solve.
        (A residual re-check against constraint_rows is intentionally omitted to
        keep the fast path fast -- an infeasible/limit result is reported by ok,
        which routes to the robust fallback instead.)
        """
        return bool(ok and value is not None and np.isfinite(value))

    # ------------------------------------------------------------------
    # Tight factorization (D1: in-scope sentences + scope-restricted LMC,
    # bilinear)
    # ------------------------------------------------------------------

    def _inscope_lmc_assertions(self, scope):
        """
        The LMC independence assertions (X |= Y | S) whose *entire* atom set is
        contained in ``scope``. lmc_constraint_groups_vec references every atom
        of X, Y and S through the family-scope truth table, so an assertion can
        only be encoded locally if all of its atoms are columns of that table.
        Assertions spanning families are skipped here -- that residual is what
        schemes D2/D3 close.

        The Local Markov Condition is computed lazily and memoized on the LCN (so
        repeated family solves reuse it). Under n_jobs>1 the worker threads share
        one LCN, so ``CredalNetwork.from_lcn`` forces this memoization before the
        thread pool starts (for the "linear-tight" method) to avoid a race on the
        lazy initialization; the fallback lazy compute here remains for the serial
        path.
        """
        if self.lcn.primal_graph is None:
            self.lcn.build_primal_graph()
        if self.lcn.independencies is None:
            self.lcn.local_markov_condition()
        scope_set = set(scope)
        return [a for a in self.lcn.independencies.get_assertions()
                if a.all_vars.issubset(scope_set)]

    def _build_linear_tight_model(self, scope, literals, parents, sentences,
                                  assertions, sense):
        """
        Build the nonconvex (bilinear) "linear-tight" model for one factor
        interpretation: the same simplex + in-scope sentence rows as "linear",
        PLUS the Local Markov Condition equalities of every in-scope assertion.

        The LMC rows are bit-identical to ExactInference's joint encoding
        (exact.py): for each assertion (X |= Y | S), and each group produced by
        lmc_constraint_groups_vec over the family-scope truth table, add either
        the conditional equality P(x,y,s)P(s) = P(x,s)P(y,s) or, when S is empty,
        the marginal equality P(x,y) = P(x)P(y).
        """
        items_tuples = list(itertools.product([0, 1], repeat=len(scope)))
        interpretations = [dict(zip(scope, t)) for t in items_tuples]
        N = len(interpretations)

        model = ConcreteModel()
        model.ITEMS = Set(initialize=range(N))
        model.p = Var(model.ITEMS, within=NonNegativeReals, bounds=(0.0, 1.0))
        model.constr = ConstraintList()

        # Probability simplex: sum(p) = 1
        model.constr.add(sum(model.p[i] for i in model.ITEMS) == 1.0)

        # Sentence constraints (every sentence whose scope is in the family scope
        # -- process_chain_graph already collected these into `sentences`).
        for sid in sentences:
            s = self.lcn.sentences.get(sid)
            if s.type == SentenceType.Type1:
                A = eval_indicator(s.phi_formula, interpretations)
                lobo = s.get_lower_bound()
                upbo = s.get_upper_bound()
                expr = dot(A, model, model.ITEMS)
                model.constr.add(expr >= lobo)
                model.constr.add(expr <= upbo)
            else:
                Aqr = eval_indicator(s.phi_and_psi_formula, interpretations)
                Ar = eval_indicator(s.psi_formula, interpretations)
                lobo = s.get_lower_bound()
                upbo = s.get_upper_bound()
                expr_qr = dot(Aqr, model, model.ITEMS)
                expr_r = dot(Ar, model, model.ITEMS)
                model.constr.add(expr_qr >= lobo * expr_r)
                model.constr.add(expr_qr <= upbo * expr_r)

        # Local Markov Condition equalities, restricted to the family scope.
        # The truth table / col_of use the SAME scope ordering as the
        # interpretations above, so the indicator vectors index model.p directly.
        if assertions:
            table = build_truth_table(len(scope))
            col_of = {v: i for i, v in enumerate(scope)}
            for indep in assertions:
                for group in lmc_constraint_groups_vec(indep, table, col_of):
                    if group[0] == 'conditional':
                        _, Aa, Ab, Ac, Ad = group
                        val1 = dot(Aa, model, model.ITEMS) * dot(Ab, model, model.ITEMS)
                        val2 = dot(Ac, model, model.ITEMS) * dot(Ad, model, model.ITEMS)
                        model.constr.add(val1 - val2 == 0.0)
                    else:
                        _, Aa, Ab, Ac = group
                        val1 = dot(Aa, model, model.ITEMS)
                        val2 = dot(Ab, model, model.ITEMS) * dot(Ac, model, model.ITEMS)
                        model.constr.add(val1 - val2 == 0.0)

        # Objective
        Fq = make_conjunction(variables=scope, literals=literals)
        A = eval_indicator(Fq, interpretations)

        if len(parents) == 0:
            obj_expr = dot(A, model, model.ITEMS)
        else:
            # Fractional objective via auxiliary variable:
            # obj = P(child AND parents) / P(parents). The aux variable is the
            # conditional probability, hence bounded to [0, 1] — this both is
            # correct and prevents the global solver (SCIP) from reporting an
            # unbounded ratio when P(parents) -> 0. For the global solver we also
            # floor the denominator so the conditional stays well-defined.
            Fe = make_conjunction(variables=parents, literals=literals)
            E = eval_indicator(Fe, interpretations)
            AE = A * E
            AE_expr = dot(AE, model, model.ITEMS)
            E_expr = dot(E, model, model.ITEMS)
            if self.solver == "scip":
                model.constr.add(E_expr >= _SCIP_DEN_FLOOR)
            model.obj_var = Var(within=NonNegativeReals, bounds=(0.0, 1.0))
            model.constr.add(model.obj_var * E_expr == AE_expr)
            obj_expr = model.obj_var

        model.objective = Objective(
            expr=obj_expr, sense=(minimize if sense == 'min' else maximize))
        return model, N

    def _solve_linear_tight(self, scope, literals, child, parents, sentences, sense):
        # When no LMC assertion fits inside the family scope, the enriched
        # program reduces to the pure "linear" program -- solve it on the fast
        # LP / Charnes-Cooper path (so linear-tight == linear for that family).
        assertions = self._inscope_lmc_assertions(scope)
        if not assertions:
            return self._solve_linear(
                scope, literals, child, parents, sentences, sense)

        model, N = self._build_linear_tight_model(
            scope, literals, parents, sentences, assertions, sense)
        if self.solver == "scip":
            return self._scip_extract(model, sense)
        # ipopt: multi-restart only (the bilinear LMC equalities are not
        # simplex-expressible as the SLSQP-fallback `checks`, so no SLSQP
        # fallback -- matching ExactInference's obj_vec=None ratio handling).
        return self._ipopt_multistart(model, N, sense, key=("linear-tight", sense))

    # ------------------------------------------------------------------
    # Hardened ipopt: linear LP (parentless)
    # ------------------------------------------------------------------

    def _linear_lp_model(self, N, c, constraint_rows, sense):
        """Build a standard LP model: min/max c^T p subject to constraint rows."""
        model = ConcreteModel()
        model.ITEMS = Set(initialize=range(N))
        model.p = Var(model.ITEMS, within=NonNegativeReals, bounds=(0.0, 1.0))
        model.constr = ConstraintList()
        for row_coeffs, row_rhs in constraint_rows:
            model.constr.add(dot(row_coeffs, model, model.ITEMS) <= row_rhs)
        obj_expr = dot(c, model, model.ITEMS)
        model.objective = Objective(
            expr=obj_expr, sense=(minimize if sense == 'min' else maximize))
        return model

    def _robust_linear_lp(self, N, c, constraint_rows, sense):
        """Solve the parentless LP robustly: ipopt multi-restart + SLSQP fallback."""
        model = self._linear_lp_model(N, c, constraint_rows, sense)
        best, ok = self._ipopt_multistart_raw(model, N, sense, key=("lin", sense))

        if self._is_suspicious(best, ok, sense):
            checks = self._checks_from_rows(constraint_rows)
            seeds = self._feasible_seeds(N, checks)
            if seeds:
                v, okk = optimize_marginal_slsqp(
                    N, np.asarray(c, dtype=float), checks, sense, seeds)
                best, ok = self._merge(best, ok, v, okk, sense)
        return best if ok else None

    # ------------------------------------------------------------------
    # Hardened ipopt: fractional LP (with parents)
    # ------------------------------------------------------------------

    def _fractional_lp_model(self, N, AE, E, constraint_rows, sense):
        """
        Build the Charnes-Cooper transform of (AE @ p)/(E @ p):
        min/max AE^T y s.t. row_coeffs^T y - rhs*t <= 0, E^T y == 1, y,t >= 0.
        """
        model = ConcreteModel()
        model.ITEMS = Set(initialize=range(N))
        model.y = Var(model.ITEMS, within=NonNegativeReals)
        model.t = Var(within=NonNegativeReals)
        model.constr = ConstraintList()
        for row_coeffs, row_rhs in constraint_rows:
            model.constr.add(
                _dot_var(row_coeffs, model.y, model.ITEMS) - row_rhs * model.t <= 0)
        model.constr.add(_dot_var(E, model.y, model.ITEMS) == 1)
        obj_expr = _dot_var(AE, model.y, model.ITEMS)
        model.objective = Objective(
            expr=obj_expr, sense=(minimize if sense == 'min' else maximize))
        return model

    def _robust_fractional_lp(self, N, AE, E, constraint_rows, sense):
        """
        Solve the fractional LP robustly. Primary path: ipopt on the
        Charnes-Cooper LP (an exact reformulation, so a single solve is usually
        enough). Fallback: optimize the ratio directly on the simplex p with
        SLSQP (optimize_marginal_ratio_slsqp), which the simplex-based seed
        machinery supports.
        """
        model = self._fractional_lp_model(N, AE, E, constraint_rows, sense)
        best, ok = self._ipopt_multistart_raw(
            model, N, sense, key=("frac", sense), init_var=model.y)

        if self._is_suspicious(best, ok, sense):
            checks = self._checks_from_rows(constraint_rows)
            seeds = self._feasible_seeds(N, checks)
            if seeds:
                v, okk = optimize_marginal_ratio_slsqp(
                    N, np.asarray(AE, dtype=float), np.asarray(E, dtype=float),
                    checks, sense, seeds)
                best, ok = self._merge(best, ok, v, okk, sense)
        return best if ok else None

    # ------------------------------------------------------------------
    # ipopt solve drivers
    # ------------------------------------------------------------------

    def _make_ipopt(self):
        # verbosity >= 2 shows the solver's own progress (ipopt print_level).
        opt = make_ipopt(debug=(self.verbosity >= 2), mode="exact")
        if self.time_limit is not None:
            opt.options['max_cpu_time'] = float(self.time_limit)
            opt.options['max_wall_time'] = float(self.time_limit)
        return opt

    def _ipopt_solve_once(self, model):
        """Solve once with ipopt; return (objective_value_or_None, optimal_bool)."""
        opt = self._make_ipopt()
        try:
            results = opt.solve(model, tee=(self.verbosity >= 2))
            tc = results.solver.termination_condition
            status = results.solver.status
            val = value(model.objective, exception=False)
            val = float(val) if val is not None else None
            optimal = (status == SolverStatus.ok and tc == TerminationCondition.optimal)
            return val, optimal
        except Exception as ex:
            if self.verbosity > 1:
                print(f"[LocalCredalSetSolver] ipopt exception: {ex}")
            return None, False

    def _ipopt_multistart_raw(self, model, N, sense, key, init_var=None):
        """
        Solve `model` with ipopt from a uniform start, then from a few random
        restarts if the first result is suspicious. Returns (best, ok). When
        `init_var` is given (Charnes-Cooper y), only the uniform start is seeded
        on model.p; restarts perturb the named var instead.
        """
        # Primary solve from uniform start (seed model.p if present).
        if hasattr(model, 'p'):
            _init_p(model, N)
        best, ok = self._ipopt_solve_once(model)

        if self._is_suspicious(best, ok, sense):
            for k in range(_N_RESTARTS):
                seed = abs(hash((key, k))) % (2 ** 32)
                rng = np.random.default_rng(seed)
                if hasattr(model, 'p'):
                    _init_p(model, N, rng=rng)
                elif init_var is not None:
                    for i in model.ITEMS:
                        init_var[i].value = float(rng.random())
                v, okk = self._ipopt_solve_once(model)
                best, ok = self._merge(best, ok, v, okk, sense)
                if not self._is_suspicious(best, ok, sense):
                    break
        return best, ok

    def _ipopt_multistart(self, model, N, sense, key):
        """Multi-restart ipopt returning the bound (or None)."""
        best, ok = self._ipopt_multistart_raw(model, N, sense, key)
        return best if ok else None

    # ------------------------------------------------------------------
    # SCIP solve drivers
    # ------------------------------------------------------------------

    def _scip_linear(self, N, constraint_rows, A, E, sense):
        """
        Build and globally solve the linear-method model with SCIP.

        For the parentless case this is a plain LP. For the parent case we feed
        SCIP the Charnes-Cooper transform (also a plain LP) rather than a raw
        division or a bilinear aux-variable objective: the homogenized LP encodes
        the conditional exactly and avoids the spurious feasible region that a
        denominator-floored ratio introduces when P(parents) -> 0 (where the
        ratio is unconstrained but the sentence bounds are still satisfiable).
        SCIP solves the resulting LP to global optimality.
        """
        if E is None:
            model = self._linear_lp_model(N, A, constraint_rows, sense)
        else:
            AE = A * E
            model = self._fractional_lp_model(N, AE, E, constraint_rows, sense)
        return self._scip_extract(model, sense)

    def _scip_extract(self, model, sense):
        """Solve `model` with SCIP and return the objective value (or None)."""
        solver = make_scip(
            time_limit=(self.time_limit if self.time_limit is not None else 3600.0),
            gap_tol=self.gap_tol)
        try:
            results = solver.solve(model, load_solutions=False,
                                   tee=(self.verbosity >= 2))
        except Exception as ex:
            if self.verbosity > 1:
                print(f"[LocalCredalSetSolver] scip exception: {ex}")
            return None
        gap = _read_gap(results)
        obj_val = None
        try:
            model.solutions.load_from(results)
            v = value(model.objective, exception=False)
            obj_val = float(v) if v is not None else None
        except Exception:
            obj_val = None
        if self.verbosity > 1:
            tc = results.solver.termination_condition
            confirmed = (tc in _OPTIMAL) or (gap is not None and gap <= self.gap_tol + 1e-12)
            print(f"[LocalCredalSetSolver] scip {sense}: value={obj_val}, "
                  f"gap={gap}, confirmed={confirmed}")
        return obj_val

    # ------------------------------------------------------------------
    # Robustness helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_suspicious(value_, ok, sense):
        """A solve looks suspicious if it failed or sits at a vacuous extreme."""
        if not ok or value_ is None:
            return True
        if sense == 'max' and value_ >= 1.0 - _VACUOUS_TOL:
            return True
        if sense == 'min' and value_ <= _VACUOUS_TOL:
            return True
        return False

    @staticmethod
    def _merge(best, ok, v, okk, sense):
        """Merge a new (v, okk) into the running (best, ok), keeping the extreme."""
        if not okk or v is None:
            return best, ok
        if best is None or not ok:
            return v, True
        if sense == 'max':
            return max(best, v), True
        return min(best, v), True

    @staticmethod
    def _checks_from_rows(constraint_rows):
        """
        Convert the linear <= constraint rows into the (kind, fn) `checks` form
        used by the SLSQP helpers. Each row (coeffs, rhs) is the inequality
        coeffs @ p <= rhs, i.e. the residual rhs - coeffs @ p must be >= 0.
        The simplex sum-to-one rows are dropped here because the SLSQP helpers
        add `sum(p) == 1` themselves.
        """
        checks = []
        for coeffs, rhs in constraint_rows:
            coeffs = np.asarray(coeffs, dtype=float)
            # Skip the two simplex rows (+/- ones with rhs +/-1).
            if np.all(coeffs == 1.0) and rhs == 1.0:
                continue
            if np.all(coeffs == -1.0) and rhs == -1.0:
                continue
            checks.append(("ineq", (lambda p, c=coeffs, r=rhs: float(r - c @ p))))
        return checks

    def _feasible_seeds(self, N, checks):
        """Feasible warm-start seeds for the SLSQP fallback (best-effort)."""
        try:
            return find_feasible_points(N, checks)
        except Exception as ex:
            if self.verbosity > 1:
                print(f"[LocalCredalSetSolver] seed search failed: {ex}")
            return []
