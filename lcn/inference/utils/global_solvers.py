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

"""Global (spatial branch-and-bound) solvers behind one interface.

Two backends, both driven by Pyomo through the AMPL/NL interface:

* ``scip``    -- SCIP (``SolverFactory('scip')``, the binary on PATH). Primal
  and dual bounds come from Pyomo's SCIP plugin.
* ``couenne`` -- Couenne 0.5.8 (COIN-OR; the AMPL-distributed binary). It
  reports its bounds only in its log, as "Lower bound:" / "Upper bound:" of
  the MINIMIZATION form (a maximization is negated) and with 6 significant
  digits, so the parsed dual bound is rounded OUTWARD by ``_COUENNE_ROUND``
  (relative) to stay sound. Options use the ``bonmin.`` prefix. Couenne's
  NL name reader crashes on Pyomo's symbolic labels, so they are never used.
  The binary is ``$LCN_COUENNE`` or, by default, the one in
  ``/proj/guardian/radu/envs/couenne`` (``uv pip install --extra-index-url
  https://pypi.ampl.com ampl_module_base ampl_module_coin``), else ``couenne``
  on PATH.

``solve_global`` returns a ``GlobalResult``: termination, ``proven`` (global
optimality proven with a zero gap tolerance), ``primal`` / ``dual`` bounds in
the objective's own sense (for a min: dual <= optimum <= primal), the loaded
incumbent value, and the gap. Callers decide certification and what to report
(a sound engine reports the dual bound when not proven).
"""

import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

from pyomo.common.errors import ApplicationError
from pyomo.environ import SolverFactory, TerminationCondition, value

GLOBAL_SOLVERS = ("scip", "couenne")

_DEFAULT_COUENNE = ("/proj/guardian/radu/envs/couenne/lib/python3.12/"
                    "site-packages/ampl_module_coin/bin/couenne")
# Couenne prints its bounds with 6 significant digits.
_COUENNE_ROUND = 1e-5

# Couenne's certificates of CONDITIONAL queries (Charnes-Cooper / fixed-P(e)
# programs) are not trusted: in Phase 3 (2026-12-02) it reported "optimal" with
# its own lower bound 0.216972 for min P(x2 | e) on tree_fr_n20_9 (true minimum
# 0, attained by CDVE and certified by SCIP with an exactly checked point), and
# 10 of ~13,300 certified evidence endpoints on the realizable sets were tighter
# than the attainable value. The wrong answer depends on the solver state (two
# of three identical engine calls), so no bookkeeping change can repair it.
# CJT and the 2^n engine still report Couenne's value under evidence, but never
# as certified. Without evidence no such case was found.
COUENNE_EVIDENCE_UNTRUSTED = True

_OPTIMAL = {TerminationCondition.optimal, TerminationCondition.globallyOptimal}
NO_SOLUTION = {TerminationCondition.infeasible, TerminationCondition.unbounded,
               TerminationCondition.infeasibleOrUnbounded}


# Process-wide wall-clock deadline (time.time() seconds) of the current run.
# The experiment runner sets it so that the time limit is PER INSTANCE: every
# solve gets at most the time left before the deadline, and a solve that would
# start after it is skipped (termination "deadline", never certified).
_DEADLINE: Optional[float] = None


def set_deadline(t: Optional[float]) -> None:
    global _DEADLINE
    _DEADLINE = None if t is None else float(t)


def get_deadline() -> Optional[float]:
    return _DEADLINE


def clamp_time(limit: Optional[float]) -> Optional[float]:
    """``limit`` capped by the time left before the deadline (>= 0)."""
    if _DEADLINE is None:
        return limit
    rem = max(0.0, _DEADLINE - time.time())
    return rem if limit is None else min(float(limit), rem)


def deadline_passed(slack: float = 1.0) -> bool:
    return _DEADLINE is not None and time.time() >= _DEADLINE - slack


def couenne_executable() -> Optional[str]:
    """Path of the Couenne binary, or None if none is found."""
    for cand in (os.environ.get("LCN_COUENNE"), _DEFAULT_COUENNE):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return shutil.which("couenne")


@dataclass
class GlobalResult:
    termination: str
    proven: bool
    primal: Optional[float]
    dual: Optional[float]
    incumbent: Optional[float]
    gap: Optional[float]
    seconds: float
    no_solution: bool = False      # infeasible / unbounded
    exception: Optional[str] = None


class GlobalSolver:
    """A configured global solver. ``feastol`` (optional, SCIP only) tightens
    the feasibility tolerance (``numerics/feastol``, default 1e-6); Couenne's
    AMPL interface exposes no such keyword."""

    def __init__(self, name: str, time_limit: float = 3600.0,
                 gap_tol: float = 0.0, feastol: Optional[float] = None):
        name = str(name).lower()
        if name not in GLOBAL_SOLVERS:
            raise ValueError(f"unknown global solver {name!r}; use one of "
                             f"{GLOBAL_SOLVERS}")
        self.name = name
        self.time_limit = float(time_limit)
        self.gap_tol = float(gap_tol or 0.0)
        self.feastol = feastol
        if name == "scip":
            opt = SolverFactory('scip')
            if not opt.available(exception_flag=False):
                raise RuntimeError(
                    "SCIP solver not found. Install the SCIP CLI binary and "
                    "ensure it is on PATH (macOS: `brew install scip`).")
            opt.options['limits/time'] = self.time_limit
            opt.options['limits/gap'] = self.gap_tol
            if feastol is not None:
                opt.options['numerics/feastol'] = float(feastol)
        else:
            exe = couenne_executable()
            if exe is None:
                raise RuntimeError(
                    "Couenne not found: set LCN_COUENNE to the binary (see "
                    "lcn/inference/utils/global_solvers.py).")
            opt = SolverFactory('couenne', executable=exe)
            opt.options['bonmin.time_limit'] = self.time_limit
            opt.options['bonmin.allowable_gap'] = 0.0
            opt.options['bonmin.allowable_fraction_gap'] = self.gap_tol
            if feastol is not None:
                raise ValueError("feastol is supported for SCIP only")
        self.opt = opt

    @property
    def options(self):
        return self.opt.options

    def solve(self, model, tee: bool = False) -> GlobalResult:
        """Solve ``model`` (with its single active ``objective``)."""
        sense_max = _is_max(model)
        t0 = time.time()
        tl = clamp_time(self.time_limit)
        if _DEADLINE is not None and tl < 1.0:
            return GlobalResult("deadline", False, None, None, None, None, 0.0)
        if self.name == "scip":
            self.opt.options['limits/time'] = tl
        else:
            self.opt.options['bonmin.time_limit'] = tl
        logfile = None
        kw = dict(load_solutions=False, tee=tee)
        if self.name == "couenne":
            fd, logfile = tempfile.mkstemp(prefix="couenne_", suffix=".log")
            os.close(fd)
            kw["logfile"] = logfile
        try:
            try:
                results = self.opt.solve(model, **kw)
            except (ApplicationError, Exception) as ex:  # noqa: BLE001
                return GlobalResult("exception", False, None, None, None, None,
                                    time.time() - t0, exception=str(ex))
            secs = time.time() - t0
            tc = results.solver.termination_condition
            if tc in NO_SOLUTION:
                return GlobalResult(str(tc), False, None, None, None, None,
                                    secs, no_solution=True)
            incumbent = None
            try:
                model.solutions.load_from(results)
                v = value(model.objective, exception=False)
                incumbent = float(v) if v is not None else None
            except Exception:  # noqa: BLE001 -- no incumbent
                incumbent = None
            if self.name == "scip":
                primal = _solver_field(results, 'Primal bound')
                dual = _solver_field(results, 'Dual bound')
                gap = _read_gap(results)
            else:
                primal, dual = _couenne_bounds(logfile, sense_max)
                gap = None
                if primal is not None and dual is not None:
                    gap = abs(primal - dual)
            proven = tc in _OPTIMAL and self.gap_tol == 0.0
            if self.name == "couenne" and proven and incumbent is None:
                proven = False
            return GlobalResult(str(tc), bool(proven), primal, dual, incumbent,
                                gap, secs)
        finally:
            if logfile is not None:
                try:
                    os.remove(logfile)
                except OSError:
                    pass


def _is_max(model) -> bool:
    from pyomo.environ import maximize
    obj = getattr(model, "objective", None)
    return obj is not None and obj.sense == maximize


def _solver_field(results, key):
    try:
        v = results.solver[0][key].value
    except Exception:  # noqa: BLE001
        try:
            v = results.solver[0][key]
        except Exception:  # noqa: BLE001
            return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def _read_gap(results):
    gap = getattr(results.solver, 'gap', None)
    try:
        if gap is not None and not (isinstance(gap, float) and math.isnan(gap)):
            return float(gap)
    except (TypeError, ValueError):
        pass
    return None


_RE_LB = re.compile(r"^\s*Lower bound:\s*([-+0-9.eE]+|inf|-inf)", re.M)
_RE_UB = re.compile(r"^\s*Upper bound:\s*([-+0-9.eE]+|inf|-inf)", re.M)


def _parse_float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) or abs(v) >= 1e19 else v


def _couenne_bounds(logfile, sense_max):
    """(primal, dual) in the objective's own sense from Couenne's log, the
    dual rounded outward. None where absent."""
    try:
        with open(logfile) as f:
            text = f.read()
    except OSError:
        return None, None
    lb = _RE_LB.findall(text)
    ub = _RE_UB.findall(text)
    lo = _parse_float(lb[-1]) if lb else None     # min-form dual
    up = _parse_float(ub[-1]) if ub else None     # min-form primal
    if lo is not None:
        lo -= _COUENNE_ROUND * max(1.0, abs(lo))
    if sense_max:
        primal = -up if up is not None else None
        dual = -lo if lo is not None else None
    else:
        primal, dual = up, lo
    return primal, dual


def exact_violation(model, tol=1e-9):
    """Exact-arithmetic feasibility check of the point currently loaded in
    ``model`` (review M5 forensics). Every variable value and coefficient is
    a binary float, converted to a Fraction exactly; each active constraint of
    degree <= 2 (all CJT / 2^n rows are) is evaluated exactly, so the result
    measures how infeasible the solver's floating-point point really is,
    independent of the solver's own tolerance.

    Returns {"max_violation": float, "n_violated": #rows violated by more than
    ``tol``, "n_rows": rows checked, "n_skipped": rows of higher degree or
    with an unset variable, "objective": exact objective value (float) or
    None}."""
    from fractions import Fraction
    from pyomo.core import Constraint, Objective, Var
    from pyomo.repn import generate_standard_repn

    def _val(repn):
        v = Fraction(repn.constant)
        for c, x in zip(repn.linear_coefs, repn.linear_vars):
            if x.value is None:
                return None
            v += Fraction(c) * Fraction(x.value)
        for c, (x, y) in zip(repn.quadratic_coefs, repn.quadratic_vars):
            if x.value is None or y.value is None:
                return None
            v += Fraction(c) * Fraction(x.value) * Fraction(y.value)
        return v

    worst = Fraction(0)
    n_bad = n_rows = n_skip = 0
    ftol = Fraction(tol)
    for con in model.component_data_objects(Constraint, active=True):
        repn = generate_standard_repn(con.body, quadratic=True)
        if repn.nonlinear_expr is not None:
            n_skip += 1
            continue
        v = _val(repn)
        if v is None:
            n_skip += 1
            continue
        n_rows += 1
        viol = Fraction(0)
        lb, ub = con.lower, con.upper
        if lb is not None:
            viol = max(viol, Fraction(value(lb)) - v)
        if ub is not None:
            viol = max(viol, v - Fraction(value(ub)))
        if viol > ftol:
            n_bad += 1
        worst = max(worst, viol)
    for var in model.component_data_objects(Var):
        if var.value is None:
            continue
        x = Fraction(var.value)
        viol = Fraction(0)
        if var.lb is not None:
            viol = max(viol, Fraction(var.lb) - x)
        if var.ub is not None:
            viol = max(viol, x - Fraction(var.ub))
        worst = max(worst, viol)
        if viol > ftol:
            n_bad += 1
    obj = None
    for o in model.component_data_objects(Objective, active=True):
        repn = generate_standard_repn(o.expr, quadratic=True)
        if repn.nonlinear_expr is None:
            ov = _val(repn)
            obj = float(ov) if ov is not None else None
        break
    return {"max_violation": float(worst), "n_violated": n_bad,
            "n_rows": n_rows, "n_skipped": n_skip, "objective": obj}
