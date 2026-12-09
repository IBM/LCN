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
    """Rationally evaluate residuals, with *numerical* acceptance at ``tol``.

    The historical entry point and ``exact_check`` record name are retained.
    Fractions represent the variable values and coefficients produced by Pyomo's
    polynomial representation, including any preceding floating-point rounding.
    They do not reconstruct nominal decimal inputs. Zero residual for this
    encoded model is distinct from passing tolerance, and neither validates a
    global optimum or a solver dual bound.

    ``n_rows``/``n_skipped`` retain their constraint-row meanings. Additional
    fields describe variable bounds, unset/nonfinite values, completeness, the
    tolerance and its exact representation. The zero-residual flag is computed
    from the Fraction maximum BEFORE float conversion (which may underflow).
    """
    from fractions import Fraction
    from pyomo.core import Constraint, Objective, Var
    from pyomo.repn import generate_standard_repn

    ftol = Fraction(tol)
    if ftol < 0:
        raise ValueError("residual tolerance must be finite and nonnegative")

    def rational_value(repn):
        total = Fraction(repn.constant)
        for coefficient, variable in zip(repn.linear_coefs, repn.linear_vars):
            if variable.value is None:
                return None
            total += Fraction(coefficient) * Fraction(variable.value)
        for coefficient, (x, y) in zip(repn.quadratic_coefs, repn.quadratic_vars):
            if x.value is None or y.value is None:
                return None
            total += Fraction(coefficient) * Fraction(x.value) * Fraction(y.value)
        return total

    worst = Fraction(0)
    n_bad = n_rows = n_skip = n_bounds = n_variables_checked = 0
    nonfinite_variables, unset_variables = [], []
    for con in model.component_data_objects(Constraint, active=True):
        try:
            repn = generate_standard_repn(con.body, quadratic=True)
            if repn.nonlinear_expr is not None:
                n_skip += 1
                continue
            residual_value = rational_value(repn)
            if residual_value is None:
                n_skip += 1
                continue
            violation = Fraction(0)
            if con.lower is not None:
                violation = max(violation, Fraction(value(con.lower)) - residual_value)
            if con.upper is not None:
                violation = max(violation, residual_value - Fraction(value(con.upper)))
        except (TypeError, ValueError, OverflowError):
            n_skip += 1
            continue
        n_rows += 1
        n_bad += int(violation > ftol)
        worst = max(worst, violation)

    n_bounds_skipped = 0
    for variable in model.component_data_objects(Var):
        if variable.value is None:
            unset_variables.append(variable.name)
            n_bounds_skipped += int(variable.has_lb()) + int(variable.has_ub())
            continue
        try:
            x = Fraction(variable.value)
            violation = Fraction(0)
            checked_bounds = 0
            if variable.lb is not None:
                violation = max(violation, Fraction(variable.lb) - x)
                checked_bounds += 1
            if variable.ub is not None:
                violation = max(violation, x - Fraction(variable.ub))
                checked_bounds += 1
        except (TypeError, ValueError, OverflowError):
            nonfinite_variables.append(variable.name)
            n_bounds_skipped += int(variable.has_lb()) + int(variable.has_ub())
            continue
        n_variables_checked += 1
        n_bounds += checked_bounds
        n_bad += int(violation > ftol)
        worst = max(worst, violation)

    objective = None
    for obj in model.component_data_objects(Objective, active=True):
        try:
            repn = generate_standard_repn(obj.expr, quadratic=True)
            if repn.nonlinear_expr is None:
                objective_value = rational_value(repn)
                objective = float(objective_value) if objective_value is not None else None
        except (TypeError, ValueError, OverflowError):
            objective = None
        break
    complete = not (n_skip or n_bounds_skipped or unset_variables or nonfinite_variables)
    try:
        maximum = float(worst)
    except OverflowError:
        maximum = float("inf")
    return {
        "check_schema": "rational_residual_v1",
        "coefficient_representation": "pyomo_encoded_binary_float_coefficients",
        "model_scope": "encoded polynomial model, not nominal decimal-input coefficients",
        "tolerance": float(ftol), "tolerance_exact": str(ftol),
        "max_violation": maximum, "max_violation_exact": str(worst),
        "n_violated": n_bad, "n_rows": n_rows, "n_skipped": n_skip,
        "n_bounds_checked": n_bounds, "n_bounds_skipped": n_bounds_skipped,
        "n_variables_checked": n_variables_checked,
        "n_unset_variables": len(unset_variables), "unset_variables": unset_variables,
        "n_nonfinite_variables": len(nonfinite_variables),
        "nonfinite_variables": nonfinite_variables,
        "complete": complete,
        "residual_within_tolerance": bool(worst <= ftol) if complete else None,
        "zero_residual_for_encoded_model": bool(worst == 0) if complete else None,
        "objective": objective,
    }
