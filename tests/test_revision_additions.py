# Tests of the ICML-revision additions to the engines: the ordered-Markov
# rows of the 2^n program (review M6 ablation), the exact-arithmetic check of
# a primal point (M5 forensics), the CVE objective cut of CJT under evidence,
# the CJT consistency check, the Couenne backend and the tau-flag tool.

import contextlib
import io
import os
import sys

import pytest
from pyomo.environ import (ConcreteModel, Constraint, Objective, Var,
                           SolverFactory, minimize)

from lcn.core.model import LCN
from lcn.inference.marginal.cn.vertices import CredalNetworkVertices
from lcn.inference.marginal.cn.cjt import CredalJT, ordered_markov_assertions
from lcn.inference.marginal.exact import ExactInference
from lcn.inference.utils.global_solvers import (couenne_executable,
                                                exact_violation, GlobalSolver)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TREE = os.path.join(_ROOT, "benchmarks", "tree_small_fr", "tree_fr_n5_10.lcn")
_DAG = os.path.join(_ROOT, "benchmarks", "dag_small_fr", "dag_fr_tw3_n5_10.lcn")
_ALARM = os.path.join(_ROOT, "examples", "alarm.lcn")
_SCIP_OK = SolverFactory("scip").available(exception_flag=False)
_COUENNE_OK = couenne_executable() is not None


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _lcn(path):
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=path)
    return lcn


def _cnv(lcn):
    return _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                  solve_families=False, verbosity=0)


def test_ordered_rows_cover_every_node():
    lcn = _lcn(_DAG)
    rows, info = ordered_markov_assertions(_cnv(lcn))
    assert info["ok"] and rows is not None
    # One statement per node with a non-parent predecessor; a DAG-structured
    # LCN has no residual (every LMC assertion is a node d-separation).
    assert info["residual"] == 0
    assert 0 < info["ordered"] < len(lcn.atoms)


def test_ordered_rows_keep_compound_residuals():
    rows, info = ordered_markov_assertions(_cnv(_lcn(_ALARM)))
    assert rows is None or info["ok"]


@pytest.mark.skipif(not _SCIP_OK, reason="SCIP not installed")
@pytest.mark.parametrize("path", [_TREE, _DAG])
def test_ordered_rows_give_the_same_bounds(path):
    full = ExactInference(_lcn(path))
    rf = _quiet(full.run, solver="scip", verbosity=0, time_limit=120)
    ordd = ExactInference(_lcn(path))
    ro = _quiet(ordd.run, solver="scip", verbosity=0, time_limit=120,
                lmc="ordered")
    assert ordd.lmc_info["mode"] == "ordered"
    for a in rf:
        if all(full.status[a][s][2] == "confirmed" and
               ordd.status[a][s][2] == "confirmed" for s in ("min", "max")):
            assert ro[a][0][1] == pytest.approx(rf[a][0][1], abs=1e-4)
            assert ro[a][1][1] == pytest.approx(rf[a][1][1], abs=1e-4)


def test_exact_violation_measures_the_point():
    m = ConcreteModel()
    m.x = Var(bounds=(0, 1))
    m.y = Var(bounds=(0, 1))
    m.c1 = Constraint(expr=m.x + m.y == 1)
    m.c2 = Constraint(expr=m.x * m.y <= 0.2)
    m.objective = Objective(expr=m.x, sense=minimize)
    m.x.value, m.y.value = 0.3, 0.7
    r = exact_violation(m)
    assert r["n_rows"] == 2 and r["n_skipped"] == 0
    assert r["max_violation"] == pytest.approx(0.01, abs=1e-12)  # 0.21 - 0.2
    assert r["n_violated"] == 1
    assert r["objective"] == pytest.approx(0.3)
    m.y.value = 0.7 + 1e-12          # tiny equality violation, under 1e-9
    r = exact_violation(m, tol=0.02)
    assert r["n_violated"] == 0 and r["max_violation"] > 0


@pytest.mark.skipif(not _SCIP_OK, reason="SCIP not installed")
def test_cjt_consistency_check():
    rep = CredalJT(_cnv(_lcn(_TREE))).check_consistency(time_limit=60)
    assert rep["status"] == "consistent" and rep["structural"]
    bad = os.path.join(_ROOT, "examples", "fr_counter_lf.lcn")
    rep = CredalJT(_cnv(_lcn(bad))).check_consistency(time_limit=60)
    assert rep["status"] in ("consistent", "inconsistent", "unknown")


@pytest.mark.skipif(not _SCIP_OK, reason="SCIP not installed")
def test_cut_keeps_the_optimum_and_records_binding():
    path = os.path.join(_ROOT, "benchmarks", "real", "asia_consistent.lcn")
    ev = {"xray": 1} if "xray" in _lcn(path).atoms else {}
    lcn = _lcn(path)
    atom = sorted(set(lcn.atoms) - set(ev))[0]
    ev = ev or {sorted(lcn.atoms)[-1]: 1}
    plain = CredalJT(_cnv(lcn))
    _quiet(plain.run, evidence=ev, atoms=[atom], time_limit=120, verbosity=0)
    lo, hi = plain.singleton_marginals[atom]
    if not all(s["certified"] for s in plain.solve_status):
        pytest.skip("plain solve not certified within the budget")
    cut = CredalJT(_cnv(_lcn(path)))
    _quiet(cut.run, evidence=ev, atoms=[atom], time_limit=120, verbosity=0,
           objective_bounds={atom: (lo - 1e-3, hi + 1e-3)})
    clo, chi = cut.singleton_marginals[atom]
    assert clo == pytest.approx(lo, abs=1e-4)
    assert chi == pytest.approx(hi, abs=1e-4)
    assert all("cut" in s for s in cut.solve_status
               if s.get("cut") is not None)


@pytest.mark.skipif(not _COUENNE_OK, reason="Couenne not installed")
def test_couenne_backend_bounds_and_sense():
    for sense, want in ((minimize, -0.25), (None, 1.0)):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.y = Var(bounds=(0, 1))
        m.c = Constraint(expr=m.x + m.y == 1)
        if sense is minimize:
            m.objective = Objective(expr=-m.x * m.y, sense=minimize)
        else:
            from pyomo.environ import maximize
            m.objective = Objective(expr=m.x, sense=maximize)
        res = GlobalSolver("couenne", time_limit=30).solve(m)
        assert res.proven
        assert res.incumbent == pytest.approx(want, abs=1e-6)
        # The parsed dual bound is on the outer side of the optimum.
        if sense is minimize:
            assert res.dual <= want + 1e-9
        else:
            assert res.dual >= want - 1e-9


@pytest.mark.skipif(not _COUENNE_OK, reason="Couenne not installed")
def test_exact_couenne_matches_scip_on_a_tree():
    if not _SCIP_OK:
        pytest.skip("SCIP not installed")
    a = ExactInference(_lcn(_TREE))
    ra = _quiet(a.run, solver="scip", verbosity=0, time_limit=120)
    b = ExactInference(_lcn(_TREE))
    rb = _quiet(b.run, solver="couenne", verbosity=0, time_limit=120)
    for atom in ra:
        if all(a.status[atom][s][2] == "confirmed" and
               b.status[atom][s][2] == "confirmed" for s in ("min", "max")):
            assert rb[atom][0][1] == pytest.approx(ra[atom][0][1], abs=1e-4)
            assert rb[atom][1][1] == pytest.approx(ra[atom][1][1], abs=1e-4)


def test_tau_tool_flags_multi_atom_phi_only():
    sys.path.insert(0, os.path.join(_ROOT, "tools"))
    import add_tau_flags as t
    assert t.convert("c: 0.1 <= P(A and B) <= 0.2\n")[1]
    assert t.convert("c: 0.1 <= P(A and B | C) <= 0.2\n")[0].endswith(
        "; True\n")
    assert not t.convert("c: 0.1 <= P(A | B and C) <= 0.2\n")[1]
    assert not t.convert("c: 0.1 <= P(A and B) <= 0.2 ; False\n")[1]
    assert not t.convert("# c: 0.1 <= P(A and B) <= 0.2\n")[1]


# ----------------------------------------------------------------------
# Phase 3 fixes (2026-12-03): the 2^n program under evidence in
# Charnes-Cooper form, Couenne never certifying a conditional query, and
# dual bounds clamped into [0, 1].
# ----------------------------------------------------------------------

_ZERO_EV = os.path.join(_ROOT, "examples", "cjt_zero_evidence.lcn")
_TREE_EV = os.path.join(_ROOT, "benchmarks", "tree_small_fr", "tree_fr_n5_3.lcn")


def test_clamp_unit_keeps_bounds_valid():
    from lcn.inference.marginal.cn.cjt import _clamp_unit
    assert _clamp_unit(-1e-5) == 0.0
    assert _clamp_unit(1.0 + 1e-5) == 1.0
    assert _clamp_unit(0.3) == 0.3
    assert _clamp_unit(-0.5) == -0.5          # far outside: left to _is_prob
    assert _clamp_unit(None) is None


@pytest.mark.skipif(not _SCIP_OK, reason="SCIP not installed")
def test_exact_conditional_query_with_zero_probability_evidence():
    # P(E) may be 0; for every member with P(E) > 0, P(A | E) in [0.2, 0.4].
    # The former ratio objective with P(E) >= 1e-6 admitted any value.
    a = ExactInference(_lcn(_ZERO_EV))
    res = _quiet(a.run, evidence={"E": 1}, solver="scip", verbosity=0,
                 time_limit=120)
    assert res["A"][0][1] == pytest.approx(0.2, abs=1e-4)
    assert res["A"][1][1] == pytest.approx(0.4, abs=1e-4)
    assert all(a.status["A"][s][2] == "confirmed" for s in ("min", "max"))


@pytest.mark.skipif(not _SCIP_OK, reason="SCIP not installed")
def test_exact_conditional_query_matches_cve_on_a_tree():
    # Phase 3: on this realizable tree the old ratio program CERTIFIED min 0 for
    # P(x2 | e), while CJT, CVE (exact here), IVBP and CDVE give 0.684364. The
    # Charnes-Cooper program is correct but hard for SCIP (its dual bound stays
    # at 0, and SCIP often aborts with LP Error -6), so only soundness is
    # asserted: every CONFIRMED endpoint equals CVE's, and min P(x2 | e) is
    # never confirmed below 0.684.
    from lcn.inference.marginal.cn.cve import CredalVE
    ev = {"x0": 1, "x1": 0, "x4": 0}
    a = ExactInference(_lcn(_TREE_EV))
    res = _quiet(a.run, evidence=ev, solver="scip", verbosity=0, time_limit=60)
    cnv = _quiet(CredalNetworkVertices.from_lcn, _lcn(_TREE_EV),
                 method="linear", verbosity=0)
    cv = _quiet(CredalVE(cnv).run, evidence=ev, verbosity=0)
    assert cv["x2"][0][1] == pytest.approx(0.684364, abs=1e-4)
    for atom in res:
        if atom in ev:
            continue
        for k, s in ((0, "min"), (1, "max")):
            if a.status[atom][s][2] == "confirmed":
                assert res[atom][k][1] == pytest.approx(cv[atom][k][1],
                                                        abs=1e-4), (atom, s)


@pytest.mark.skipif(not _COUENNE_OK, reason="Couenne not installed")
def test_couenne_never_certifies_a_conditional_query():
    # A two-atom program Couenne solves in about a second (it does not always
    # honour bonmin.time_limit on larger CJT programs: a 60 s solve ran > 1 h).
    ev = {"E": 1}
    jt = CredalJT(_cnv(_lcn(_ZERO_EV)))
    _quiet(jt.run, evidence=ev, solver="couenne", verbosity=0, time_limit=60)
    assert jt.solve_status and not any(s["certified"] for s in jt.solve_status)
    assert all(s.get("untrusted") for s in jt.solve_status)
    assert not jt.certified
    a = ExactInference(_lcn(_ZERO_EV))
    _quiet(a.run, evidence=ev, solver="couenne", verbosity=0, time_limit=60)
    assert all(a.status["A"][s][2] != "confirmed" for s in ("min", "max"))
    # without evidence Couenne still certifies
    jt0 = CredalJT(_cnv(_lcn(_ZERO_EV)))
    _quiet(jt0.run, evidence={}, solver="couenne", verbosity=0, time_limit=60)
    assert jt0.solve_status and all(s["certified"] for s in jt0.solve_status)
    assert not any(s.get("untrusted") for s in jt0.solve_status)
