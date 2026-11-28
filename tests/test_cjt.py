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

# Unit tests for the CredalJT junction-tree exact engine (scheme D5).
#
# CredalJT builds ONE junction tree + ONE constraint NLP and computes every
# non-evidence singleton atom's exact posterior bound by swapping only the
# objective per atom. The tests run on examples/d4_biting.lcn -- small (3 atoms)
# and crafted with a cross-family sentence P(B and C) <= 0.05 so the tree and
# the constraint hosting are non-trivial yet fast to solve with SCIP.

import contextlib
import io
import os

import numpy as np
import pytest
from pyomo.environ import SolverFactory

from lcn.core.model import LCN
from lcn.inference.marginal.cn.vertices import CredalNetworkVertices
from lcn.inference.marginal.cn.cjt import CredalJT
from lcn.inference.marginal.exact import ExactInference


_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_BITING = os.path.join(_ROOT, "examples", "d4_biting.lcn")
_CHAIN = os.path.join(_ROOT, "examples", "chain.lcn")

# SCIP is required for D5 to be exact (the cluster NLP is nonconvex); skip the
# SCIP-backed assertions when the solver is not on PATH.
_SCIP_OK = SolverFactory("scip").available(exception_flag=False)
_needs_scip = pytest.mark.skipif(not _SCIP_OK, reason="SCIP solver not available")

# True exact P(atom=1) bounds for d4_biting (from ExactInference solver=global).
_EXACT = {"A": (0.4, 0.6), "B": (0.04, 0.72), "C": (0.08, 0.80)}
_TOL = 3e-3


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


@pytest.fixture(scope="module")
def cnv():
    """A structure-only credal network for d4_biting (shared across the module).

    CredalJT reads only the chain-graph structure, so this uses the realistic D5
    build path solve_families=False -- no per-family interval solves. (Parity
    with the interval-solving build is checked in TestStructureOnlyBuild.)"""
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=_BITING)
    return _quiet(CredalNetworkVertices.from_lcn, lcn,
                  method="linear", solve_families=False, verbosity=0)


@pytest.fixture(scope="module")
def chain_cnv():
    """A structure-only credal network for the 8-atom Markov chain
    examples/chain.lcn (solve_families=False -- the D5 build path)."""
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=_CHAIN)
    return _quiet(CredalNetworkVertices.from_lcn, lcn,
                  method="linear", solve_families=False, verbosity=0)


# ======================================================================
# 1. Result shape and instance attributes
# ======================================================================

class TestResultContract:

    @_needs_scip
    def test_returns_all_singleton_atoms(self, cnv):
        jt = CredalJT(cnv=cnv)
        results = _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        # Every non-evidence singleton atom is present.
        assert set(results.keys()) == {"A", "B", "C"}
        assert set(jt.singleton_marginals.keys()) == {"A", "B", "C"}

    @_needs_scip
    def test_result_arrays_are_two_state_and_valid(self, cnv):
        jt = CredalJT(cnv=cnv)
        results = _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        for atom, (lo, hi) in results.items():
            assert isinstance(lo, np.ndarray) and isinstance(hi, np.ndarray)
            assert lo.shape == (2,) and hi.shape == (2,)
            # [P(=0), P(=1)] bounds; lower <= upper, both in [0, 1].
            assert np.all(lo <= hi + 1e-9)
            assert np.all(lo >= -1e-9) and np.all(hi <= 1 + 1e-9)
            # singleton_marginals holds the P(atom=1) interval = (lo[1], hi[1]).
            slo, shi = jt.singleton_marginals[atom]
            assert slo == pytest.approx(float(lo[1]), abs=1e-9)
            assert shi == pytest.approx(float(hi[1]), abs=1e-9)

    @_needs_scip
    def test_sets_status_attributes(self, cnv):
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        # d4_biting fits one cluster of 3 atoms; exact, not degenerate.
        assert jt.d5_exact is True
        assert jt.induced_width == 3
        assert jt.degenerate is False
        # Timing stats are recorded and consistent.
        assert jt.build_time >= 0.0
        assert jt.elimination_time >= 0.0
        assert jt.total_time == pytest.approx(
            jt.build_time + jt.elimination_time, abs=1e-9)

    @_needs_scip
    def test_records_nlp_stats(self, cnv):
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        st = jt.nlp_stats
        assert st is not None
        assert st["n_atoms_total"] == 3  # d4_biting has 3 atoms A, B, C

        # Structural invariants (topology-independent):
        # one simplex row per cluster; total variables = sum of cluster sizes;
        # the category counts partition the total; nonlinear rows are a subset.
        assert st["n_simplex"] == st["n_clusters"] >= 1
        assert st["n_edges"] == st["n_clusters"] - 1  # a (connected) tree
        assert st["n_variables"] >= 2 * st["n_clusters"]  # each cluster >= 1 atom
        assert st["max_cluster_atoms"] >= 1
        assert st["n_constraints"] == (
            st["n_simplex"] + st["n_separator"]
            + st["n_sentence"] + st["n_lmc"])
        assert 0 <= st["n_nonlinear"] <= st["n_constraints"]
        # Sentence rows come in pairs (>= lo, <= hi).
        assert st["n_sentence"] % 2 == 0
        # d4_biting: the cross-family sentence P(B and C) <= 0.05 forces a
        # 3-atom host cluster, so at least one cluster carries all 3 atoms.
        assert st["max_cluster_atoms"] == 3


# ======================================================================
# 2. Exactness vs the certified-global oracle
# ======================================================================

class TestExactness:

    @_needs_scip
    def test_unconditional_matches_exact_inference(self, cnv):
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        for atom, (elo, ehi) in _EXACT.items():
            lo, hi = jt.singleton_marginals[atom]
            assert lo == pytest.approx(elo, abs=_TOL), f"P({atom}=1) lower"
            assert hi == pytest.approx(ehi, abs=_TOL), f"P({atom}=1) upper"

    @_needs_scip
    def test_matches_exact_inference_global_recomputed(self, cnv):
        # Cross-check against a freshly run ExactInference (global) so the test
        # does not rely only on the hard-coded _EXACT constants.
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=_BITING)
        ei = ExactInference(lcn)
        for atom in ("A", "B", "C"):
            elo, ehi = _quiet(ei.run_query, atom, evidence={},
                              solver="scip", verbosity=0, time_limit=60)
            lo, hi = jt.singleton_marginals[atom]
            assert lo == pytest.approx(elo, abs=_TOL)
            assert hi == pytest.approx(ehi, abs=_TOL)

    @_needs_scip
    def test_conditional_query_skips_evidence_atom(self, cnv):
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={"C": 1}, solver="scip", verbosity=0)
        # The observed atom C is not among the computed marginals.
        assert "C" not in jt.singleton_marginals
        assert set(jt.singleton_marginals.keys()) == {"A", "B"}
        # Conditional bounds are valid probabilities, and contained in the
        # exact conditional bound (D5 is exact, so equal within tol). Compare to
        # ExactInference for P(B | C=1).
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=_BITING)
        ei = ExactInference(lcn)
        elo, ehi = _quiet(ei.run_query, "B", evidence={"C": 1},
                          solver="scip", verbosity=0, time_limit=60)
        lo, hi = jt.singleton_marginals["B"]
        assert lo == pytest.approx(elo, abs=_TOL)
        assert hi == pytest.approx(ehi, abs=_TOL)


# ======================================================================
# 3. Solver backends and degenerate detection
# ======================================================================

class TestBackendsAndDegenerate:

    def test_ipopt_backend_runs(self, cnv):
        # ipopt is a local solver: it must run and return valid intervals
        # (not necessarily the certified-global bound), with no exceptions.
        jt = CredalJT(cnv=cnv)
        results = _quiet(jt.run, evidence={}, solver="ipopt", verbosity=0)
        assert set(results.keys()) == {"A", "B", "C"}
        for lo, hi in jt.singleton_marginals.values():
            assert 0.0 - 1e-9 <= lo <= hi + 1e-9 <= 1.0 + 1e-9

    @_needs_scip
    def test_degenerate_flag_on_all_vacuous(self, tmp_path):
        # An LCN whose atoms are entirely unconstrained -> every marginal [0,1]
        # -> degenerate.
        path = tmp_path / "vacuous.lcn"
        path.write_text(
            "A1: 0.0 <= P(A) <= 1.0\n"
            "B1: 0.0 <= P(B) <= 1.0\n"
            "C1: 0.0 <= P(C) <= 1.0\n")
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=str(path))
        vac_cnv = _quiet(CredalNetworkVertices.from_lcn, lcn,
                         method="linear", verbosity=0)
        jt = CredalJT(cnv=vac_cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        assert jt.degenerate is True
        for lo, hi in jt.singleton_marginals.values():
            assert lo == pytest.approx(0.0, abs=1e-6)
            assert hi == pytest.approx(1.0, abs=1e-6)


# ======================================================================
# 4. Build-once invariant (one junction tree for all marginals)
# ======================================================================

class TestBuildOnce:

    @_needs_scip
    def test_builds_constraint_model_once(self, cnv, monkeypatch):
        # The whole point of CredalJT: the constraint NLP is built ONCE, not
        # once per atom. Count calls to _build_constraint_model during a run.
        import lcn.inference.marginal.cn.cjt as J
        calls = {"n": 0}
        orig = J._build_constraint_model

        def counting(*a, **k):
            calls["n"] += 1
            return orig(*a, **k)

        monkeypatch.setattr(J, "_build_constraint_model", counting)
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        assert calls["n"] == 1, \
            f"constraint model built {calls['n']} times, expected 1"


# ======================================================================
# 4b. Structure-only build (solve_families=False): parity + no solves
# ======================================================================

class TestStructureOnlyBuild:

    def test_no_family_solves_when_structure_only(self):
        # solve_families=False must skip the per-family interval solves entirely:
        # _solve_family is never called during the credal-network build.
        import lcn.inference.marginal.cn.credal_network as CN
        calls = {"n": 0}
        orig = CN._solve_family

        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=_BITING)

        def counting(*a, **k):
            calls["n"] += 1
            return orig(*a, **k)

        import unittest.mock as mock
        with mock.patch.object(CN, "_solve_family", counting):
            _quiet(CredalNetworkVertices.from_lcn, lcn,
                   method="linear", solve_families=False, verbosity=0)
        assert calls["n"] == 0, \
            f"_solve_family called {calls['n']} times with solve_families=False"

    def test_structure_only_forces_no_vertices(self):
        # With placeholder bounds there is nothing to enumerate, so
        # solve_families=False must coerce enumerate_vertices off.
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=_BITING)
        cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                     solve_families=False, enumerate_vertices=True, verbosity=0)
        assert cnv.extreme_points is None
        assert cnv.credal_net is None

    @_needs_scip
    def test_marginals_match_interval_solving_build(self):
        # The whole point: CredalJT marginals are identical whether or not the
        # per-family bounds were solved -- the skipped intervals feed no D5 row.
        lcn1 = LCN()
        _quiet(lcn1.from_lcn, file_name=_BITING)
        cnv_solved = _quiet(CredalNetworkVertices.from_lcn, lcn1,
                            method="linear", solve_families=True, verbosity=0)
        r_solved = _quiet(CredalJT(cnv=cnv_solved).run,
                          evidence={}, solver="scip", verbosity=0)

        lcn2 = LCN()
        _quiet(lcn2.from_lcn, file_name=_BITING)
        cnv_struct = _quiet(CredalNetworkVertices.from_lcn, lcn2,
                            method="linear", solve_families=False, verbosity=0)
        r_struct = _quiet(CredalJT(cnv=cnv_struct).run,
                          evidence={}, solver="scip", verbosity=0)

        assert set(r_solved) == set(r_struct)
        for atom in r_solved:
            for k in (0, 1):  # (lo, hi) arrays
                assert np.allclose(r_solved[atom][k], r_struct[atom][k],
                                   atol=1e-6), f"mismatch on {atom}"


# ======================================================================
# 5. Treewidth advantage on a Markov chain
# ======================================================================

class TestTreewidth:

    def test_chain_collapses_to_treewidth(self, chain_cnv):
        # On the 8-atom Markov chain, CredalJT must build n-1=7 clusters of two
        # atoms each (treewidth 1) -- NOT a single 2^8 joint. The LMC assertions
        # are RIP-implied by the separators, so none are imposed.
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, sbh, lbh, _, over, fb = _build_jt_and_hosts(
            chain_cnv, None, {}, 16)
        assert not over and not fb
        assert jt.max_cluster_size() == 2, \
            f"max cluster {jt.max_cluster_size()} atoms; chain treewidth is 1"
        assert len(jt.cluster_ids) == 8  # 7 two-atom clusters + the {x7} leaf
        # every cluster has at most two atoms
        assert all(len(jt.atoms[c]) <= 2 for c in jt.cluster_ids)
        # all LMC assertions RIP-implied -> none imposed
        assert sum(len(v) for v in lbh.values()) == 0

    def test_rip_implied_predicate(self, chain_cnv):
        # The Markov-chain LMC (x_{i+1} perp earlier | x_i) is RIP-implied;
        # a fabricated non-separator conditioning is not.
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_ = _build_jt_and_hosts(chain_cnv, None, {}, 16)
        assert jt._rip_implied(["x2"], ["x0"], ["x1"]) is True
        # x0 and x2 are NOT independent given x4 (x4 is not on the x0-x2 path)
        assert jt._rip_implied(["x0"], ["x2"], ["x4"]) is False

    @_needs_scip
    def test_chain_matches_exact(self, chain_cnv):
        jt = CredalJT(chain_cnv)
        _quiet(jt.run, evidence={}, solver="scip", verbosity=0)
        assert jt.induced_width == 2
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=_CHAIN)
        ei = ExactInference(lcn)
        for atom in ("x0", "x2", "x4", "x7"):
            elo, ehi = _quiet(ei.run_query, atom, evidence={},
                              solver="ipopt", verbosity=0)
            lo, hi = jt.singleton_marginals[atom]
            assert lo == pytest.approx(elo, abs=_TOL), f"{atom} lower"
            assert hi == pytest.approx(ehi, abs=_TOL), f"{atom} upper"


# ======================================================================
# 6. LMC triage: G*-separation, exact reduction, certification
# ======================================================================

_DROPPED = os.path.join(_ROOT, "examples", "cjt_dropped_lmc.lcn")


def _structure_cnv(path):
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=path)
    return _quiet(CredalNetworkVertices.from_lcn, lcn,
                  method="linear", solve_families=False, verbosity=0)


@pytest.fixture(scope="module")
def dropped_cnv():
    return _structure_cnv(_DROPPED)


class TestLMCTriage:

    def test_separation_uses_conditioning_set_not_a_larger_separator(
            self, chain_cnv):
        # In the chain x0 - x1 - x2 - ..., the separator {x1} splits x0 from x2,
        # so x0 _||_ x2 | x1 is entailed; but x0 _||_ x2 | {} is NOT (the
        # former test accepted any separator CONTAINING Z, here Z = {}).
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_ = _build_jt_and_hosts(chain_cnv, None, {}, 16)
        assert jt.separates(["x0"], ["x2"], ["x1"])
        assert not jt.separates(["x0"], ["x2"], [])
        assert not jt._rip_implied(["x0"], ["x2"], [])

    def test_reduction_keeps_only_the_connected_part(self, dropped_cnv):
        # x2 _||_ {x0, x1, x4}: x0, x1 lie in a different component of G*,
        # so the assertion is equivalent to x2 _||_ x4.
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_ = _build_jt_and_hosts(dropped_cnv, None, {}, 16)
        assert jt.reduce_assertion(["x2"], ["x0", "x1", "x4"], []) == ["x4"]

    def test_h3_holds_and_reduced_assertion_is_hosted(self, dropped_cnv):
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, _sbh, lbh, _qc, over, fb = _build_jt_and_hosts(
            dropped_cnv, None, {}, 16)
        assert not over and not fb
        assert jt.h3["holds"] and jt.h3["relaxed"] == 0
        imposed = [a for v in lbh.values() for a in v]
        pairs = {(frozenset(a.event1), frozenset(a.event2), frozenset(a.event3))
                 for a in imposed}
        assert (frozenset({"x2"}), frozenset({"x4"}), frozenset()) in pairs \
            or (frozenset({"x4"}), frozenset({"x2"}), frozenset()) in pairs
        # symmetric duplicate is not imposed twice
        assert len(imposed) == 1

    @_needs_scip
    def test_dropped_lmc_regression_matches_hand_value(self, dropped_cnv):
        # Single-atom query on the min-fill tree (cheap): the reduced assertion
        # x2 _||_ x4 must be imposed, giving the exact lower bound of P(x3).
        from lcn.inference.marginal.cn import cjt as jn
        jt, sbh, lbh, qc, over, fb = jn._build_jt_and_hosts(
            dropped_cnv, "x3", {}, 16)
        assert jt.h3["holds"] and not over and not fb
        model, obj, csize = jn._build_model(jt, dropped_cnv, "x3", {}, sbh,
                                            lbh, qc, "scip")
        st = []
        lo = jn._solve_sense(model, jt, obj, csize, "min", "scip", 60, 0.0, 0,
                             status_out=st)
        # exact: 0.673737 * 0.349412 * 0.096543 (was 0.0022 with the dropped LMC)
        assert lo == pytest.approx(0.673737 * 0.349412 * 0.096543, abs=1e-4)

    def test_ordered_tree_is_exact_by_construction(self, dropped_cnv):
        # The query-independent build picks an exact tree (ordered-Markov or
        # min-fill+reduction) with H3 holding and no widening.
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_rest, over, fb = _build_jt_and_hosts(dropped_cnv, None, {}, 16)
        assert not over and not fb
        assert jt.h3["holds"] and jt.h3["widened"] == 0
        assert jt.max_cluster_size() == 3

    def test_uncertified_scip_endpoint_reports_dual_bound(self, monkeypatch):
        # A time-limited SCIP solve must report its DUAL bound (sound), never the
        # incumbent of an unfinished minimization.
        from pyomo.environ import (ConcreteModel, Var, ConstraintList,
                                   TerminationCondition)
        from lcn.inference.marginal.cn import cjt as jn

        class _Res:
            class solver:
                termination_condition = TerminationCondition.maxTimeLimit
            def __init__(self):
                self.solver = type("S", (), {
                    "termination_condition": TerminationCondition.maxTimeLimit,
                    "gap": 5.0,
                    "__getitem__": lambda s, i: {"Primal bound": 0.30,
                                                 "Dual bound": 0.20},
                })()

        class _Opt:
            options = {}

            def available(self, exception_flag=False):
                return True

            def solve(self, model, **kw):
                return _Res()

        from lcn.inference.utils import global_solvers as gs
        monkeypatch.setattr(gs, "SolverFactory", lambda *a, **kw: _Opt())
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.c = ConstraintList()
        st = []
        v = jn._solve_sense(m, None, m.x, None, "min", "scip", 1, 0.0, 0,
                            status_out=st)
        assert v == pytest.approx(0.20)   # dual, not the 0.30 incumbent
        assert st[0]["certified"] is False


def test_nonlinear_count_is_lmc_rows_only():
    # Cleared Type-2 sentence rows are linear; only LMC rows are bilinear. On
    # examples/alarm.lcn the sole imposed assertion (B _||_ E) gives 2 rows, and
    # the 10 sentence rows (two Type-2 sentences among them) are all linear.
    from lcn.inference.marginal.cn.cjt import (
        _build_jt_and_hosts, _build_constraint_model, _model_stats)
    cnv = _structure_cnv(os.path.join(_ROOT, "examples", "alarm.lcn"))
    jt, sbh, lbh, _qc, over, fb = _build_jt_and_hosts(cnv, None, {}, 16)
    assert not over and not fb
    _m, cs = _quiet(_build_constraint_model, jt, cnv, sbh, lbh)
    st = _model_stats(jt, cs, sbh, lbh, cnv)
    assert st["n_sentence"] == 10
    assert st["n_lmc"] == 2
    assert st["n_nonlinear"] == st["n_lmc"] == 2
    assert (st["n_variables"], st["n_constraints"]) == (22, 24)


# ======================================================================
# 7. Conditional queries (Charnes-Cooper form) and the H4 augmented route
# ======================================================================

_ZERO_EV = os.path.join(_ROOT, "examples", "cjt_zero_evidence.lcn")


class TestConditional:

    def test_charnes_cooper_model_shape(self):
        # With evidence the simplex rows carry the scale r and one evidence
        # normalization row is added; Type-1 bounds scale with r.
        from lcn.inference.marginal.cn import cjt as jn
        cnv = _structure_cnv(_ZERO_EV)
        jt, sbh, lbh, *_ = jn._build_jt_and_hosts(cnv, None, {"E": 1}, 16)
        m0, _ = _quiet(jn._build_constraint_model, jt, cnv, sbh, lbh)
        m1, _ = _quiet(jn._build_constraint_model, jt, cnv, sbh, lbh,
                       evidence={"E": 1})
        assert not hasattr(m0, "r") and hasattr(m1, "r")
        assert m1.ev_cluster is not None
        assert len(m1.constr) == len(m0.constr) + 1

    @_needs_scip
    @pytest.mark.parametrize("solver", ["scip", "ipopt"])
    def test_zero_probability_evidence_is_exact(self, solver):
        jt = CredalJT(_structure_cnv(_ZERO_EV))
        _quiet(jt.run, evidence={"E": 1}, solver=solver, time_limit=60,
               verbosity=0)
        lo, hi = jt.singleton_marginals["A"]
        assert lo == pytest.approx(0.2, abs=1e-4)
        assert hi == pytest.approx(0.4, abs=1e-4)

    @_needs_scip
    def test_posterior_needs_upward_reasoning(self, tmp_path):
        # A -> B, P(A)=.5, P(B|A)=.9, P(B|!A)=.1: P(A | B=1) = 0.9 exactly.
        f = tmp_path / "ab.lcn"
        f.write_text("s1: 0.5 <= P(A) <= 0.5\n"
                     "s2: 0.9 <= P(B | A) <= 0.9\n"
                     "s3: 0.1 <= P(B | !A) <= 0.1\n")
        jt = CredalJT(_structure_cnv(str(f)))
        _quiet(jt.run, evidence={"B": 1}, solver="scip", time_limit=60,
               verbosity=0)
        lo, hi = jt.singleton_marginals["A"]
        assert lo == pytest.approx(0.9, abs=1e-4)
        assert hi == pytest.approx(0.9, abs=1e-4)
        assert jt.certified

    @_needs_scip
    def test_query_far_from_evidence_uses_augmented_tree(self):
        # alarm: B and the evidence C share no cluster of the shared tree, so
        # B is answered on a tree augmented by {B, C} rather than by the direct
        # local fallback. Given C = 1 every atom is vacuous (s4 constrains C only
        # through A, and only via agreement of C and D), which the augmented
        # tree certifies; the A query is answered on the shared tree.
        jt = CredalJT(_structure_cnv(os.path.join(_ROOT, "examples",
                                                  "alarm.lcn")))
        _quiet(jt.run, evidence={"C": 1}, solver="scip", time_limit=60,
               verbosity=0)
        assert jt.atom_status["B"]["route"] == "augmented"
        assert jt.atom_status["A"]["route"] == "cluster"
        for atom in ("A", "B", "D", "E"):
            lo, hi = jt.singleton_marginals[atom]
            assert lo == pytest.approx(0.0, abs=1e-4)
            assert hi == pytest.approx(1.0, abs=1e-4)


@_needs_scip
def test_scaled_model_with_marginal_form_assertion_is_feasible(tmp_path):
    # A hosted MARGINAL-form assertion (x _||_ y, no conditioning) is
    # P(x,y) = P(x)P(y): degree 1 vs 2, so the Charnes-Cooper model must scale
    # its left side by r. Unscaled, the program is infeasible and SCIP's +-1e20
    # sentinels must never be reported as a certified bound.
    f = tmp_path / "m.lcn"
    f.write_text("s1: 0.2 <= P(B) <= 0.3\n"
                 "s2: 0.4 <= P(E) <= 0.5\n"
                 "s3: 0.6 <= P(A | B or E) <= 0.9\n")
    jt = CredalJT(_structure_cnv(str(f)))
    _quiet(jt.run, evidence={"A": 1}, solver="scip", time_limit=60, verbosity=0)
    for atom, (lo, hi) in jt.singleton_marginals.items():
        assert 0.0 <= lo <= hi <= 1.0, (atom, lo, hi)
    assert all(s["termination"] != "infeasible" for s in jt.solve_status)


def test_infeasible_solve_is_never_certified(monkeypatch):
    from pyomo.environ import ConcreteModel, Var, TerminationCondition
    from lcn.inference.marginal.cn import cjt as jn

    class _Res:
        def __init__(self):
            self.solver = type("S", (), {
                "termination_condition": TerminationCondition.infeasible,
                "gap": 0.0,
                "__getitem__": lambda s, i: {"Primal bound": 1e20,
                                             "Dual bound": 1e20}})()

    class _Opt:
        options = {}

        def available(self, exception_flag=False):
            return True

        def solve(self, model, **kw):
            return _Res()

    from lcn.inference.utils import global_solvers as gs
    monkeypatch.setattr(gs, "SolverFactory", lambda *a, **kw: _Opt())
    m = ConcreteModel()
    m.x = Var(bounds=(0, 1))
    st = []
    v = jn._solve_sense(m, None, m.x, None, "min", "scip", 1, 0.0, 0,
                        status_out=st)
    assert v is None and st[0]["certified"] is False


class TestAugmentedTreeRIP:
    """Regression: the evidence-augmented tree used to exclude the query node
    from elimination, which produced a FOREST in which several clusters held
    the query with no separator between them (H1 violated) while the run was
    still reported certified and exact (hi P(Q | E=1) = 0.87 instead of
    0.2706, examples/cjt_forest_evidence.lcn)."""

    _FILE = os.path.join(_ROOT, "examples", "cjt_forest_evidence.lcn")

    def _cnv(self):
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=self._FILE)
        return _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                      solve_families=False, verbosity=0)

    def test_augmented_tree_has_rip(self):
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_ = _build_jt_and_hosts(self._cnv(), "Q", {"E": 1}, 16)
        assert jt.rip is True
        holders = [c for c in jt.cluster_ids if "Q" in jt.atoms[c]]
        assert len(holders) >= 1

    def test_rip_check_detects_a_forest(self):
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        jt, *_ = _build_jt_and_hosts(self._cnv(), "Q", {"E": 1}, 16)
        # Cut every edge: each atom held by >= 2 clusters breaks H1.
        jt.parent, jt.children = {}, {c: [] for c in jt.cluster_ids}
        multi = any(sum(a in jt.atoms[c] for c in jt.cluster_ids) > 1
                    for a in jt.atom_order)
        assert jt.rip_holds() is (not multi)

    @_needs_scip
    def test_conditional_bound_is_correct(self):
        from lcn.inference.marginal.cn.cjt import build_and_solve_jt_nlp
        lo, hi, info = _quiet(build_and_solve_jt_nlp, self._cnv(), "Q",
                              evidence={"E": 1}, solver="scip",
                              time_limit=120, verbosity=0)
        assert hi == pytest.approx(0.2706, abs=1e-3)
        assert lo == pytest.approx(0.0499, abs=2e-3)



# ======================================================================
# Ordered triage with skipped rows + contraction split (compound query
# node under evidence; examples/cjt_compound_evidence.lcn)
# ======================================================================

class TestCompoundQueryEvidence:

    _FILE = os.path.join(_ROOT, "examples", "cjt_compound_evidence.lcn")
    _EV = {"Sensor_1": 1}

    def _cnv(self):
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=self._FILE)
        return _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                      solve_families=False, verbosity=0)

    def test_augmented_tree_is_ordered_and_narrow(self):
        from lcn.inference.marginal.cn.cjt import _build_jt_and_hosts
        for q in ("Call_2", "Concern_2"):
            jt, sbh, lbh, qc, over, fb = _build_jt_and_hosts(
                self._cnv(), q, self._EV, 16)
            assert not over and not fb and qc is not None
            assert jt.h3["mode"] == "ordered" and jt.h3["holds"]
            assert jt.h3["skipped_rows"] >= 1 and jt.h3["split"] >= 1
            assert jt.max_cluster_size() <= 4 and jt.rip

    @_needs_scip
    def test_certified_and_within_hand_bounds(self):
        jt = CredalJT(cnv=self._cnv())
        _quiet(jt.run, evidence=self._EV, solver="scip", verbosity=0,
               time_limit=60)
        assert jt.d5_exact and jt.certified
        assert all(st["structural"] for st in jt.atom_status.values())
        m = jt.singleton_marginals
        # Hand bound from single-atom LMC rows (A2 _||_ S1 | S2 and
        # S2 _||_ S1 | A1): P(A2|S1) >= 0.644 * 0.479 * 0.615 = 0.19.
        assert m["Alarm_2"][0] >= 0.644 * 0.479 * 0.615 - 1e-6
        # The atom-wise LMC of {Call_2, Concern_2} does not give
        # Call_2 _||_ S1 | A2 without positivity: Call_2 = Concern_2 = f(S1)
        # given A2 satisfies both rows, so a lower bound of 0 is genuine.
        assert m["Call_2"][0] == pytest.approx(0.0, abs=_TOL)

    @_needs_scip
    def test_one_site_matches_2n_program(self):
        # The 2^n program certifies too little of the two-site instance under
        # evidence; one site (4 atoms) has the same structure. Certified 2^n
        # endpoints must equal CJT's, and every 2^n incumbent (a feasible
        # point, so inside the true interval) must lie within CJT's certified
        # interval.
        f = os.path.join(_ROOT, "examples", "cjt_compound_evidence_1site.lcn")
        lcn = LCN()
        _quiet(lcn.from_lcn, file_name=f)
        cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                     solve_families=False, verbosity=0)
        jt = CredalJT(cnv=cnv)
        _quiet(jt.run, evidence=self._EV, solver="scip", verbosity=0,
               time_limit=60)
        assert jt.d5_exact and jt.certified
        assert jt.h3["mode"] == "ordered"
        m = jt.singleton_marginals
        lcn2 = LCN()
        _quiet(lcn2.from_lcn, file_name=f)
        ei = ExactInference(lcn2)
        raw = _quiet(ei.run, evidence=self._EV, solver="scip", verbosity=0,
                     time_limit=60)
        n_cert = 0
        for atom, (lo_arr, hi_arr) in raw.items():
            if atom not in m:
                continue
            for k, sense, val in ((0, "min", lo_arr[1]), (1, "max", hi_arr[1])):
                st = ei.status[atom][sense][2]
                if st == "confirmed":
                    assert m[atom][k] == pytest.approx(val, abs=_TOL)
                    n_cert += 1
                elif st == "unconfirmed":
                    # incumbent: no better than the certified endpoint
                    if k == 0:
                        assert val >= m[atom][0] - _TOL
                    else:
                        assert val <= m[atom][1] + _TOL
        assert n_cert >= 2


# ======================================================================
# Iterative-deepening endpoint scheduler (solve_endpoints), fake jobs
# ======================================================================

class TestSolveEndpoints:

    @staticmethod
    def _job(need, log, key, early=False, dual=0.1):
        # certifies once given a slice >= need; otherwise uses its whole slice
        # (or stops early) and returns a dual bound improving with the slice
        def fn(tl):
            log.append((key, tl))
            if tl >= need:
                return 0.5, {"certified": True, "termination": "optimal"}
            if not early:
                import time as _t
                _t.sleep(min(tl, 0.02))
            return dual * tl, {"certified": False,
                               "termination": "other" if early else "maxTime"}
        return fn

    def _run(self, jobs, budget, monkeypatch, **kw):
        from lcn.inference.marginal.cn import cjt as C
        from lcn.inference.utils import global_solvers as gs
        # time runs fast: every slice "takes" its length on a fake clock
        clock = {"t": 1000.0}
        monkeypatch.setattr(C.time, "time", lambda: clock["t"])
        wrapped = {}
        for k, fn in jobs.items():
            def w(tl, fn=fn):
                v, st = fn(tl)
                clock["t"] += (tl if not st.get("certified") and
                               st.get("termination") != "other" else 0.01)
                return v, st
            wrapped[k] = w
        gs.set_deadline(clock["t"] + budget)
        try:
            return C.solve_endpoints(wrapped, kw.get("cap"), global_=True,
                                     sound=kw.get("sound", "outer"))
        finally:
            gs.set_deadline(None)

    def test_easy_endpoints_are_not_starved(self, monkeypatch):
        log = []
        jobs = {("h", "min"): self._job(1e9, log, "h")}
        jobs.update({(f"e{i}", "min"): self._job(0.5, log, f"e{i}")
                     for i in range(5)})
        res = self._run(jobs, 600, monkeypatch)
        sched = res.pop("_schedule")
        assert all(res[(f"e{i}", "min")][1]["certified"] for i in range(5))
        assert not res[("h", "min")][1]["certified"]
        # the hard endpoint was retried with growing slices
        h = [tl for k, tl in log if k == "h"]
        assert len(h) >= 2 and h == sorted(h) and sched["passes"] == len(h)
        # each easy endpoint was solved once
        assert all(sum(1 for k, _ in log if k == f"e{i}") == 1
                   for i in range(5))
        assert res[("h", "min")][1]["attempts"] == len(h)

    def test_early_stop_is_not_retried_and_sound_merge(self, monkeypatch):
        log = []
        jobs = {("x", "min"): self._job(1e9, log, "x", early=True),
                ("y", "max"): self._job(1e9, log, "y", dual=-0.001)}
        res = self._run(jobs, 300, monkeypatch)
        res.pop("_schedule")
        assert sum(1 for k, _ in log if k == "x") == 1
        # outer merge of a max keeps the smallest sound bound
        vals = [-0.001 * tl for k, tl in log if k == "y"]
        assert res[("y", "max")][0] == pytest.approx(min(vals))

    def test_inner_merge_keeps_best_incumbent(self):
        from lcn.inference.marginal.cn.cjt import _better
        a = (0.4, {"certified": False})
        b = (0.3, {"certified": False})
        assert _better(a, b, "min", "inner") is b
        assert _better(a, b, "max", "inner") is a
        assert _better(a, b, "min", "outer") is a
        c = (0.9, {"certified": True})
        assert _better(c, b, "min", "outer") is c

    def test_without_deadline_single_pass(self):
        from lcn.inference.marginal.cn.cjt import solve_endpoints
        log = []
        jobs = {("a", "min"): self._job(1e9, log, "a", early=True)}
        res = solve_endpoints(jobs, 7.0, global_=True)
        assert res["_schedule"] == {"passes": 1, "slices": [7.0]}
        assert log == [("a", 7.0)]
