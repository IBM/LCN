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

# Regressions for the ICML 2027 review (docs/research-chain-lcn/icml2027/
# REVIEW.md and FIXES.md):
#   * M2: CVE and IVBP stay exact when potentials / messages span many orders
#     of magnitude (strong evidence, masses ~1e-14);
#   * M1: the ordered CJT tree's width does not depend on atom names, and a
#     compound node no longer forces the min-fill fallback (hybrid triage);
#   * C3: factorization is certified only where it provably holds.

import contextlib
import io
import os

import pytest
from test_cve import _bruteforce

from lcn.core.model import LCN
from lcn.inference.marginal.cn import cjt as C
from lcn.inference.marginal.cn.cdve import CDVE
from lcn.inference.marginal.cn.cve import CredalVE
from lcn.inference.marginal.cn.ivbp import IntervalBP
from lcn.inference.marginal.cn.realizability import factorizing_certified
from lcn.inference.marginal.cn.vertices import CredalNetworkVertices

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EX = os.path.join(_ROOT, "examples")


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _lcn(name):
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=os.path.join(_EX, name))
    return lcn


def _cnv(name, **kw):
    return _quiet(CredalNetworkVertices.from_lcn, _lcn(name), method="linear",
                  verbosity=0, **kw)


def _interval(res, atom):
    lo, hi = res[atom]
    return float(lo[1]), float(hi[1])


# ----------------------------------------------------------------------
# M2: numerics under strong evidence
# ----------------------------------------------------------------------

def _star_truth():
    # P(e | A) is a product of independent per-child likelihoods, so the
    # extremes of the likelihood ratio are products of per-child extremes.
    bmin, bmax = 0.75 / 0.26, 0.76 / 0.25
    dmin, dmax = 0.25 / 0.76, 0.26 / 0.75
    rmin, rmax = (bmin * dmin) ** 40, (bmax * dmax) ** 40
    return (0.3 * rmin / (0.3 * rmin + 0.7), 0.6 * rmax / (0.6 * rmax + 0.4))


_STAR_EV = {**{f"B{i:02d}": 1 for i in range(1, 41)},
            **{f"D{i:02d}": 1 for i in range(1, 41)}}


def test_cve_exact_under_strong_evidence():
    cnv = _cnv("cn_strong_evidence_star.lcn")
    lo, hi = _star_truth()
    res = _quiet(CredalVE(cnv).run, evidence=_STAR_EV, verbosity=0)
    assert _interval(res, "A") == pytest.approx((lo, hi), rel=1e-9)


def test_ivbp_exact_under_strong_evidence():
    cnv = _cnv("cn_strong_evidence_star.lcn")
    lo, hi = _star_truth()
    eng = IntervalBP(cnv)
    res = _quiet(eng.run, evidence=_STAR_EV, verbosity=0)
    assert eng.exact
    assert _interval(res, "A") == pytest.approx((lo, hi), rel=1e-9)


def test_cdve_inner_under_strong_evidence():
    cnv = _cnv("cn_strong_evidence_star.lcn")
    lo, hi = _star_truth()
    res = _quiet(CDVE(cnv).run, evidence=_STAR_EV, verbosity=0)
    clo, chi = _interval(res, "A")
    assert clo >= lo - 1e-12 and chi <= hi + 1e-12


@pytest.mark.parametrize("p_e_given_not_r", [0.0, 1e-14])
def test_ivbp_and_cve_with_tiny_masses(p_e_given_not_r):
    # Root vertices P(R=1) in {1e-14, 2e-14}; with P(E=1 | R=0) = 0 the
    # evidence has probability ~1e-14 > 0, which IVBP used to report as an
    # empty belief (vacuous) or, with 1e-14, as a wrong exact interval.
    cnv = _cnv("ivbp_tiny_mass.lcn")
    x = 1e-14
    cnv.extreme_points = {
        "R": {"<>": [[1 - x, x], [1 - 2 * x, 2 * x]]},
        "E": {"<R:0>": [[1.0 - p_e_given_not_r, p_e_given_not_r]],
              "<R:1>": [[0.0, 1.0]]},
        "Z": {"<R:0>": [[1.0, 0.0]], "<R:1>": [[0.0, 1.0], [0.5, 0.5]]}}
    ev = {"E": 1}
    ref = _bruteforce(cnv, ev)
    eng = IntervalBP(cnv)
    iv = _quiet(eng.run, evidence=ev, verbosity=0)
    cv = _quiet(CredalVE(cnv).run, evidence=ev, verbosity=0)
    for a in ("R", "Z"):
        assert _interval(iv, a) == pytest.approx(tuple(ref[a]), abs=1e-9), a
        assert _interval(cv, a) == pytest.approx(tuple(ref[a]), abs=1e-9), a
    assert not eng.empty


# ----------------------------------------------------------------------
# M1: CJT width
# ----------------------------------------------------------------------

def _cjt_tree(name):
    cnv = _quiet(CredalNetworkVertices.from_lcn, _lcn(name), method="linear",
                 solve_families=False, verbosity=0)
    jt, _, _, _, over, fb = C._build_jt_and_hosts(cnv, None, {}, 16)
    assert not over and not fb
    return jt


@pytest.mark.parametrize("name", ["cjt_ladder_names_a.lcn",
                                  "cjt_ladder_names_b.lcn"])
def test_ordered_width_does_not_depend_on_atom_names(name):
    jt = _cjt_tree(name)
    assert jt.h3["mode"] == "ordered" and jt.h3["holds"]
    assert jt.max_cluster_size() == 4


def test_compound_node_keeps_ordered_tree():
    jt = _cjt_tree("cjt_collider_compound.lcn")
    assert jt.h3["mode"] == "ordered"
    assert jt.h3["holds"] and jt.h3["relaxed"] == 0
    assert jt.max_cluster_size() <= 3
    assert jt.rip_holds()


# ----------------------------------------------------------------------
# C3: certified factorization
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("asia.lcn", True),                      # DAG-structured (lem:dag)
    ("fr_counter_box.lcn", True),            # compound root-free child: trivial
    ("fr_counter_nonfactorizing.lcn", None),  # not factorizing: unknown
    ("alarm.lcn", None),                     # running example: unknown
])
def test_factorizing_certified(name, expected):
    lcn = _lcn(name)
    cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                 solve_families=False, verbosity=0)
    assert factorizing_certified(lcn, cnv) is expected


def test_nonroot_marginal_breaks_exactness_alone():
    # Every hypothesis of prop:suff holds except full realizability:
    # D_LCN forces P(B) = 0.5, the compiled network gives [0.2, 0.8].
    from lcn.inference.marginal.cn.realizability import realizability_report
    lcn = _lcn("fr_counter_nonroot.lcn")
    cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                 verbosity=0)
    rep = realizability_report(lcn, cnv)
    assert rep["dag_structured"] and rep["factorizing"] is True
    assert rep["product_markov"] and rep["locally_feasible"]
    assert rep["exact_local_sets"] and not rep["fully_realizable"]
    res = _quiet(CredalVE(cnv).run, evidence={}, verbosity=0)
    assert _interval(res, "B") == pytest.approx((0.2, 0.8), abs=1e-9)


# ----------------------------------------------------------------------
# Phase 2 (review C2): dense ("all rows") benchmarks
# ----------------------------------------------------------------------

@pytest.mark.parametrize("graph_type", ["tree-fr", "polytree-fr", "ktree-fr",
                                        "dag-fr"])
def test_all_rows_instances_are_realizable_and_witnessed(graph_type):
    from lcn.benchmarks.generator import Generator
    from lcn.inference.marginal.cn.realizability import (
        families_of,
        realizable_in_family,
    )
    gen = Generator(seed=7)
    lcns = _quiet(gen.generate, num_vars=7, graph_type=graph_type,
                  num_instances=1, epsilon=0.1, num_extras=2, k=2,
                  max_treewidth=3, all_rows=True, verbosity=0)
    assert len(lcns) == 1
    lcn = lcns[0]
    assert Generator._all_rows_witness(lcn)
    cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                 solve_families=False, verbosity=0)
    fams = families_of(cnv)
    for s in lcn.sentences.values():
        assert any(realizable_in_family(s, f["child"], f["parents"])
                   for f in fams), s.label
    # every conditional family carries one sentence per parent configuration
    n_cond = sum(1 for s in lcn.sentences.values() if s.psi is not None)
    assert n_cond == sum(2 ** len(f["parents"]) for f in fams if f["parents"])


def test_perturb_dense_base_uses_the_bn_witness():
    from lcn.benchmarks.generator import Generator
    gen = Generator(seed=3)
    base = _quiet(gen.generate, num_vars=6, graph_type="dag-fr",
                  num_instances=1, epsilon=0.1, num_extras=2,
                  max_treewidth=3, all_rows=True, verbosity=0)[0]
    out = _quiet(gen.perturb, base, ms=(0, 2), delta=0.1)
    assert sorted(out) == [0, 2]
    extra = len(out[2].sentences) - len(base.sentences)
    assert extra == 2
    # the BN witness satisfies the new sentences: each was centred on its
    # witness value, so its interval has positive width around it
    tables = Generator._all_rows_tables(base)
    w = Generator._BNWitness(base, tables)
    for lab, s in out[2].sentences.items():
        if lab in base.sentences:
            continue
        val = Generator._witness_value(s.phi_formula, w, s.psi_formula)
        assert s.lower_prob - 1e-6 <= val <= s.upper_prob + 1e-6


def test_atom_level_assertion_implied_by_node_dsep_keeps_ordered_tree():
    # (C1 _||_ F | P, C2) follows from ({C1,C2} _||_ F | P) by weak union.
    import networkx as nx
    jt = _cjt_tree("cjt_compound_exogenous.lcn")
    assert jt.h3["mode"] == "ordered" and jt.h3["holds"]
    assert jt.h3["relaxed"] == 0 and jt.rip_holds()
    G = nx.DiGraph([("P", "C1-C2"), ("C1-C2", "D"), ("F", "D")])
    na = {"P": ["P"], "C1-C2": ["C1", "C2"], "D": ["D"], "F": ["F"]}
    node_of = {a: v for v, ats in na.items() for a in ats}

    class A:
        def __init__(self, x, y, z):
            self.event1, self.event2, self.event3 = x, y, z
    assert C._implied_by_node_dsep(G, na, node_of, A(["C1"], ["F"], ["P", "C2"]))
    assert C._implied_by_node_dsep(G, na, node_of, A(["C1", "C2"], ["F"], ["P"]))
    # conditioning on D (a collider) opens the path: not implied
    assert not C._implied_by_node_dsep(G, na, node_of, A(["C1"], ["F"], ["P", "C2", "D"]))
    # X and Y inside the same compound node: never implied by the node DAG
    assert not C._implied_by_node_dsep(G, na, node_of, A(["C1"], ["C2"], ["P"]))


def test_evidence_bounds_from_sentences():
    lcn = _lcn("cjt_fixed_evidence.lcn")
    assert C.evidence_lower_bound(lcn, {"E": 1}) == pytest.approx(0.3)
    assert C.evidence_upper_bound(lcn, {"E": 1}) == pytest.approx(0.3)
    assert C.evidence_lower_bound(lcn, {"E": 0}) == pytest.approx(0.7)
    assert C.fixed_evidence_probability(lcn, {"E": 1}) == pytest.approx(0.3)
    # nothing pins P(A): no fixed probability, lower bound 0
    assert C.fixed_evidence_probability(lcn, {"A": 1}) is None
    assert C.evidence_lower_bound(lcn, {"A": 1}) == 0.0
    # Frechet: P(E & !E-free atom) >= P(E) + P(A) - 1 is vacuous here
    assert C.evidence_lower_bound(lcn, {"E": 1, "A": 1}) == 0.0


@pytest.mark.parametrize("ev,expected", [({"E": 1}, (0.2, 0.4)),
                                         ({"E": 0}, (0.5, 0.9))])
def test_fixed_evidence_route_is_exact(ev, expected):
    lcn = _lcn("cjt_fixed_evidence.lcn")
    cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                 solve_families=False, verbosity=0)
    eng = C.CredalJT(cnv=cnv)
    res = _quiet(eng.run, evidence=ev, solver="scip", time_limit=60,
                 verbosity=0)
    assert eng.evidence_route == "fixed"
    assert _interval(res, "A") == pytest.approx(expected, abs=1e-4)
    assert all(s["certified"] for s in eng.solve_status)


def test_invalid_extreme_points_are_rejected():
    # A vertex enumeration that overflows (lrslib on 32-state compound rows)
    # must raise, not hand garbage vertices to the compiled methods.
    import pytest
    from lcn.inference.marginal.cn.vertices import validate_extreme_points
    validate_extreme_points({"A": {"<>": [[0.3, 0.7], [1.0, 0.0]]}})
    with pytest.raises(ValueError):
        validate_extreme_points({"A": {"<>": [[-56.3, 57.3]]}})
    with pytest.raises(ValueError):
        validate_extreme_points({"A": {"<>": [[0.4, 0.4]]}})


def test_printed_extreme_points_are_accepted():
    # The vertices are parsed from str(gum.CredalNet) at 6 significant
    # digits: valid vertices can miss sum 1 by about k * 5e-7 (observed on
    # nr_ktree_large_ar / nr_polytree_large_ar, rejected by a fixed 1e-6).
    import random
    import pytest
    from lcn.inference.marginal.cn.vertices import validate_extreme_points
    validate_extreme_points({"A": {"<>": [[0.245312, 0.754687],
                                          [0.714063, 0.285938]]}})
    rng = random.Random(0)
    for k in (2, 3, 6, 32):
        for _ in range(2000):
            w = [rng.random() for _ in range(k)]
            v = [float(f"{x / sum(w):g}") for x in w]   # %g = 6 digits
            validate_extreme_points({"A": {"<>": [v]}})
    with pytest.raises(ValueError):
        validate_extreme_points({"A": {"<>": [[0.4995, 0.4995]]}})
