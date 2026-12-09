"""Guarantee and compilation regressions from the ICML review.

These checks use structural reasoning and bundled HiGHS; no external global
solver or historical experiment-grid rerun is needed.
"""
import contextlib
import io
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyagrum as gum
import pytest

from lcn.core.independencies import Independencies
from lcn.core.model import LCN
from lcn.inference.marginal.cn.credal_network import CredalNetwork
from lcn.inference.marginal.cn import cjt
from lcn.inference.marginal.cn.realizability import lmc_factorized

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import run_algorithm as runner  # noqa: E402


def _network(node_atoms, edges=()):
    bn = gum.BayesNet()
    for name, atoms in node_atoms.items():
        bn.add(gum.LabelizedVariable(name, name, 2 ** len(atoms)))
    for parent, child in edges:
        bn.addArc(parent, child)
    return SimpleNamespace(bn_min=bn, cn=SimpleNamespace(node_atoms=node_atoms))


def test_product_markov_is_structural_including_compound_nodes():
    # A root compound's arbitrary joint need not satisfy internal CIs.
    network = _network({"C-D-E": ["C", "D", "E"]})
    lcn = SimpleNamespace(independencies=Independencies(["C", "E", "D"]))
    assert lmc_factorized(lcn, network, trials=0, max_atoms=0) is False
    # Separate root components are independent, without numerical trials.
    network = _network({"A-B": ["A", "B"], "C-D": ["C", "D"]})
    lcn.independencies = Independencies(["A", ["C", "D"], "B"])
    assert lmc_factorized(lcn, network, trials=0, max_atoms=0) is True
    # Conditioning on a common child opens a collider.
    network = _network({"A": ["A"], "B": ["B"], "C-D": ["C", "D"]},
                       [("A", "C-D"), ("B", "C-D")])
    lcn.independencies = Independencies(["A", "B", "C"])
    assert lmc_factorized(lcn, network) is False
    lcn.independencies = Independencies(["A", "B"])
    assert lmc_factorized(lcn, network) is True


def _record(lo=0.2, hi=0.8):
    return {"status": "ok", "marginals": {
        "X": {"lower": [1-hi, lo], "upper": [1-lo, hi]}}}


@pytest.mark.parametrize("lo,hi", [(1, 0), (float("nan"), .5),
                                     (.2, float("inf")), (-.1, .7)])
def test_invalid_sampler_outputs_are_not_successes(lo, hi):
    record = _record(lo, hi)
    original = record["marginals"]
    runner._validate_requested_output(record, {"X"})
    assert record["status"] == "error"
    assert record["output_validation"]["valid"] is False
    assert record["marginals"] is original  # retained for forensics


def test_requested_coverage_is_required_even_for_certified_engines():
    record = _record()
    record["cjt_certified"] = True
    runner._validate_requested_output(record, {"X", "Y"})
    runner._apply_timeout_rule(record, "cjt", {"solver": "scip"})
    assert record["status"] == "error"
    assert "missing atom: Y" in record["output_validation"]["issues"]
    valid = _record()
    runner._validate_requested_output(valid, {"X"})
    assert valid["status"] == "ok"


def test_relaxed_conditional_route_covers_impossible_evidence_convention():
    lo, hi, certified, character = cjt._reported_interval(
        .5, .5, structural=False, certified=True, evidence={"U": 1})
    assert (lo, hi, certified) == (0, 1, False)
    assert character == "vacuous_evidence_feasibility_unknown"
    # Full exactness and unconditional relaxation are unaffected.
    assert cjt._reported_interval(.5, .5, structural=True, certified=True,
                                  evidence={"U": 1})[:3] == (.5, .5, True)
    assert cjt._reported_interval(.2, .8, structural=False, certified=True,
                                  evidence={})[:3] == (.2, .8, True)
    assert cjt._reported_interval(.2, .8, structural=True, certified=False,
                                  evidence={}, global_solver=False)[3] == "local_inner_if_feasible"


@pytest.mark.parametrize("cut,applied", [(None, False), ((.1, .8), True),
                                        ((.2, .8), True)])
def test_cut_and_numerical_certificate_provenance(monkeypatch, cut, applied):
    from pyomo.environ import ConcreteModel, Var
    numerical_result = SimpleNamespace(
        exception=None, no_solution=False, termination="optimal",
        incumbent=.2, primal=.2, dual=.2, gap=0., proven=True)
    monkeypatch.setattr(cjt, "GlobalSolver", lambda *a, **k:
                        SimpleNamespace(solve=lambda *a, **k: numerical_result))
    model = ConcreteModel()
    model.x = Var(bounds=(0, 1), initialize=.2)
    statuses = []
    cjt._solve_sense(model, None, model.x, None, "min", "scip", 1, 0, 0,
                     status_out=statuses, cut=cut, feastol=1e-9)
    status = statuses[0]
    assert status["certified"]
    assert status["certificate_kind"] == "numerical_solver_tolerances"
    assert status["dual_validated"] is False
    assert status["cut_provenance_schema"] == "cjt-objective-cut-v1"
    assert status["cut_applied"] is applied
    assert status["independent_of_cve"] is (not applied)
    if applied:
        assert status["cut_validated"] is False
    else:
        assert "cut" not in status
    if cut == (.1, .8):
        assert status["cut_binding"] is False
    assert status["feasibility_tolerance"] == 1e-9


def _load(tmp_path, sentences):
    path = tmp_path / "case.lcn"
    path.write_text("\n".join(sentences) + "\n")
    lcn = LCN()
    with contextlib.redirect_stdout(io.StringIO()):
        lcn.from_lcn(file_name=str(path))
    return lcn


def _bounds(cn):
    return {(entry["child"], tuple(entry["interpretation"])):
            (entry["lobo"], entry["upbo"])
            for factor in cn.factors for entry in factor.values()}


@pytest.mark.parametrize("nonroot_marginal,expected", [
    (False, "direct_dag_intervals"), (True, "local_programs"),
])
def test_ordinary_inference_records_actual_compiler(tmp_path, nonroot_marginal,
                                                   expected):
    sentences = ["a: 0.5 <= P(A) <= 0.5 ; True",
                 "b1: 0.2 <= P(B | A) <= 0.8 ; True",
                 "b0: 0.2 <= P(B | !A) <= 0.8 ; True"]
    if nonroot_marginal:
        # A family constraint outside the direct extractor's supported form.
        sentences.append("b: 0.3 <= P(B) <= 0.7 ; True")
    _load(tmp_path, sentences)
    result = runner.run_single(str(tmp_path / "case.lcn"), "cve",
                               cache=False, verbosity=0)
    assert result["status"] == "ok", result.get("error")
    assert result["compilation_method"] == expected
    assert result["loaded_from_cache"] is False
    assert result["loaded_vertices_from_cache"] is False


@pytest.mark.parametrize("keep_cn", [False, True])
def test_vertex_cache_does_not_claim_compiler_provenance(tmp_path, keep_cn):
    _load(tmp_path, ["a: 0.25 <= P(A) <= 0.75 ; True"])
    path = str(tmp_path / "case.lcn")
    stage = runner.run_single(path, "enumerate", verbosity=0)
    assert stage["status"] == "ok", stage.get("error")
    assert stage["compilation_method"] == "direct_dag_intervals"
    if not keep_cn:
        (tmp_path / "case.cn").unlink()
    result = runner.run_single(path, "cve", verbosity=0)
    assert result["status"] == "ok", result.get("error")
    assert result["loaded_vertices_from_cache"] is True
    assert result["compilation_method"] == "cached_or_unknown"
    assert result["marginals"]["A"]["lower"][1] == pytest.approx(.25)
    assert result["marginals"]["A"]["upper"][1] == pytest.approx(.75)
    if keep_cn:
        # With only the interval cache, its recorded compiler mode is usable.
        (tmp_path / "case.vtx").unlink()
        result = runner.run_single(path, "cve", verbosity=0)
        assert result["status"] == "ok", result.get("error")
        assert result["loaded_from_cache"] is True
        assert result["loaded_vertices_from_cache"] is False
        assert result["compilation_method"] == "direct_dag_intervals"


@pytest.mark.parametrize("seed", range(4))
def test_direct_intervals_equal_generic_local_lps(tmp_path, seed):
    rng = np.random.default_rng(seed)
    sentences = ["rA: 0.125 <= P(A) <= 0.625 ; True",
                 "rB: 0.25 <= P(!B) <= 0.75 ; True"]
    for i, values in enumerate(itertools.product((0, 1), repeat=2)):
        psi = " and ".join(a if v else "!" + a for a, v in zip(("A", "B"), values))
        lo = round(float(rng.uniform(.05, .4)), 5)
        hi = round(float(rng.uniform(.75, .95)), 5)
        sentences.append(f"c{i}: {lo} <= P(C | {psi}) <= {hi} ; True")
    # Repeated/complemented restrictions must be intersected, not overwritten.
    sentences.append("extra: 0.3 <= P(!C | A and B) <= 0.5 ; True")
    lcn = _load(tmp_path, sentences)
    direct = CredalNetwork.from_lcn(lcn, verbosity=0)
    generic = CredalNetwork.from_lcn(lcn, direct_intervals=False, verbosity=0)
    assert direct.compilation_method == "direct_dag_intervals"
    assert generic.compilation_method == "local_programs"
    db, gb = _bounds(direct), _bounds(generic)
    assert db.keys() == gb.keys()
    for key in db:
        assert db[key] == pytest.approx(gb[key], abs=1e-9)
    assert db[("C", (1, 1, 1))] == pytest.approx((.5, .7), abs=1e-12)


@pytest.mark.parametrize("extra", [
    "bad: 0.0 <= P(A) <= 0.0 ; True",  # parent configurations impossible
    "bad: 0.0 <= P(C | A and B) <= 0.1 ; True",  # contradictory row
    "bad: 0.2 <= P(C) <= 0.8 ; True",  # non-root marginal
    "bad: 0.2 <= P(C | !(A and B)) <= 0.8 ; True",  # nonliteral condition
])
def test_direct_extraction_declines_unsupported_or_degenerate_models(tmp_path, extra):
    from lcn.inference.marginal.cn.local_credal_sets import direct_dag_row_intervals
    lcn = _load(tmp_path, ["rA: 0.0 <= P(A) <= 0.5 ; True",
                           "rB: 0.2 <= P(B) <= 0.8 ; True",
                           "c: 0.4 <= P(C | A and B) <= 0.6 ; True", extra])
    structure = CredalNetwork.from_lcn(lcn, solve_families=False, verbosity=0)
    factors = structure.factorization.build(verbosity=0)
    assert direct_dag_row_intervals(lcn, factors) is None


def test_direct_intervals_preserve_rare_positive_rows(tmp_path):
    # Tiny row errors do not imply tiny posterior errors. Keep the actual
    # positive row endpoint rather than collapsing it within an LP tolerance.
    delta = 1e-10
    lcn = _load(tmp_path, ["a: 0.5 <= P(A) <= 0.5 ; True",
                           f"e1: 0 <= P(E | A) <= {delta} ; True",
                           f"e0: {delta} <= P(E | !A) <= {delta} ; True"])
    direct = CredalNetwork.from_lcn(lcn, verbosity=0)
    assert direct.compilation_method == "direct_dag_intervals"
    row = next(entry for factor in direct.factors for entry in factor.values()
               if entry["child"] == "E" and
               dict(zip(entry["scope"], entry["interpretation"])) == {"E": 1, "A": 1})
    assert row["lobo"] == 0.0 and row["upbo"] == delta
    # At upper and lower endpoint the exact analytic posterior is 1/2 and 0.
    assert .5 * row["upbo"] / (.5 * row["upbo"] + .5 * delta) == .5
