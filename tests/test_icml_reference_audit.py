"""Reference re-solves must not turn missing checks into global certificates."""
import importlib.util
import json
from pathlib import Path

import pytest
from pyomo.environ import ConcreteModel, Constraint, Var
from lcn.inference.utils.global_solvers import exact_violation


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "icml_reference_artifacts",
    ROOT / "docs/research-chain-lcn/icml2027/make_artifacts.py")
mk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mk)


def checked_solve(value=.2):
    model = ConcreteModel()
    model.x = Var(bounds=(0, 1), initialize=value)
    model.c = Constraint(expr=model.x == value)
    return dict(atom="A", sense="min", value=value, primal=value, dual=value,
                certified=True, exact_check=exact_violation(model))


def test_missing_or_partial_rational_checks_are_not_validated():
    assert not mk.numerical_residual_checked(dict(primal=.2, certified=True))
    solve = checked_solve()
    assert mk.numerical_residual_checked(solve)
    solve["exact_check"]["n_skipped"] = 1
    assert not mk.numerical_residual_checked(solve)


def test_an_incumbent_does_not_exclude_better_minima():
    solve = checked_solve(.4)
    solve["dual"] = None
    assert mk.forensic_bracket(solve, "min") == (0, .4)
    solve["exact_check"]["n_violated"] = 1
    assert mk.forensic_bracket(solve, "min") is None


def test_dual_only_leaves_opposite_side_open():
    assert mk.forensic_bracket(dict(dual=.2), "min") == (.2, 1)
    assert mk.forensic_bracket(dict(dual=.7), "max") == (0, .7)
    assert mk.forensic_bracket(dict(dual=1e20), "max") is None


def test_reference_audit_masks_disagreements_without_mutating_raw_data():
    record = dict(run="cjt_scip", benchmark="fixture", evidence_level="ev0",
                  instance="fixture.lcn", cjt_solves=[checked_solve(.2)])
    tighter = dict(checked_solve(.21), _numerical_agreement_eligible=True)
    key = ("fixture", "ev0", "fixture.lcn")
    audited = mk.audit_reference([record], {key: {("A", "min"): tighter}})
    assert "A:min" in audited[0]["reference_audit_excluded"]
    assert "reference_audit_excluded" not in record
    assert record["cjt_solves"][0]["value"] == .2
    assert mk.audit_reference([record], {}) == [record]


def test_empty_targeted_resolve_is_unresolved():
    record = dict(run="cjt_scip", benchmark="fixture", evidence_level="ev0",
                  instance="fixture.lcn", cjt_solves=[checked_solve()])
    out = mk.audit_reference([record], {("fixture", "ev0", "fixture.lcn"): {}})
    assert "A:min" in out[0]["reference_audit_excluded"]


def legacy_record(run="cjt_scip_ft1e-08", residual=5e-10):
    solve = dict(atom="A", sense="min", value=.2, primal=.2, dual=.2,
                 certified=True, exact_check=dict(max_violation=residual,
                     n_rows=5, n_skipped=0, n_violated=0, objective=.2))
    return dict(run=run, algorithm="cjt", params=dict(solver="scip", feastol=1e-8),
                benchmark="fixture", evidence_level="ev0", instance="fixture.lcn",
                cjt_solves=[solve])


def selected_legacy(tmp_path, record):
    path = tmp_path / "fixture" / "ev0" / "legacy.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record) + "\n"
    path.write_text(encoded)
    selected = mk.load_forensics(str(tmp_path))[("fixture", "ev0", "fixture.lcn")][("A", "min")]
    assert path.read_text() == encoded
    return selected


def test_legacy_threshold_is_checker_default_not_scip_feastol(tmp_path):
    solve = selected_legacy(tmp_path, legacy_record())
    summary = mk.residual_check_summary(solve)
    assert summary["numerical_pass"]
    assert summary["zero_residual_for_encoded_model"] is False
    assert summary["tolerance"] == 1e-9
    assert summary["tolerance_source"] == "inherited_cjt_forensics_checker_default"
    solve = selected_legacy(tmp_path, legacy_record(residual=5e-9))
    assert not mk.numerical_residual_checked(solve)
    assert not solve["_numerical_agreement_eligible"]


def test_unknown_legacy_provenance_does_not_inherit_tolerance(tmp_path):
    solve = selected_legacy(tmp_path, legacy_record(run="unfamiliar_writer"))
    assert not mk.numerical_residual_checked(solve)
    assert mk.residual_check_summary(solve)["tolerance_source"] == "unknown"
    # The recognizable payload alone does not establish its writer/provenance.
    assert not mk.numerical_residual_checked(legacy_record()["cjt_solves"][0])


@pytest.mark.parametrize("field,value", [
    ("max_violation", float("nan")), ("max_violation", float("inf")),
    ("max_violation", -1), ("n_rows", None), ("n_unset_variables", 1),
    ("n_bounds_skipped", 1), ("tolerance", None),
])
def test_invalid_or_incomplete_check_is_unusable(field, value):
    solve = checked_solve()
    solve["exact_check"][field] = value
    assert not mk.numerical_residual_checked(solve)


def test_nonfinite_incumbent_is_not_checked():
    solve = checked_solve()
    solve["primal"] = float("inf")
    assert not mk.numerical_residual_checked(solve)


def test_forensic_audit_labels_numerical_checks_and_preserves_lf(tmp_path):
    solve = selected_legacy(tmp_path, legacy_record())
    rows = mk.forensic_check_audit({("fixture", "ev0", "fixture.lcn"):
                                  {("A", "min"): solve}}, str(tmp_path))
    assert rows[0]["classification"] == "numerical_pass"
    assert rows[0]["zero_residual_for_encoded_model"] is False
    assert rows[0]["numerical_reference_eligible"]
    assert rows[0]["dual_independently_validated"] is False
    assert b"\r\n" not in (tmp_path / "forensic_check_audit.csv").read_bytes()
