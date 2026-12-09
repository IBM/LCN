"""Rational residual evaluation is distinct from exact encoded feasibility."""
from fractions import Fraction

import pytest
from pyomo.environ import ConcreteModel, Constraint, Var

from lcn.inference.utils.global_solvers import exact_violation


def equality_model(point):
    model = ConcreteModel()
    model.x = Var(bounds=(0, 1), initialize=point)
    model.c = Constraint(expr=model.x == .5)
    return model


def test_positive_residual_can_pass_numerical_threshold():
    check = exact_violation(equality_model(.5000000005))
    assert check["complete"]
    assert check["residual_within_tolerance"] is True
    assert check["zero_residual_for_encoded_model"] is False
    assert 0 < Fraction(check["max_violation_exact"]) < Fraction(check["tolerance_exact"])
    assert check["max_violation"] == pytest.approx(5e-10, abs=1e-16)


def test_zero_residual_is_scoped_to_encoded_coefficients():
    check = exact_violation(equality_model(.5))
    assert check["zero_residual_for_encoded_model"] is True
    assert check["max_violation_exact"] == "0"
    assert check["coefficient_representation"] == "pyomo_encoded_binary_float_coefficients"
    assert "not nominal decimal-input coefficients" in check["model_scope"]
    assert check["n_bounds_checked"] == 2
    assert check["n_variables_checked"] == 1


def test_unsupported_polynomial_cannot_claim_a_complete_check():
    model = equality_model(.5)
    model.cubic = Constraint(expr=model.x**3 <= 1)
    check = exact_violation(model)
    assert check["n_rows"] == 1 and check["n_skipped"] == 1
    assert check["complete"] is False
    assert check["residual_within_tolerance"] is None
    assert check["zero_residual_for_encoded_model"] is None


def test_unset_variable_cannot_claim_zero_residual():
    model = equality_model(None)
    check = exact_violation(model)
    assert check["n_unset_variables"] == 1
    assert check["unset_variables"] == ["x"]
    assert check["n_bounds_skipped"] == 2
    assert check["complete"] is False
    assert check["zero_residual_for_encoded_model"] is None


@pytest.mark.parametrize("point", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_variable_cannot_claim_zero_residual(point):
    model = equality_model(.5)
    model.x.set_value(point, skip_validation=True)
    check = exact_violation(model)
    assert check["n_nonfinite_variables"] == 1
    assert check["nonfinite_variables"] == ["x"]
    assert check["complete"] is False
    assert check["residual_within_tolerance"] is None
    assert check["zero_residual_for_encoded_model"] is None


def test_float_underflow_cannot_create_zero_residual_status():
    model = ConcreteModel()
    model.x = Var(bounds=(0, 1), initialize=1e-200)
    model.y = Var(bounds=(0, 1), initialize=1e-200)
    model.c = Constraint(expr=model.x * model.y == 0)
    check = exact_violation(model, tol=0)
    assert check["complete"]
    assert check["max_violation"] == 0.0
    assert Fraction(check["max_violation_exact"]) > 0
    assert check["zero_residual_for_encoded_model"] is False
    assert check["residual_within_tolerance"] is False
    assert check["n_violated"] == 1


def test_variable_bounds_are_part_of_the_rational_check():
    model = equality_model(.5)
    model.x.setlb(.6)
    check = exact_violation(model)
    assert check["complete"]
    assert check["max_violation"] == pytest.approx(.1)
    assert check["residual_within_tolerance"] is False
    assert check["zero_residual_for_encoded_model"] is False
