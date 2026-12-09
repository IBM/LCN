"""Exact-rational checks of the ICML review's mathematical counterexamples.

These checks use no inference engine, so they independently validate the
witnesses and conditional calculations used to delimit the paper's claims.
"""

from fractions import Fraction
from itertools import product
import unittest


def _mass(distribution, assignment):
    return sum(
        probability
        for state, probability in distribution.items()
        if all(state[index] == value for index, value in assignment.items())
    )


def _independent(distribution, left, right, given=()):
    for values in product((0, 1), repeat=len(left) + len(right) + len(given)):
        assignment = dict(zip(left + right + given, values))
        lz = {i: assignment[i] for i in left + given}
        rz = {i: assignment[i] for i in right + given}
        z = {i: assignment[i] for i in given}
        if (_mass(distribution, assignment) * _mass(distribution, z)
                != _mass(distribution, lz) * _mass(distribution, rz)):
            return False
    return True


def _regular_bounds(distributions, query, evidence=None):
    """Bounds on finite witnesses, with the manuscript's empty-set convention."""
    evidence = {} if evidence is None else evidence
    values = []
    for distribution in distributions:
        denominator = _mass(distribution, evidence)
        if denominator > 0:
            values.append(_mass(distribution, evidence | query) / denominator)
    return (min(values), max(values)) if values else (Fraction(0), Fraction(1))


class TestICMLTheoryCounterexamples(unittest.TestCase):
    def test_inconsistent_roots_do_not_transfer_vacuous_bounds(self):
        # For arbitrary joint masses over (A,B), P(A)>=1 and -P(A)>=0
        # have a rational infeasibility certificate: adding their rows gives
        # the impossible inequality 0>=1. No grid of candidate joints is used.
        states = tuple(product((0, 1), repeat=2))
        rows = (
            (tuple(Fraction(a) for a, b in states), Fraction(1)),
            (tuple(Fraction(-a) for a, b in states), Fraction(0)),
        )
        combined_coefficients = tuple(
            sum(row[index] for row, rhs in rows) for index in range(len(states))
        )
        combined_rhs = sum(rhs for row, rhs in rows)
        self.assertTrue(all(coefficient == 0 for coefficient in combined_coefficients))
        self.assertGreater(combined_rhs, 0)
        original = ()  # Emptiness follows from the certificate above.

        # The infeasible A row falls back to its simplex. These two products
        # span the entire compiled model: A is arbitrary and B remains fair.
        compiled_vertices = tuple(
            {state: Fraction(1, 2) if state[0] == a else Fraction(0)
             for state in states}
            for a in (0, 1)
        )
        for distribution in compiled_vertices:
            self.assertEqual(sum(distribution.values()), 1)
            self.assertTrue(_independent(distribution, (0,), (1,)))
            self.assertEqual(_mass(distribution, {1: 1}), Fraction(1, 2))

        original_bounds = _regular_bounds(original, {1: 1})
        compiled_bounds = _regular_bounds(compiled_vertices, {1: 1})
        self.assertEqual(original_bounds, (0, 1))
        self.assertEqual(compiled_bounds, (Fraction(1, 2), Fraction(1, 2)))
        self.assertGreater(compiled_bounds[0], original_bounds[0])
        self.assertLess(compiled_bounds[1], original_bounds[1])

        # The old upper-evidence shorthand passes despite the empty model.
        self.assertEqual(_regular_bounds(original, {0: 1})[1], 1)
        self.assertFalse(any(_mass(p, {0: 1}) > 0 for p in original))
        self.assertEqual(_regular_bounds(original, {1: 1}, {0: 1}), (0, 1))
        self.assertEqual(
            _regular_bounds(compiled_vertices, {1: 1}, {0: 1}),
            (Fraction(1, 2), Fraction(1, 2)),
        )

        # Remove the contradictory P(A)=1 sentence: the original model is now
        # the A=0 product. Keeping the simplex as an outer row fallback gives
        # the same larger model, enclosing both the marginal and conditional
        # on possible evidence, as the corrected proposition says.
        consistent = (compiled_vertices[0],)
        self.assertTrue(any(_mass(p, {1: 1}) > 0 for p in consistent))
        for evidence in ({}, {1: 1}):
            lo, hi = _regular_bounds(consistent, {0: 1}, evidence)
            outer_lo, outer_hi = _regular_bounds(compiled_vertices, {0: 1}, evidence)
            self.assertEqual((lo, hi), (0, 0))
            self.assertLessEqual(outer_lo, lo)
            self.assertGreaterEqual(outer_hi, hi)

    def test_impossible_evidence_relaxation_witnesses(self):
        # State order U,A,B,Q; true LMC is that of U->A,U->B and isolated Q.
        states = tuple(product((0, 1), repeat=4))
        true = {s: Fraction(1, 8) if s[0] == 0 else Fraction(0)
                for s in states}
        relaxed = {s: Fraction(1, 4) if s[0] == 1 and s[1] == s[2]
                   else Fraction(0) for s in states}

        for distribution in (true, relaxed):
            self.assertEqual(sum(distribution.values()), 1)
            self.assertEqual(_mass(distribution, {3: 1}), Fraction(1, 2))
            p_u = _mass(distribution, {0: 1})
            self.assertEqual(_mass(distribution, {0: 1, 1: 1}), p_u / 2)
            self.assertEqual(_mass(distribution, {0: 1, 2: 1}), p_u / 2)
            p_equal_u = sum(p for s, p in distribution.items()
                            if s[0] == 1 and s[1] == s[2])
            self.assertEqual(p_equal_u, p_u)
            self.assertTrue(_independent(distribution, (3,), (0, 1, 2)))

        self.assertTrue(_independent(true, (0,), (3,)))
        self.assertTrue(_independent(true, (1,), (2, 3), (0,)))
        self.assertTrue(_independent(true, (2,), (1, 3), (0,)))
        self.assertEqual(_mass(true, {0: 1}), 0)
        self.assertFalse(_independent(relaxed, (1,), (2,), (0,)))
        self.assertEqual(
            _mass(relaxed, {0: 1, 3: 1}) / _mass(relaxed, {0: 1}),
            Fraction(1, 2),
        )

    def test_small_inner_row_error_has_fixed_posterior_error(self):
        # P(A)=1/2; P(E|A) in [0,delta]; P(E|not A)=delta.
        for denominator in (10, 10**7, 10**20):
            delta = Fraction(1, denominator)
            posterior_at_vertices = tuple(
                p_e_a / (p_e_a + delta) for p_e_a in (Fraction(0), delta)
            )
            self.assertEqual(posterior_at_vertices, (0, Fraction(1, 2)))
            # Keeping only the lower vertex is an inner row approximation.
            approximate_upper = Fraction(0) / delta
            self.assertEqual(max(posterior_at_vertices) - approximate_upper,
                             Fraction(1, 2))


if __name__ == "__main__":
    unittest.main()
