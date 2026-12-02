"""perturb on a sparse family-realizable base whose random product-witness
search fails: the Bayesian-network fallback witness (pinned rows at their
interval midpoints, the other rows at 1/2) must be used, satisfy every base
sentence, and keep every perturbed instance consistent by construction.

Regression for the nr_ktree generation, which stopped on
benchmarks/ktree_large_fr/ktree_fr_k3_n20_4.lcn ("no product witness for
the base instance"; the search finds one for only 8 of 20 seeds).
"""
import contextlib
import io
import os

import lcn.benchmarks.generator as gen_mod
from lcn.benchmarks.generator import Generator
from lcn.core.model import LCN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "benchmarks", "ktree_large_fr",
                    "ktree_fr_k3_n20_4.lcn")


def _load(path):
    lcn = LCN()
    with contextlib.redirect_stdout(io.StringIO()):
        lcn.from_lcn(path)
    return lcn


def _holds(lcn, witness, tol=1e-9):
    for s in lcn.sentences.values():
        v = Generator._witness_value(s.phi_formula, witness, s.psi_formula)
        if v is None:            # P(psi) = 0: the cleared form holds
            continue
        if not (float(s.lower_prob) - tol <= v <= float(s.upper_prob) + tol):
            return False
    return True


def test_sparse_base_has_bn_witness():
    base = _load(BASE)
    assert Generator._all_rows_tables(base) is None          # not all rows
    tables = Generator._all_rows_tables(base, complete=False)
    assert tables is not None
    assert _holds(base, Generator._BNWitness(base, tables))


def test_perturb_falls_back_to_bn_witness(monkeypatch):
    monkeypatch.setattr(gen_mod, "find_product_witness_scoped",
                        lambda *a, **k: None)
    base = _load(BASE)
    out = Generator(seed=1).perturb(base, ms=(0, 2, 4), delta=0.1)
    assert sorted(out) == [0, 2, 4]
    witness = Generator._BNWitness(
        base, Generator._all_rows_tables(base, complete=False))
    for m, lcn in out.items():
        assert len(lcn.sentences) == len(base.sentences) + m
        assert _holds(lcn, witness), m       # consistent by construction
