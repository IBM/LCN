"""The lattice topology of the treewidth sweep (Generator._graph_lattice) and
the treewidth bounds of lcn/benchmarks/treewidth.py."""
import contextlib
import io

import networkx as nx
import pytest

from lcn.benchmarks.generator import Generator
from lcn.benchmarks.treewidth import (
    elimination_width,
    lattice_column_order,
    moral_graph,
    moral_graph_from_scopes,
    treewidth_bounds,
    treewidth_exact_dp,
)


def _g(G):
    return {v: set(G[v]) for v in G}


@pytest.mark.parametrize("G,tw", [
    (nx.complete_graph(6), 5),
    (nx.cycle_graph(8), 2),
    (nx.path_graph(7), 1),
    (nx.grid_2d_graph(3, 4), 3),
    (nx.petersen_graph(), 4),
])
def test_exact_dp_known_graphs(G, tw):
    assert treewidth_exact_dp(_g(G)) == tw
    b = treewidth_bounds(_g(G))
    assert b["lower"] <= tw <= b["upper"]


@pytest.mark.parametrize("r,c", [(1, 8), (2, 6), (3, 4), (3, 5), (4, 4)])
def test_lattice_treewidth_exact_small(r, c):
    scopes = Generator(seed=r * 10 + c)._graph_lattice(r * c, r)
    G = moral_graph_from_scopes(scopes)
    assert treewidth_exact_dp(G) == r
    assert elimination_width(G, lattice_column_order(scopes, r)) == r


@pytest.mark.parametrize("r", range(1, 9))
def test_lattice_structure(r):
    c = max(r, -(-60 // r))
    scopes = Generator(seed=r)._graph_lattice(r * c, r)
    children = [s[-1] for s in scopes]
    assert sorted(children) == list(range(r * c))       # one family per atom
    assert sum(len(s) == 1 for s in scopes) == 1         # the single root
    assert max(len(s) - 1 for s in scopes) == (1 if r == 1 else 2)
    # row-major listing is topological
    seen = set()
    for s in scopes:
        assert set(s[:-1]) <= seen
        seen.add(s[-1])
    G = moral_graph_from_scopes(scopes)
    # column order has width r; the r x r grid subgraph forces >= r
    assert elimination_width(G, lattice_column_order(scopes, r)) == r
    assert treewidth_bounds(G, orders=[lattice_column_order(scopes, r)],
                            known_lower=r)["exact"] == r


def test_lattice_fr_instance_is_realizable_and_consistent():
    with contextlib.redirect_stdout(io.StringIO()):
        (lcn,) = Generator(seed=42).generate(
            num_vars=12, graph_type="lattice-fr", rows=3, num_instances=1,
            epsilon=0.1, num_extras=2, all_rows=True, verbosity=0)
    G = moral_graph(lcn)
    assert len(G) == 12
    assert treewidth_exact_dp(G) == 3
    children = {a for s in lcn.sentences.values() if s.psi is not None
                for a in s.phi_formula.atoms.values()}
    roots = set(lcn.atoms) - children
    assert len(roots) == 1
    (root,) = roots
    for s in lcn.sentences.values():
        if len(s.get_atoms()) == 1:
            # Type-1 sentences: priors of the single root only
            assert list(s.get_atoms()) == [root]
    # 1 + 2 + 4 rows per family: 1 root, r + c - 2 one-parent families,
    # the rest two-parent; plus 2 extras on the root
    one_parent = 3 + 4 - 2
    two_parent = 12 - 1 - one_parent
    assert len(lcn.sentences) == 1 + 2 * one_parent + 4 * two_parent + 2


def test_generator_rejects_bad_lattice_size():
    with pytest.raises(AssertionError):
        Generator(seed=0).generate(num_vars=10, graph_type="lattice-fr",
                                   rows=4, verbosity=0)
