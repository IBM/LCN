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

"""Treewidth bounds of the moral (primal) graph of an LCN.

The moral graph has an edge between every two atoms that occur in a common
sentence. On the DAG-structured family-realizable sets (every sentence is a
family {pa(x), x} or a root prior) this is the moralized DAG, the graph the
inference engines eliminate over.

``treewidth_bounds`` brackets the treewidth between a lower bound (minor-min-
width / MMD+, Gogate & Dechter 2004, two contraction rules) and an upper bound
(min-fill and min-degree elimination, plus any caller-supplied order). Where
the two meet the treewidth is exact. Used by the treewidth sweep
(docs/research-chain-lcn/icml2027/TREEWIDTH_SWEEP_PLAN.md) to put every
instance on its exact width rather than on a generator parameter.
"""

from collections.abc import Hashable, Iterable

Graph = dict[Hashable, set[Hashable]]


def moral_graph_from_scopes(scopes: Iterable[Iterable[Hashable]]) -> Graph:
    """Union of cliques over the given scopes (families or sentence atoms)."""
    g: Graph = {}
    for s in scopes:
        s = list(s)
        for u in s:
            g.setdefault(u, set())
        for i, u in enumerate(s):
            for v in s[i + 1:]:
                if u != v:
                    g[u].add(v)
                    g[v].add(u)
    return g


def moral_graph(lcn) -> Graph:
    """Primal graph of an ``LCN``: atoms joined when they share a sentence."""
    g = moral_graph_from_scopes(list(s.get_atoms().keys())
                                for s in lcn.sentences.values())
    for a in lcn.atoms:
        g.setdefault(a, set())
    return g


def _copy(g: Graph) -> Graph:
    return {v: set(n) for v, n in g.items()}


def elimination_width(g: Graph, order: list[Hashable]) -> int:
    """Width (largest neighbourhood at elimination) of an elimination order."""
    h = _copy(g)
    width = 0
    for v in order:
        nb = list(h[v])
        width = max(width, len(nb))
        for i, u in enumerate(nb):
            for w in nb[i + 1:]:
                h[u].add(w)
                h[w].add(u)
        for u in nb:
            h[u].discard(v)
        del h[v]
    return width


def _greedy_order(g: Graph, rule: str) -> list[Hashable]:
    h = _copy(g)
    order = []
    key = (lambda v: (len(h[v]), str(v))) if rule == "min-degree" else None
    while h:
        if rule == "min-fill":
            def fill(v):
                nb = list(h[v])
                return (sum(1 for i, u in enumerate(nb) for w in nb[i + 1:]
                            if w not in h[u]), len(nb), str(v))
            v = min(h, key=fill)
        else:
            v = min(h, key=key)
        nb = list(h[v])
        for i, u in enumerate(nb):
            for w in nb[i + 1:]:
                h[u].add(w)
                h[w].add(u)
        for u in nb:
            h[u].discard(v)
        del h[v]
        order.append(v)
    return order


def treewidth_upper(g: Graph, orders: list[list[Hashable]] | None = None):
    """Best width over min-fill, min-degree and the given orders.

    Returns (width, order).
    """
    cands = [_greedy_order(g, "min-fill"), _greedy_order(g, "min-degree")]
    cands += list(orders or [])
    best = min(cands, key=lambda o: elimination_width(g, o))
    return elimination_width(g, best), best


def _mmd_plus(g: Graph, rule: str) -> int:
    """Minor-min-width: repeatedly contract a min-degree vertex into a
    neighbour (``min-d``: of least degree; ``least-c``: with the fewest common
    neighbours); the largest min degree seen is a treewidth lower bound."""
    h = _copy(g)
    lb = 0
    while len(h) > 1:
        v = min(h, key=lambda x: (len(h[x]), str(x)))
        lb = max(lb, len(h[v]))
        if not h[v]:
            del h[v]
            continue
        if rule == "least-c":
            u = min(h[v], key=lambda x: (len(h[v] & h[x]), len(h[x]), str(x)))
        else:
            u = min(h[v], key=lambda x: (len(h[x]), str(x)))
        # contract v into u
        for w in h[v]:
            h[w].discard(v)
            if w != u:
                h[w].add(u)
                h[u].add(w)
        del h[v]
    return lb


def treewidth_lower(g: Graph) -> int:
    if not g:
        return 0
    return max(_mmd_plus(g, "min-d"), _mmd_plus(g, "least-c"))


def treewidth_bounds(g: Graph, orders: list[list[Hashable]] | None = None,
                     known_lower: int = 0) -> dict:
    """``{"lower", "upper", "exact"}`` (exact = the width when the bounds
    meet, else None)."""
    lo = max(treewidth_lower(g), known_lower)
    up, _ = treewidth_upper(g, orders)
    lo = min(lo, up)
    return {"lower": lo, "upper": up, "exact": up if lo == up else None}


def lattice_column_order(scopes: list[list[Hashable]], rows: int):
    """Column-by-column elimination order of a ``Generator._graph_lattice``
    lattice, given its scopes (row-major, one family per position). Its
    width is ``rows`` (the treewidth of the moral graph when c >= rows)."""
    c = len(scopes) // rows
    return [scopes[i * c + j][-1] for j in range(c) for i in range(rows)]


def treewidth_exact_dp(g: Graph) -> int:
    """Exact treewidth by the O*(2^n) subset recursion of Bodlaender, Fomin,
    Koster, Kratsch & Thilikos (2006): TW(S) = min over v in S of
    max(TW(S - v), |Q(S - v, v)|), Q(S, v) = the vertices outside S + v
    reachable from v through S. For tests and small graphs only (n <= ~18)."""
    verts = sorted(g, key=str)
    n = len(verts)
    if n > 20:
        raise ValueError(f"treewidth_exact_dp: n = {n} is too large")
    ix = {v: i for i, v in enumerate(verts)}
    nb = [0] * n
    for v, ns in g.items():
        for u in ns:
            nb[ix[v]] |= 1 << ix[u]

    def q_size(S, v):
        # vertices outside S | {v} adjacent to the component of v in S + v
        seen = 1 << v
        stack = [v]
        out = 0
        while stack:
            x = stack.pop()
            m = nb[x]
            out |= m & ~S & ~(1 << v)
            new = m & S & ~seen
            seen |= new
            while new:
                b = new & -new
                stack.append(b.bit_length() - 1)
                new ^= b
        return bin(out).count("1")

    tw = {0: -1}
    for size in range(1, n + 1):
        for comb in _subsets_of_size(n, size):
            best = n
            S = comb
            bits = S
            while bits:
                b = bits & -bits
                v = b.bit_length() - 1
                bits ^= b
                rest = S ^ b
                val = max(tw[rest], q_size(rest, v))
                best = min(best, val)
            tw[S] = best
        # keep only the current layer and the previous one
        tw = {k: x for k, x in tw.items() if bin(k).count("1") >= size}
    return max(0, tw[(1 << n) - 1])


def _subsets_of_size(n: int, k: int):
    """All n-bit masks with k bits set (Gosper's hack)."""
    if k == 0:
        yield 0
        return
    x = (1 << k) - 1
    while x < (1 << n):
        yield x
        c = x & -x
        r = x + c
        x = (((r ^ x) >> 2) // c) | r
