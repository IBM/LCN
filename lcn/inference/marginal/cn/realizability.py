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

# Family-realizability of LCN sentences (paper: Definition def:realizable and
# the characterization lemma lem:invariance).
#
# A sentence s is family-realizable in family v = (ch_v, pa_v) if its atoms lie
# in ch_v u pa_v and its value is determined by the conditional table
# P(ch_v | pa_v) alone, whatever the parents' marginal. For a parent
# configuration pi write phi_pi, psi_pi for the formulas restricted to pa_v =
# pi (formulas over ch_v). Then (characterization):
#
#   Type-1 P(phi):  realizable in v  iff  pa_v is empty, or phi is constant
#                   (a tautology or a contradiction) on ch_v u pa_v;
#   Type-2 P(phi | psi):  realizable in v  iff  at most one pi has psi_pi
#                   satisfiable, or the conditional value is constant: either
#                   psi_pi |= phi_pi for every such pi (value 1) or
#                   psi_pi |= !phi_pi for every such pi (value 0).
#
# The forms R1 (Type-1 on a root block) and R2 (atoms(phi) in ch_v,
# atoms(psi) in pa_v, psi pinning one full parent configuration) used by the
# problem generator are special cases. ``realizability_report`` gives the
# hypotheses of the sufficiency proposition (prop:suff) besides consistency:
# a locally feasible, factorizing, product-Markov (every product of family
# tables satisfies the LMC) LCN whose every sentence is realizable in some
# family has P_SE = D_LCN, with the exact local sets (row polytopes for
# compound children). DAG-structured LCNs are factorizing and product-Markov.
# For compound components factorization can fail without positivity;
# ``factorizing_certified`` gives a sound sufficient test (True) and reports
# None (unknown) otherwise.

import itertools
from typing import Dict, List, Sequence

from lcn.core.model import SentenceType


def _models(formula, scope: Sequence[str]):
    """Truth table of ``formula`` over ``scope``: {assignment tuple: bool}."""
    atoms = set(formula.atoms.values())
    out = {}
    for vals in itertools.product((0, 1), repeat=len(scope)):
        table = dict(zip(scope, vals))
        sub = {a: table[a] for a in atoms}
        out[vals] = bool(formula.evaluate(table=sub)) if sub else None
    return out


def _restrict(models, scope, child, pi_assign):
    """{child assignment: truth} of a formula with the parents fixed."""
    idx_c = [scope.index(c) for c in child]
    res = {}
    for vals, t in models.items():
        if all(vals[scope.index(p)] == v for p, v in pi_assign.items()):
            res[tuple(vals[i] for i in idx_c)] = t
    return res


def realizable_in_family(sentence, child: Sequence[str],
                         parents: Sequence[str]) -> bool:
    """Whether ``sentence`` is family-realizable in the family
    (``child`` atoms, ``parents`` atoms) -- the exact characterization."""
    child, parents = list(child), list(parents)
    scope = child + parents
    atoms = set(sentence.get_atoms().keys())
    if not atoms <= set(scope):
        return False
    configs = [dict(zip(parents, v))
               for v in itertools.product((0, 1), repeat=len(parents))]
    phi = _models(sentence.phi_formula, scope)
    if sentence.type == SentenceType.Type1:
        if not parents:
            return True
        vals = set(phi.values())
        return len(vals) == 1                     # phi constant on the scope
    psi = _models(sentence.psi_formula, scope)
    live = []                                     # pi with psi_pi satisfiable
    for pi in configs:
        ps = _restrict(psi, scope, child, pi)
        if any(ps.values()):
            live.append(pi)
    if len(live) <= 1:
        return True
    forced = set()                                # constant value per pi
    for pi in live:
        ps = _restrict(psi, scope, child, pi)
        ph = _restrict(phi, scope, child, pi)
        sat = [c for c, t in ps.items() if t]
        if all(ph[c] for c in sat):
            forced.add(1)
        elif not any(ph[c] for c in sat):
            forced.add(0)
        else:
            return False                          # value depends on the row
    return len(forced) == 1


def is_r1_or_r2(sentence, child: Sequence[str], parents: Sequence[str]) -> bool:
    """The syntactic forms emitted by the generator: R1 (Type-1, atoms in a
    root block) or R2 (Type-2, atoms(phi) in ch_v, atoms(psi) in pa_v, psi
    satisfied by exactly one parent configuration)."""
    child, parents = list(child), list(parents)
    phi_atoms = set(sentence.phi_formula.atoms.values())
    if sentence.type == SentenceType.Type1:
        return not parents and phi_atoms <= set(child)
    psi_atoms = set(sentence.psi_formula.atoms.values())
    if not (phi_atoms <= set(child) and psi_atoms <= set(parents)):
        return False
    n = 0
    for v in itertools.product((0, 1), repeat=len(parents)):
        table = dict(zip(parents, v))
        if sentence.psi_formula.evaluate(
                table={a: table[a] for a in psi_atoms}):
            n += 1
    return n == 1


def families_of(cnv) -> List[Dict]:
    """[{node, child atoms, parent atoms}] of a compiled credal network."""
    bn = cnv.bn_min
    na = cnv.cn.node_atoms
    out = []
    for nid in bn.nodes():
        node = bn.variable(nid).name()
        par = [bn.variable(p).name() for p in sorted(bn.parents(nid))]
        out.append({"node": node, "child": list(na[node]),
                    "parents": [a for p in par for a in na[p]]})
    return out


def lmc_factorized(lcn, cnv, trials: int = 3, max_atoms: int = 14,
                   tol: float = 1e-9):
    """Decide whether all unrestricted products of family tables obey the LMC.

    Expand each compound node into an ordered complete atom DAG: each atom
    has every parent-component atom and the earlier atoms of its own component
    as parents. The chain rule, including arbitrary conditionals at null events,
    identifies the products of this DAG with the original component products.
    DAG d-separation is sound and complete for universal CI implications, so
    checking every LMC assertion is a deterministic product-Markov test.

    ``trials``, ``max_atoms`` and ``tol`` are retained for API compatibility;
    they no longer control a random numerical test or limit certification.
    """
    import networkx as nx

    graph = nx.DiGraph()
    for family in families_of(cnv):
        children = sorted(family["child"])
        graph.add_nodes_from(children)
        for i, atom in enumerate(children):
            graph.add_edges_from((parent, atom)
                                 for parent in family["parents"] + children[:i])
    if not nx.is_directed_acyclic_graph(graph):
        return None
    if lcn.independencies is None:
        lcn.local_markov_condition()
    for assertion in lcn.independencies.get_assertions():
        X, Y, Z = (set(assertion.event1), set(assertion.event2),
                   set(assertion.event3))
        if not (X | Y | Z) <= set(graph):
            return None
        if not nx.is_d_separator(graph, X, Y, Z):
            return False
    return True


def _entailed_by_one(lcn, X, R, Z) -> bool:
    """True iff (X _||_ R | Z) follows from ONE LMC assertion (A _||_ B | C) of
    the LCN by symmetry, decomposition and weak union: X within A, C within Z,
    Z minus C within B, and R within B minus Z (or the same with A and B
    swapped). Sound for every distribution (semi-graphoid rules only, no
    intersection property, so no positivity)."""
    X, R, Z = set(X), set(R), set(Z)
    if not R or not X:
        return True
    for a in lcn.independencies.get_assertions():
        A, B, C = set(a.event1), set(a.event2), set(a.event3)
        for U, V in ((A, B), (B, A)):
            if X <= U and C <= Z and (Z - C) <= V and R <= (V - Z):
                return True
    return False


def factorizing_certified(lcn, cnv):
    """Sound sufficient test that every p in D_LCN factorizes along the
    component DAG D of the compiled network (paper: "factorizing").

    For a DAG, the local Markov property (every node independent of its
    non-descendants given its parents) is equivalent to factorization without
    positivity (Lauritzen, Dawid, Larsen & Leimer 1990). So it suffices that,
    for every node v of D, (atoms(v) _||_ atoms(nd(v) - pa(v)) | atoms(pa(v)))
    holds in every p in D_LCN. That is certified when the statement follows
    from a single LMC assertion of the LCN (``_entailed_by_one``).

    Returns True when certified (always for DAG-structured LCNs, Lemma
    lem:dag) and None (unknown) otherwise; it never returns False. A compound
    node with a non-parent non-descendant is typically uncertifiable: its block
    statement only follows from the atom-wise LMC through the intersection
    property, which can fail without positivity (paper: sec:fr-counter, and
    the compound example Z -> Y -> {C, D} on which the compiled bounds are not
    even outer)."""
    import networkx as nx
    fams = families_of(cnv)
    if all(len(f["child"]) == 1 for f in fams):
        return True
    if lcn.independencies is None:
        lcn.local_markov_condition()
    bn = cnv.bn_min
    na = cnv.cn.node_atoms
    G = nx.DiGraph()
    for nid in bn.nodes():
        v = bn.variable(nid).name()
        G.add_node(v)
        for p in bn.parents(nid):
            G.add_edge(bn.variable(p).name(), v)
    for v in G.nodes:
        pa = set(G.predecessors(v))
        nd = set(G.nodes) - {v} - nx.descendants(G, v) - pa
        X = list(na[v])
        R = [a for u in nd for a in na[u]]
        Z = [a for u in pa for a in na[u]]
        if not _entailed_by_one(lcn, X, R, Z):
            return None
    return True


def realizability_report(lcn, cnv) -> Dict:
    """Per sentence the families it is realizable in; plus the other
    hypotheses of prop:suff besides consistency (DAG-structured, locally
    feasible -- the latter read off the compiled network's infeasible rows)."""
    fams = families_of(cnv)
    per = {}
    for label, s in lcn.sentences.items():
        per[label] = [f["node"] for f in fams
                      if realizable_in_family(s, f["child"], f["parents"])]
    infeasible = cnv.cn.infeasible_rows
    inexact = cnv.cn.inexact_rows
    factorized = lmc_factorized(lcn, cnv)
    return {"realizable_in": per,
            "fully_realizable": all(per.values()),
            "dag_structured": all(len(f["child"]) == 1 for f in fams),
            # every p in D_LCN factorizes along D: True if certified (always
            # for DAG-structured LCNs), None if unknown. prop:inclusion (outer
            # bounds) and prop:suff (exactness) need it.
            "factorizing": factorizing_certified(lcn, cnv),
            # product-Markov: every LMC assertion holds for every product of
            # family tables (True if DAG-structured)
            "product_markov": factorized,
            "product_markov_test": "atom_dag_d_separation",
            "locally_feasible": not infeasible,
            "infeasible_rows": infeasible,
            # prop:suff needs the EXACT local sets; a compound row whose
            # polytope could not be computed keeps the outer box
            "exact_local_sets": not inexact,
            "inexact_rows": inexact}
