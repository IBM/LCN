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

# Random LCN generator with support for multiple graph topologies

import contextlib
import io
import itertools
from typing import Dict, List, Optional

import numpy as np

from lcn.core.model import LCN, Atom, Sentence, SentenceType
from lcn.inference.utils.common import (
    check_consistency,
    check_consistency_product_witness,
    check_consistency_product_witness_scoped,
    find_product_witness_scoped,
)
from lcn.inference.utils.structured_consistency import is_consistent_structured

# Binary connectors supported by the LCN parser
_CONNECTORS = ["and", "or", "xor"]

# An LCN instance is predicted "easy" for the global (SCIP) solver when the
# total number of bilinear LMC equality constraints it induces stays small.
# Each Local Markov assertion (X _||_ Y | S) contributes 2^(|Y|+|S|) bilinear
# equalities to the global model (see estimate_difficulty); below this many the
# spatial branch-and-bound certifies all marginals quickly.
EASY_TOTAL_CAP = 256


def moralized_treewidth(scopes: List[List]) -> int:
    """
    Min-fill induced-width (treewidth UPPER BOUND) of the moralized chain-graph
    implied by a list of family scopes.

    Each scope ``[p1, ..., pm, child]`` is a family: moralizing it connects all
    of ``{p1, ..., pm, child}`` into a clique (co-parents get married, and each
    parent links to the child). The interaction graph is the union of these
    cliques -- exactly the graph the inference engines eliminate over, so this
    matches ``experiments/run_algorithm._compute_induced_width`` (same min-fill
    algorithm and tie-break) and is a sound bound on the width inference pays.

    Args:
        scopes: list of family scopes; each is ``[parents..., child]`` (or a
            singleton ``[var]`` root). Elements may be ints (raw generator
            scopes) or strings (atom names) -- anything orderable.

    Returns:
        The maximum cluster size (number of already-connected neighbours at the
        moment of elimination) over a min-fill ordering.
    """
    all_vars = set()
    for s in scopes:
        all_vars.update(s)
    adj = {v: set() for v in all_vars}
    for s in scopes:
        for i, u in enumerate(s):
            for v in s[i + 1:]:
                adj[u].add(v)
                adj[v].add(u)

    remaining = set(all_vars)
    max_width = 0
    for _ in range(len(all_vars)):
        # Pick the variable with the fewest fill edges (ties: smallest var).
        best_var = None
        best_fill = float('inf')
        for v in remaining:
            nbrs = [u for u in adj[v] if u in remaining]
            fill = sum(1 for i, u in enumerate(nbrs)
                       for w in nbrs[i + 1:] if w not in adj[u])
            if fill < best_fill or (fill == best_fill and
                    (best_var is None or v < best_var)):
                best_fill = fill
                best_var = v

        # Cluster at this step = {best_var} + its remaining neighbours.
        nbrs = [u for u in adj[best_var] if u in remaining]
        max_width = max(max_width, len(nbrs))

        # Add fill edges among the neighbours, then eliminate best_var.
        for i, u in enumerate(nbrs):
            for w in nbrs[i + 1:]:
                adj[u].add(w)
                adj[w].add(u)
        remaining.remove(best_var)
        for u in adj[best_var]:
            adj[u].discard(best_var)
        del adj[best_var]

    return max_width


class Generator:
    """
    Generates random LCN instances with different graph topologies.
    Supports random, DAG, polytree, and chain graph structures.
    Logical formulas are built using standard connectors (and, or, xor, not)
    and can involve multiple variables per sentence.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        num_vars: int,
        graph_type: str,
        num_instances: int = 1,
        num_sentences: int = None,
        max_vars_per_sentence: int = 3,
        num_extras: int = 0,
        epsilon: float = 0.3,
        max_retries: int = 100,
        max_component_size: int = 3,
        max_parents: int = 2,
        max_treewidth: int = 4,
        k: int = 2,
        rows: int = 2,
        consistency_restarts: int = 40,
        consistency_mode: str = "product",
        strategy: str = "linear",
        coverage: float = 1.0,
        core: int = 3,
        difficulty_cap: int = 64,
        base_topology: str = "polytree",
        verify_time_limit: float = 5.0,
        verify_gap_tol: float = 0.0,
        cjt_exact: Optional[str] = None,
        cjt_max_width: int = 12,
        all_rows: bool = False,
        cjt_time_limit: float = 60.0,
        verbosity: int = 1,
    ) -> List[LCN]:
        """
        Generate random consistent LCN instances.

        Args:
            num_vars: Number of variables in each LCN.
            graph_type: Graph topology — "random", "dag", "dag-fr", "polytree",
                "tree", "tree-fr", "polytree-fr", "chain", "ktree", "ktree-fr",
                or "easy". A "ktree" is the maximal graph of treewidth exactly
                ``k`` (see ``_graph_ktree``); it is oriented as a DAG so every
                atom conditions on the full conjunction of its ``k``
                clique-parents, and its chain-graph junction tree stays at
                treewidth ``k``. "ktree-fr" has the SAME topology but restricts
                the extra marginals to root atoms, so it contains no
                non-family-realizable *sentence* (every Type-1 is on a root, and
                the full-conjunction conditionals each pin a single
                parent-config). CAVEAT: unlike "tree-fr"/"polytree-fr", this does
                NOT make the strong-extension engines (Credal VE, Interval BP)
                exact for ``k >= 2`` — a k-tree with ``k >= 2`` is not
                singly-connected (the ``k`` clique-parents are moralized into a
                loop), a *structural* source of non-realizability the "-fr"
                extras placement cannot remove. So "ktree-fr" means "no
                non-realizable sentences", NOT "exact for CVE/IBP"; use CredalJT
                / ExactInference(solver="scip") for exact bounds. (Only for
                ``k == 1``, where the k-tree is a plain tree, is "ktree-fr" fully
                family-realizable.) "dag-fr" is the family-realizable DAG class:
                an unstructured DAG whose moralized treewidth is bounded by
                ``max_treewidth`` BY CONSTRUCTION (parents are a random subset of
                a k-clique of an underlying partial k-tree; see
                ``_graph_dag_bounded``) rather than by rejection as for "dag" --
                which is what makes large bounded-width DAGs generatable at all,
                since "dag" acceptance collapses to <1% by n=50. Its extras go on
                root atoms only and its conditionals use the full parent
                conjunction, so every *sentence* is family-realizable. CAVEAT: as
                for "ktree-fr" with ``k >= 2``, this does NOT make Credal VE /
                Interval BP exact -- any collider with >= 2 parents moralizes into
                a loop, so the primal graph is not singly connected and condition
                (i) of the exactness theorem fails. Use CredalJT (D5) /
                ExactInference(solver="scip") for exact bounds. The "-fr"
                (family-realizable) variants have the same topology as
                "tree"/"polytree"/"ktree"/"dag" but place the extra marginal
                sentences on root atoms only, so every *sentence* is
                family-realizable; for "tree-fr"/"polytree-fr" (singly-connected)
                the strong-extension engines (Credal VE, Interval BP) are then
                exact (see docs/strong_extension_exactness.tex). "easy" produces
                instances designed to be quick for the SCIP global solver to
                certify; see the strategy/coverage args below.
            num_instances: Number of consistent instances to generate.
            num_sentences: Number of sentences per instance (only used when
                graph_type="random"). Defaults to num_vars if not specified.
            max_vars_per_sentence: Maximum number of variables in a formula.
            num_extras: Number of extra marginal sentences P(x) to add.
            epsilon: Half-width of the probability interval around a random value.
            max_retries: Maximum generation attempts per instance before giving up.
            max_component_size: Maximum number of variables in a chain component
                (only used when graph_type="chain").
            max_parents: Maximum number of parents per child node (>= 1; only
                used when graph_type="dag", "dag-fr" or "polytree"). Fully
                user-tunable for "dag"/"dag-fr" -- there is no upper cap; larger
                fan-in is still bounded in treewidth by ``max_treewidth``.
            max_treewidth: Cap on the moralized chain-graph induced width for
                graph_type="dag"/"dag-fr" (default 4), so the produced DAG is
                unstructured but its treewidth (hence inference cost) is bounded
                regardless of ``max_parents``. The two variants reach the cap
                differently: "dag" is rejection-sampled until
                ``moralized_treewidth(scopes) <= max_treewidth`` (which becomes
                impractical as n grows -- <1% acceptance by n=50), whereas
                "dag-fr" satisfies it by construction and keeps the rejection test
                only as a safety net against the min-fill upper bound
                overshooting. Ignored by every other topology (``ktree`` fixes
                treewidth exactly via ``k`` instead).
            rows: Number of lattice rows r (only used when graph_type is
                "lattice"/"lattice-fr"; see ``_graph_lattice``): an r x c
                lattice DAG with c = num_vars / r >= r, every atom conditioned
                on its upper and left neighbours. Its moral treewidth is
                exactly r at in-degree <= 2, so width can be swept at a fixed
                family size. Requires num_vars % rows == 0 and
                num_vars >= rows ** 2.
            k: Treewidth parameter (only used when graph_type="ktree"). Each
                non-seed atom conditions on exactly ``k`` clique-parents, so the
                induced junction-tree treewidth is exactly ``k``. Requires
                num_vars >= k + 1; k=1 degenerates to a random rooted tree.
            strategy: For graph_type="easy", how to make instances easy:
                "linear" (default) conditions each atom on its predecessors so
                most/all Local Markov assertions vanish (coverage controls how
                many); "sparse" produces a small, bounded number of small
                assertions independent of n (the regime of
                examples/linear5a.lcn; controlled by core); "bounded" generates
                a base_topology candidate and rejects it unless its induced
                bilinear load stays under difficulty_cap; "verified" additionally
                runs SCIP and keeps only instances whose marginals all certify
                within verify_time_limit.
            coverage: For strategy="linear", fraction of predecessors each atom
                conditions on. 1.0 (default) = full coverage => zero independence
                assertions => a pure-LP global model (the reliably-easy regime).
                NOTE: difficulty is essentially a cliff, not a gradient -- any
                coverage < 1.0 leaves at least one atom with a large
                non-parent-non-descendant set Y (or a large conditioning set S),
                which re-introduces a ~2^9-term bilinear assertion at n=10 and is
                about as hard as a raw chain. Lower coverage is exposed for
                experimentation, but keep it at 1.0 for guaranteed-easy
                instances; use strategy="sparse" for a few small assertions or
                strategy="verified" to SCIP-filter anything else.
            core: For strategy="sparse", the size of the leading sparse-spine
                region. The first ``core`` atoms condition only on their
                immediate predecessor while later atoms use full coverage,
                yielding ~core-2 assertions each of size <= 2^(core-1),
                independent of n. Keep it small (3-5); core <= 2 degenerates to
                full coverage (zero assertions).
            difficulty_cap: For strategy="bounded", the maximum allowed single
                assertion size 2^(|Y|+|S|) (a parallel total cap of
                EASY_TOTAL_CAP applies to the sum).
            base_topology: For strategy="bounded", the topology of the candidate
                to filter ("dag", "polytree", or "chain").
            verify_time_limit: For strategy="verified", the per-solve SCIP wall
                limit (seconds) under which every marginal must certify.
            verify_gap_tol: For strategy="verified", the SCIP gap tolerance.
            cjt_exact: Reject candidates on which CredalJT is not provably exact
                (see ``cjt_exactness_report``). ``None`` (default) disables the
                gate and leaves the random stream unchanged. ``"structural"``
                accepts only instances whose CredalJT junction tree satisfies
                H1-H4 (every sentence hosted, every LMC assertion discharged
                with nothing relaxed) within ``cjt_max_width`` atoms -- cheap,
                no solve. ``"certified"`` additionally solves every marginal
                with CredalJT/SCIP and requires every endpoint to be certified
                within ``cjt_time_limit`` seconds per solve, so the shipped
                CredalJT bounds are exact. The report of an accepted instance is
                attached as ``lcn.cjt_report``.
            cjt_max_width: Largest cluster (in atoms) allowed by the gate.
            cjt_time_limit: Per-solve SCIP limit for ``cjt_exact="certified"``.
            verbosity: Verbosity level (0 = silent).

        Returns:
            A list of consistent LCN instances.
        """
        assert graph_type in ("random", "dag", "dag-fr", "polytree",
                              "polytree-fr", "tree", "tree-fr", "chain",
                              "ktree", "ktree-fr", "lattice", "lattice-fr",
                              "easy"), \
            f"Unknown graph_type '{graph_type}'. " \
            f"Use 'random', 'dag', 'dag-fr', 'polytree', 'polytree-fr', " \
            f"'tree', 'tree-fr', 'chain', 'ktree', 'ktree-fr', 'lattice', " \
            f"'lattice-fr', or 'easy'."
        assert num_vars >= 3, "Need at least 3 variables."
        assert max_component_size >= 1, "max_component_size must be >= 1."
        assert max_parents >= 1, "max_parents must be >= 1."
        assert max_treewidth >= 1, "max_treewidth must be >= 1."
        assert k >= 1, "k must be >= 1."
        if graph_type in ("ktree", "ktree-fr"):
            assert num_vars >= k + 1, "ktree needs num_vars >= k + 1."
        if graph_type in ("lattice", "lattice-fr"):
            assert rows >= 1 and num_vars % rows == 0 \
                and num_vars >= rows * rows, \
                "lattice needs num_vars = rows * c with c >= rows."
        assert consistency_mode in ("product", "full", "structured"), \
            f"Unknown consistency_mode '{consistency_mode}'. " \
            f"Use 'product', 'full', or 'structured'."
        assert strategy in ("linear", "sparse", "bounded", "verified"), \
            f"Unknown strategy '{strategy}'. " \
            f"Use 'linear', 'sparse', 'bounded', or 'verified'."
        assert 0.0 <= coverage <= 1.0, "coverage must be in [0, 1]."
        assert core >= 2, "core must be >= 2."
        assert cjt_exact in (None, "structural", "certified"), \
            f"Unknown cjt_exact '{cjt_exact}'. Use None, 'structural' or " \
            f"'certified'."

        if num_sentences is None:
            num_sentences = num_vars

        instances = []
        total_attempts = 0
        while len(instances) < num_instances:
            total_attempts += 1
            if total_attempts > num_instances * max_retries:
                if verbosity > 0:
                    print(f"[Generator] Gave up after {total_attempts} attempts. "
                          f"Generated {len(instances)}/{num_instances} "
                          f"consistent instances.")
                break

            # Heartbeat: consistency checking for n=10 can be slow, so show
            # progress periodically rather than appearing to hang.
            if verbosity > 0 and total_attempts % 25 == 0:
                print(f"[Generator] {graph_type} n={num_vars}: "
                      f"{len(instances)}/{num_instances} consistent so far "
                      f"after {total_attempts} attempts...")

            if graph_type == "random":
                lcn = self._build_random_lcn(num_vars, num_sentences,
                                             max_vars_per_sentence, epsilon)
            elif graph_type == "easy":
                lcn = self._build_easy_lcn(
                    num_vars, strategy, coverage, difficulty_cap, base_topology,
                    epsilon, max_vars_per_sentence, num_extras,
                    max_component_size, max_parents, core,
                    verify_time_limit, verify_gap_tol)
                if lcn is None:
                    # "bounded"/"verified" rejected this candidate; fall through
                    # to the retry loop (counts against max_retries).
                    continue
            else:
                scopes, components = self._make_graph(num_vars, graph_type,
                                                      max_component_size,
                                                      max_parents, k,
                                                      max_treewidth, rows)
                # DAG: bound the moralized treewidth by rejection. Resample the
                # scopes until moralized_treewidth <= max_treewidth (a few inner
                # tries); if the cap can't be met, fall through to the outer
                # retry loop -- an over-cap DAG is NEVER accepted.
                #
                # This applies to BOTH dag variants. "dag-fr" already meets the
                # cap by construction, so the check is a cheap safety net there
                # (moralized_treewidth is a min-fill UPPER bound, which can
                # overshoot by one); "dag" depends on it entirely. Resample with
                # the SAME generator the type dispatches to, or "dag-fr" would
                # silently degrade to unstructured sampling on a retry.
                if graph_type in ("dag", "dag-fr"):
                    dag_tries = 0
                    while (moralized_treewidth(scopes) > max_treewidth
                           and dag_tries < 200):
                        if graph_type == "dag-fr":
                            scopes = self._graph_dag_bounded(
                                num_vars, max_parents, max_treewidth)
                        else:
                            scopes = self._graph_dag(num_vars, max_parents)
                        dag_tries += 1
                    if moralized_treewidth(scopes) > max_treewidth:
                        if verbosity > 1:
                            print(f"[Generator] {graph_type} n={num_vars}: "
                                  f"could not meet treewidth <= "
                                  f"{max_treewidth} in {dag_tries} tries; "
                                  f"retrying.")
                        continue
                # The "-fr" classes keep the same topology but place extra
                # marginals on root atoms only.
                extras_on_roots_only = graph_type in (
                    "tree-fr", "polytree-fr", "ktree-fr", "dag-fr",
                    "lattice-fr")
                # ``full_parents`` serves TWO distinct purposes:
                #   (a) treewidth: k-tree scopes must condition on ALL k
                #       clique-parents (not a max_vars subsample) or the
                #       treewidth-k guarantee breaks;
                #   (b) family-realizability: per def:realizable in
                #       docs/strong_extension_exactness.tex, a Type-2 sentence is
                #       family-realizable only if psi pins EXACTLY ONE full
                #       parent configuration. A full conjunction of signed
                #       literals over all parents does that; the default
                #       _make_random_formula subsamples parents and may join them
                #       with or/xor, so psi can be satisfied by several parent
                #       configs -- which bounds a P(parents)-weighted mixture of
                #       CPT rows instead of a single row (Gap B). So every "-fr"
                #       class with multi-parent families needs it.
                # ("tree-fr" is omitted deliberately: its families have exactly
                # one parent, so a single signed literal already pins one config
                # and passing full_parents would be a strict no-op.)
                lcn = self._build_lcn(scopes, components, num_vars, epsilon,
                                      max_vars_per_sentence, num_extras,
                                      extras_on_roots_only=extras_on_roots_only,
                                      full_parents=graph_type in (
                                          "ktree", "ktree-fr", "dag-fr",
                                          "polytree-fr", "lattice",
                                          "lattice-fr"),
                                      all_rows=all_rows)
            consistent = (self._all_rows_witness(lcn) if all_rows else False) \
                or self._check_and_build(lcn, consistency_restarts, verbosity,
                                         consistency_mode)
            if consistent:
                if cjt_exact is not None:
                    rep = cjt_exactness_report(
                        lcn, max_width=cjt_max_width,
                        certify=(cjt_exact == "certified"),
                        time_limit=cjt_time_limit)
                    if not rep["exact"]:
                        if verbosity > 1:
                            print(f"[Generator] Attempt {total_attempts}: "
                                  f"CredalJT not exact ({rep['reason']}), "
                                  f"retrying.")
                        continue
                    lcn.cjt_report = rep
                instances.append(lcn)
                if verbosity > 0:
                    print(f"[Generator] {graph_type} instance "
                          f"{len(instances)}/{num_instances} "
                          f"({len(lcn.sentences)} sentences, "
                          f"attempt {total_attempts})")
            elif verbosity > 1:
                print(f"[Generator] Attempt {total_attempts}: inconsistent, retrying.")

        return instances

    def generate_easy(
        self,
        num_vars: int,
        num_instances: int = 1,
        strategy: str = "linear",
        coverage: float = 1.0,
        **kwargs,
    ) -> List[LCN]:
        """
        Convenience wrapper for ``generate(graph_type="easy", ...)``.

        Produces consistent LCN instances designed to be quick for the SCIP
        global solver to certify. See ``generate`` for the strategy/coverage
        semantics and the remaining keyword arguments.
        """
        return self.generate(num_vars=num_vars, graph_type="easy",
                             num_instances=num_instances, strategy=strategy,
                             coverage=coverage, **kwargs)

    # ------------------------------------------------------------------
    # Easy-instance generation (low SCIP global-solve difficulty)
    # ------------------------------------------------------------------

    def _graph_full_cover(self, n: int, coverage: float = 1.0):
        """
        Scopes where each atom conditions on its nearest predecessors.

        With ``coverage == 1.0`` every atom x_i conditions on ALL earlier atoms
        x_0..x_{i-1}; then for every atom its parents (all earlier) and
        descendants (all later) cover the rest of the graph, so the Local Markov
        non-parent-non-descendant set Y is empty and NO independence assertions
        are emitted -- the global model becomes a pure LP that SCIP certifies
        immediately. Lower coverage conditions on only the k nearest
        predecessors; this is NOT reliably easier (the un-conditioned earlier
        atoms fall into Y, re-creating large bilinear assertions -- see the
        coverage note in ``generate``), and is exposed only for experimentation.

        Returns ``(scopes, [])`` matching the ``_make_graph`` contract: each
        scope is ``[parents..., child]`` (or ``[var]`` for the root).
        """
        scopes = [[0]]  # root: Type 1 marginal P(x0)
        for i in range(1, n):
            k = max(1, round(coverage * i))
            k = min(k, i)
            parents = list(range(i - k, i))  # the k nearest predecessors
            scopes.append(parents + [i])
        return scopes, []

    def _graph_sparse_linear(self, n: int, core: int = 3):
        """
        Scopes that induce a SMALL, BOUNDED number of small LMC assertions,
        independent of n (the regime of ``examples/linear5a.lcn``).

        Construction: the first ``core`` atoms form a sparse spine -- each x_i
        (1 <= i < core) conditions only on its immediate predecessor x_{i-1} --
        while every atom from index ``core`` on conditions on ALL earlier atoms
        (full coverage). Intuition:

          * The full-coverage tail has parents = all-earlier and descendants =
            all-later, so those atoms emit no assertion (Y = empty).
          * Each sparse early atom x_i skips predecessors x_0..x_{i-2}; one of
            them becomes its single non-parent-non-descendant Y, producing an
            assertion (x_i _||_ Y | x_{i-1}) whose conditioning set lives in the
            low-index region, so |Y|+|S| <= core. The number of assertions is
            ~core-2 and the largest is ~2^(core-1) -- both bounded by ``core``,
            NOT by n.

        With ``core <= 2`` this degenerates to full coverage (zero assertions);
        ``core = 3`` gives one tiny assertion, ``core = 4`` gives two, etc. Keep
        ``core`` small (3-5) for genuinely easy instances. Returns
        ``(scopes, [])`` matching the ``_make_graph`` contract.
        """
        core = max(2, min(core, n))
        scopes = [[0]]  # root: Type 1 marginal P(x0)
        for i in range(1, n):
            if i < core:
                parents = [i - 1]              # sparse spine in the early region
            else:
                parents = list(range(0, i))    # full coverage afterwards
            scopes.append(parents + [i])
        return scopes, []

    def _make_conjunction_formula(self, var_ids: List[int]) -> str:
        """
        Build a conjunction ``x_a and x_b and ...`` over the given variables
        (each possibly negated via ``_make_literal``). Unlike
        ``_make_random_formula`` this uses ALL given variables and only the
        ``and`` connector, so the conditioning set is exactly ``var_ids`` -- the
        property the full-coverage Y=empty argument relies on.
        """
        lits = [self._make_literal(v) for v in var_ids]
        if len(lits) == 1:
            return lits[0]
        return "(" + " and ".join(lits) + ")"

    def _build_easy_from_scopes(self, scopes, num_vars: int, epsilon: float,
                                max_vars: int, num_extras: int) -> LCN:
        """
        Build an LCN from ``[parents..., child]`` scopes, mirroring ``_build_lcn``
        but using a full ``and``-conjunction of the parents as the conditioning
        formula (so the intended predecessors are exactly the structural
        parents). Conditional sentences keep the ``Sentence`` default
        ``tau=True`` -- required for the predecessor->parent derivation, and thus
        for the Y=empty property -- so ``tau`` is never overridden here.
        """
        lcn = LCN()
        lcn.add_atoms([Atom(f"x{i}") for i in range(num_vars)])

        sid = 0
        for scope in scopes:
            if len(scope) == 1:
                phi = self._make_random_formula([scope[0]], max_vars)
                psi = None
            else:
                child = scope[-1]
                parents = scope[:-1]
                phi = self._make_random_formula([child], max_vars)
                psi = self._make_conjunction_formula(parents)
            lo, hi = self._make_bounds(epsilon)
            lcn.add_sentence(Sentence(label=f"s{sid}", phi=phi, psi=psi,
                                      lower=lo, upper=hi))
            sid += 1

        # Extra marginal sentences P(x_i) (kept identical to _build_lcn).
        all_vars = list(range(num_vars))
        extras_added = 0
        attempts = 0
        while extras_added < num_extras and attempts < num_extras * 10:
            attempts += 1
            var = all_vars[self.rng.randint(num_vars)]
            phi = self._make_random_formula([var], max_vars)
            lo, hi = self._make_bounds(epsilon)
            lcn.add_sentence(Sentence(label=f"s{sid}", phi=phi, psi=None,
                                      lower=lo, upper=hi))
            sid += 1
            extras_added += 1

        return lcn

    def _build_easy_lcn(self, num_vars, strategy, coverage, difficulty_cap,
                        base_topology, epsilon, max_vars, num_extras,
                        max_component_size, max_parents, core,
                        verify_time_limit, verify_gap_tol) -> Optional[LCN]:
        """
        Build a single easy-instance candidate. Returns None when a "bounded" or
        "verified" candidate fails its filter (the caller's retry loop handles
        it); "linear"/"sparse" candidates are constructively easy and always
        returned.
        """
        if strategy == "linear":
            scopes, _ = self._graph_full_cover(num_vars, coverage)
            return self._build_easy_from_scopes(scopes, num_vars, epsilon,
                                                max_vars, num_extras)

        if strategy == "sparse":
            scopes, _ = self._graph_sparse_linear(num_vars, core)
            return self._build_easy_from_scopes(scopes, num_vars, epsilon,
                                                max_vars, num_extras)

        if strategy == "bounded":
            scopes, components = self._make_graph(num_vars, base_topology,
                                                  max_component_size, max_parents)
            lcn = self._build_lcn(scopes, components, num_vars, epsilon,
                                  max_vars, num_extras)
            d = estimate_difficulty(lcn)
            if d["max_single"] > difficulty_cap or d["total_bilinear"] > EASY_TOTAL_CAP:
                return None
            return lcn

        # strategy == "verified": build a linear candidate, keep only if SCIP
        # certifies every marginal within the budget.
        scopes, _ = self._graph_full_cover(num_vars, coverage)
        lcn = self._build_easy_from_scopes(scopes, num_vars, epsilon,
                                           max_vars, num_extras)
        if is_globally_easy(lcn, time_limit=verify_time_limit,
                            gap_tol=verify_gap_tol):
            return lcn
        return None

    # ------------------------------------------------------------------
    # Graph topology generators
    # ------------------------------------------------------------------

    def _make_graph(self, num_vars: int, graph_type: str,
                    max_component_size: int = 3,
                    max_parents: int = 2, k: int = 2,
                    max_treewidth: int = 4, rows: int = 2):
        """
        Generate scopes for the given topology.

        Returns:
            (scopes, components) where:
            - scopes: list of [parents..., child] for Type 2 sentences
              and [var] for Type 1 singleton sentences
            - components: list of [var1, var2, ...] for Type 1 multi-variable
              sentences (undirected cliques in chain graphs). Empty for
              non-chain-graph topologies.
        """
        if graph_type == "dag":
            return self._graph_dag(num_vars, max_parents), []
        elif graph_type == "dag-fr":
            # Same DAG spirit as "dag" but the treewidth cap holds by
            # construction (partial k-tree), which is what makes large
            # bounded-width instances generatable at all -- see
            # _graph_dag_bounded. The "-fr" part (root-only extras + full-
            # conjunction psi) is handled in generate() / _build_lcn.
            return self._graph_dag_bounded(num_vars, max_parents,
                                           max_treewidth), []
        elif graph_type in ("polytree", "polytree-fr"):
            # "polytree-fr" is the same topology as "polytree"; it differs only
            # in that extra marginals are restricted to root atoms (family-
            # realizable), handled in generate() / _build_lcn.
            return self._graph_polytree(num_vars, max_parents), []
        elif graph_type in ("tree", "tree-fr"):
            # "tree-fr": same topology as "tree", family-realizable extras.
            return self._graph_tree(num_vars), []
        elif graph_type in ("ktree", "ktree-fr"):
            # "ktree-fr": same topology as "ktree"; differs only in restricting
            # extra marginals to root atoms (handled in generate() / _build_lcn).
            return self._graph_ktree(num_vars, k), []
        elif graph_type in ("lattice", "lattice-fr"):
            return self._graph_lattice(num_vars, rows), []
        elif graph_type == "chain":
            return self._graph_chain(num_vars, max_component_size)

    def _random_ordering(self, n: int) -> List[int]:
        """Return a random permutation of 0..n-1."""
        ordering = list(range(n))
        for i in range(n):
            j = self.rng.randint(n)
            ordering[i], ordering[j] = ordering[j], ordering[i]
        return ordering

    def _graph_dag(self, n: int, max_parents: int = 2) -> List[List[int]]:
        """Random DAG. Each non-root picks 1..max_parents parents from
        higher-ordered vars.

        DAG-ness is guaranteed by construction: parents are drawn only from
        vertices EARLIER in a random topological ordering, so the induced edges
        can never form a directed cycle. ``max_parents`` is fully user-tunable
        (>= 1); larger fan-in raises the moralized treewidth, but the
        ``generate(max_treewidth=...)`` rejection filter still bounds the
        accepted instance's treewidth -- higher ``max_parents`` simply means more
        candidates are rejected before one meets the cap. (``ktree`` remains the
        way to fix treewidth exactly rather than bound it.)
        """
        max_parents = max(1, max_parents)
        ordering = self._random_ordering(n)

        scopes = []
        num_roots = max(1, self.rng.randint(1, 3))
        for i in range(n):
            v = ordering[i]
            if i < num_roots:
                scopes.append([v])
            else:
                num_parents = self.rng.randint(1, min(max_parents + 1, i + 1))
                parent_indices = self.rng.choice(i, size=num_parents, replace=False)
                parents = [ordering[pi] for pi in parent_indices]
                scopes.append(parents + [v])
        return scopes

    def _graph_dag_bounded(self, n: int, max_parents: int = 2,
                           max_treewidth: int = 4,
                           max_roots: int = 3) -> List[List[int]]:
        """Random DAG whose moralized treewidth is bounded BY CONSTRUCTION.

        Each new vertex draws its parents from a randomly chosen ``k``-clique of
        an underlying partial ``k``-tree (``k = max_treewidth``), exactly as
        ``_graph_ktree`` does -- but takes a random *subset* of size
        ``1..max_parents`` of that host clique rather than the whole clique. Since
        every family's moralized clique is then contained in a ``(k+1)``-clique of
        the underlying k-tree, the moral graph is a SUBGRAPH of a k-tree and hence
        has treewidth <= ``k``, independently of ``n``.

        This is the difference that matters at scale. The unstructured
        ``_graph_dag`` relies on rejection sampling to meet the cap, and its
        acceptance rate collapses as ``n`` grows (measured over 500 samples at
        ``max_parents=2``, cap 3: 99% at n=10, 60% at n=20, 17% at n=30, 0.6% at
        n=50; and 0% at n>=30 for ``max_parents=3``), so large bounded-treewidth
        DAGs are effectively ungeneratable that way. Here the cap holds by
        construction, so the caller's rejection check is only a cheap safety net
        against the min-fill *upper bound* in ``moralized_treewidth`` overshooting.

        Compared to the other bounded-width topologies:
          - ``ktree``: treewidth EXACTLY ``k``; every atom conditions on the FULL
            ``k``-clique, giving the maximal graph of that width.
          - here: treewidth <= ``k``; parents are a random subset of the host
            clique (mean in-degree ~1.5 at ``max_parents=2``), so the result is a
            genuinely unstructured, sparser DAG.

        Args:
            n: Number of variables.
            max_parents: Maximum parents per child (>= 1).
            max_treewidth: Cap ``k`` on the moralized treewidth.
            max_roots: Upper bound on the number of root atoms drawn (1..max_roots).
                Several roots are needed because the family-realizable classes draw
                their extra marginals from root atoms ONLY -- with a single root
                every extra would pile onto the same atom, and the nested
                sub-interval logic in ``_build_lcn`` would shrink it toward a point.

        Returns:
            Scopes in the standard ``[parents..., child]`` / ``[var]`` form.
        """
        max_parents = max(1, max_parents)
        k = max(1, max_treewidth)
        ordering = self._random_ordering(n)

        # Roots: several, so the "-fr" extras have more than one atom to land on.
        num_roots = min(max(1, self.rng.randint(1, max_roots + 1)), n)
        scopes = [[ordering[i]] for i in range(num_roots)]

        # Seed region: grow up to a (k+1)-clique, drawing parents from earlier
        # vertices (which are already mutually adjacent, so no width is added).
        seed = min(k + 1, n)
        for i in range(num_roots, seed):
            pool = [ordering[j] for j in range(i)]
            count = self.rng.randint(1, min(max_parents, len(pool)) + 1)
            parents = [pool[pi] for pi in
                       self.rng.choice(len(pool), size=count, replace=False)]
            scopes.append(parents + [ordering[i]])

        start = max(seed, num_roots)
        cliques = [[ordering[j] for j in range(start)]]
        for i in range(start, n):
            v = ordering[i]
            base = cliques[self.rng.randint(len(cliques))]
            # Host k-clique: k members of an existing (k+1)-clique.
            host_size = min(k, len(base))
            host = [base[pi] for pi in
                    self.rng.choice(len(base), size=host_size, replace=False)]
            # Parents: a random SUBSET of the host clique (this is what keeps the
            # DAG sparser/less structured than a k-tree while staying inside it).
            count = self.rng.randint(1, min(max_parents, len(host)) + 1)
            parents = [host[pi] for pi in
                       self.rng.choice(len(host), size=count, replace=False)]
            scopes.append(parents + [v])
            cliques.append(host + [v])
        return scopes

    def _graph_polytree(self, n: int,
                        max_parents: int = 1) -> List[List[int]]:
        """Random polytree: a DAG whose undirected skeleton is a forest (at
        most one path, ignoring directions, between any two nodes).

        Built in topological order.  Each non-root node picks 1..max_parents
        parents from earlier nodes, accepting a candidate only if it lies in a
        different connected component of the skeleton built so far (tracked
        with a union-find), so no undirected cycle can be closed.

        (An earlier version only forbade two DIRECTED paths between a pair of
        nodes -- "ancestors disjoint" -- which admits undirected cycles such as
        a -> c <- b, a -> d <- b; about 40% of the shipped polytree instances
        generated with it were not polytrees.)

        Args:
            n: Number of variables.
            max_parents: Maximum number of parents per child node.
        """
        ordering = self._random_ordering(n)

        # Union-find over skeleton components.
        comp = {ordering[i]: ordering[i] for i in range(n)}

        def find(x):
            while comp[x] != x:
                comp[x] = comp[comp[x]]
                x = comp[x]
            return x

        parents_of = {ordering[i]: [] for i in range(n)}  # parent lists
        num_roots = max(1, self.rng.randint(1, 3))

        for i in range(num_roots, n):
            v = ordering[i]
            # candidates: all earlier nodes in topological order
            candidates = list(range(i))
            self.rng.shuffle(candidates)
            k = self.rng.randint(1, min(max_parents, i) + 1)

            added = 0
            for ci in candidates:
                p = ordering[ci]
                # Adding edge p - v keeps the skeleton a forest iff p and v
                # are in different components (v's component holds v and the
                # parents accepted so far).
                if find(p) != find(v):
                    parents_of[v].append(p)
                    comp[find(p)] = find(v)
                    added += 1
                    if added >= k:
                        break

        scopes = []
        for i in range(n):
            v = ordering[i]
            scopes.append(parents_of[v] + [v])
        return scopes

    def _graph_tree(self, n: int) -> List[List[int]]:
        """Random rooted directed tree: a single root, and every non-root node
        has EXACTLY ONE parent chosen from the earlier nodes.

        This is the branching analogue of a chain and the single-parent special
        case of a polytree (matches examples/tree.lcn). Because no node has two
        parents, there are no colliders: the moral graph equals the skeleton, so
        the chain-graph junction tree stays at treewidth 1 and inference engines
        such as ARIEL / CredalJT are exact on it (see docs/ariel_exactness.tex).

        Args:
            n: Number of variables.
        """
        ordering = self._random_ordering(n)
        scopes = [[ordering[0]]]  # the single root (Type-1 prior)
        for i in range(1, n):
            v = ordering[i]
            # exactly one parent, drawn uniformly from the earlier nodes
            parent = ordering[self.rng.randint(i)]
            scopes.append([parent, v])
        return scopes

    def _graph_ktree(self, n: int, k: int = 2) -> List[List[int]]:
        """Random k-tree, oriented as a DAG in construction order.

        A k-tree is the maximal graph of treewidth exactly ``k`` (Arnborg &
        Proskurowski): start with a (k+1)-clique, then repeatedly add a new
        vertex adjacent to exactly ``k`` vertices that already form a clique,
        creating a fresh (k+1)-clique. Its treewidth is exactly ``k``.

        We orient it using the construction order so it fits the LCN
        ``[parents..., child]`` scope contract:

          * The seed (k+1)-clique {v_0..v_k} is a directed cascade -- v_0 is a
            Type-1 root prior and each v_i (1<=i<=k) conditions on ALL earlier
            v_0..v_{i-1}. Every earlier vertex is a parent, so all pairs in the
            seed are moralized -> the seed alone has treewidth k.
          * Each later vertex v attaches to a random existing (k+1)-clique with
            one member dropped, giving exactly ``k`` clique-parents.

        Because every parent set is itself a clique, the moralized graph equals
        the (undirected) k-tree, so the chain-graph junction tree stays at
        treewidth ``k``. The child must condition on the FULL conjunction of its
        k parents (handled via ``_build_lcn(full_parents=True)``) for this to
        hold. ``k`` is clamped to ``[1, n-1]``; ``k=1`` reduces to a random
        rooted tree (treewidth 1).

        Returns ``scopes`` (list of ``[parents..., child]``), matching the
        ``_make_graph`` contract; there are no undirected chain components.
        """
        k = max(1, min(k, n - 1))
        ordering = self._random_ordering(n)

        # Seed (k+1)-clique rendered as a directed cascade.
        scopes = [[ordering[0]]]  # root prior P(x_{v0})
        for i in range(1, k + 1):
            parents = [ordering[j] for j in range(i)]
            scopes.append(parents + [ordering[i]])

        # Existing (k+1)-cliques we can attach new vertices to (start: the seed).
        cliques = [[ordering[j] for j in range(k + 1)]]
        for i in range(k + 1, n):
            v = ordering[i]
            base = cliques[self.rng.randint(len(cliques))]  # host clique
            # Drop one of the k+1 members to get a k-clique parent set.
            drop = self.rng.randint(len(base))
            parents = [base[j] for j in range(len(base)) if j != drop]
            scopes.append(parents + [v])
            cliques.append(parents + [v])  # the new (k+1)-clique
        return scopes

    def _graph_lattice(self, n: int, rows: int) -> List[List[int]]:
        """r x c lattice DAG (r = ``rows``, c = n / r >= r), row-major.

        Atom (i, j) has parents (i-1, j) and (i, j-1) where they exist, so
        (0, 0) is the only root and every in-degree is <= 2. Moralizing marries
        the two parents, which gives the triangulated r x c grid. Its
        treewidth is EXACTLY r for c >= r: it contains the r x r grid
        (treewidth r) as a subgraph, and eliminating column by column has
        width r (``lattice_column_order``). This is the treewidth sweep at a
        fixed family size (a k-tree has in-degree = treewidth). Min-fill does
        NOT find width r here from r = 5 on (6 at r = 5, 10 at r = 8 for
        n ~ 60), so the sweep also exposes the engines' ordering heuristics.

        Atom names are a random permutation of the positions (the ordered CJT
        tree once depended on atom names, REVIEW.md M1). The scopes are
        listed in row-major (topological) order.
        """
        c = n // rows
        names = self._random_ordering(n)
        scopes = []
        for i in range(rows):
            for j in range(c):
                parents = []
                if i > 0:
                    parents.append(names[(i - 1) * c + j])
                if j > 0:
                    parents.append(names[i * c + j - 1])
                scopes.append(parents + [names[i * c + j]])
        return scopes

    def _graph_chain(self, n: int,
                     max_component_size: int = 3) -> List[List[int]]:
        """
        Chain graph: a DAG of chain components.

        A chain graph is a mixed graph with both directed and undirected
        edges, containing no semi-directed cycles (Lauritzen & Wermuth 1989).
        The chain components are the connected components of the undirected
        subgraph. These components form a DAG when connected by directed edges.

        Each component is either:
        - A single variable (singleton)
        - A group of variables fully connected by undirected edges (clique),
          with size bounded by max_component_size

        The LCN sentences reflect this structure:
        - Variables within a component: Type 1 sentences P(phi) where phi
          involves multiple atoms (creating undirected edges in the structure graph)
        - Directed edges between components: Type 2 sentences P(phi|psi)

        Args:
            n: Number of variables.
            max_component_size: Maximum number of variables per chain component.

        Returns scopes as a list of:
        - [v1, v2, ...] for undirected clique sentences (Type 1, multi-var phi)
        - [parent_vars..., child_var] for directed sentences (Type 2)
        - [v] for singleton marginals (Type 1)
        """
        ordering = self._random_ordering(n)

        # Step 1: Partition variables into chain components
        # Randomly assign variables to components of size 1..max_component_size
        components = []
        idx = 0
        while idx < n:
            remaining = n - idx
            max_size = min(max_component_size, remaining)
            size = self.rng.randint(1, max_size + 1)
            comp = [ordering[idx + j] for j in range(size)]
            components.append(comp)
            idx += size

        # Step 2: Create a DAG over the components (topological order = list order)
        num_comp = len(components)
        comp_dag = []  # list of (parent_comp_idx, child_comp_idx)
        for i in range(1, num_comp):
            # Each non-root component gets 1 parent from earlier components
            parent_idx = self.rng.randint(0, i)
            comp_dag.append((parent_idx, i))

        # Step 3: Build scopes (Type 2 directed + Type 1 singletons) and
        # components (Type 1 multi-variable undirected cliques)
        scopes = []
        multi_var_components = []

        for comp in components:
            if len(comp) == 1:
                # Singleton: add marginal P(x)
                scopes.append(comp)
            else:
                # Multi-variable component: will generate Type 1 sentence(s)
                # with phi involving all component variables
                multi_var_components.append(comp)

        # For each directed edge between components: add Type 2 sentence
        for parent_idx, child_idx in comp_dag:
            parent_comp = components[parent_idx]
            child_comp = components[child_idx]
            # Pick one variable from the child component as the phi target
            child_var = child_comp[self.rng.randint(len(child_comp))]
            # Use all parent component variables as the psi condition
            scope = parent_comp + [child_var]
            scopes.append(scope)

        return scopes, multi_var_components

    # ------------------------------------------------------------------
    # Formula generation
    # ------------------------------------------------------------------

    def _make_random_formula(self, variables: List[int],
                             max_vars: int) -> str:
        """
        Generate a random propositional logic formula over a subset of the
        given variable indices. Uses connectors: and, or, xor, not (!).

        Args:
            variables: List of variable indices to choose from.
            max_vars: Maximum number of variables to use in the formula.

        Returns:
            A formula string like "(x2 or !x3)" or "x1 and (x0 xor !x4)".
        """
        k = min(max_vars, len(variables))
        if k <= 0:
            k = 1
        k = self.rng.randint(1, k + 1)  # pick 1..k variables
        chosen = list(self.rng.choice(variables, size=k, replace=False))
        return self._build_formula(chosen)

    def _build_formula(self, var_ids: List[int]) -> str:
        """Recursively build a formula from a list of variable ids."""
        if len(var_ids) == 1:
            return self._make_literal(var_ids[0])
        if len(var_ids) == 2:
            conn = _CONNECTORS[self.rng.randint(len(_CONNECTORS))]
            left = self._make_literal(var_ids[0])
            right = self._make_literal(var_ids[1])
            return f"({left} {conn} {right})"
        # Split into two groups and recurse
        split = self.rng.randint(1, len(var_ids))
        self.rng.shuffle(var_ids)
        left_vars = var_ids[:split]
        right_vars = var_ids[split:]
        # Avoid empty sides
        if len(left_vars) == 0:
            left_vars = [var_ids[0]]
            right_vars = var_ids[1:]
        if len(right_vars) == 0:
            right_vars = [var_ids[-1]]
            left_vars = var_ids[:-1]
        conn = _CONNECTORS[self.rng.randint(len(_CONNECTORS))]
        left = self._build_formula(list(left_vars))
        right = self._build_formula(list(right_vars))
        return f"({left} {conn} {right})"

    def _make_literal(self, var_id: int) -> str:
        """Return an atom or its negation with 50/50 probability."""
        name = f"x{var_id}"
        if self.rng.uniform() < 0.3:
            return f"!{name}"
        return name

    # ------------------------------------------------------------------
    # Sentence and LCN construction
    # ------------------------------------------------------------------

    def _make_bounds(self, epsilon: float):
        """Generate random lower and upper probability bounds."""
        val = self.rng.uniform()
        lo = max(0.01, val - epsilon)
        hi = min(1.0, val + epsilon)
        return round(lo, 6), round(hi, 6)

    @staticmethod
    def _phi_is_negated(phi: str, var: int) -> bool:
        """True if the single-atom formula phi is the negation !xVAR.

        Single-atom marginal formulas are exactly ``xN`` or ``!xN`` (see
        _make_literal), so a substring test on the stripped string suffices.
        """
        return phi.replace(" ", "") == f"!x{var}"

    @staticmethod
    def _all_rows_witness(lcn: LCN) -> bool:
        """See ``_all_rows_tables``: True iff the constructive certificate
        applies."""
        return Generator._all_rows_tables(lcn) is not None

    @staticmethod
    def _all_rows_tables(lcn: LCN, complete: bool = True):
        """Constructive consistency certificate for ``all_rows`` instances.

        True when every sentence is either a single-literal Type-1 sentence on
        an atom with no conditional sentence (a root), or a single-literal
        Type-2 sentence on child c whose psi is a conjunction of literals over
        a fixed parent set S(c), and, for every child, the rows cover all
        2^|S(c)| configurations with a non-empty interval each, and every
        root's intervals intersect. Then the Bayesian network with each CPT
        row at a point of its interval and each root inside its intersection
        satisfies every sentence. It also satisfies the LMC, since such an LCN
        is DAG-structured and its LMC is the directed local Markov property
        (lem:dag). False means "not certified", and the caller falls back to
        the usual check. (The default product witness is a FULLY independent
        product, under which all rows of a CPT coincide, so it rejects almost
        every all-rows instance although each one is consistent.)

        With ``complete=False`` the rows need not cover every configuration
        (a sparse family-realizable base pins one row per child, form R2); the
        unpinned rows are free, and the network with them at 1/2 is still a
        witness. ``perturb`` uses this as its fallback witness.

        Returns None (not certified) or (roots, rows, parents_of): root ->
        list of intervals on P(x=1); child -> {parent-config tuple (parents in
        sorted order) -> list of intervals}; child -> sorted parent tuple."""
        def lit(s):
            s = s.strip()
            while s.startswith("(") and s.endswith(")"):
                s = s[1:-1].strip()
            neg = s.startswith("!")
            name = s[1:].strip() if neg else s
            if not name or any(c in name for c in " ()!&|^"):
                return None
            return name, (0 if neg else 1)

        def interval(s, positive):
            lo, hi = float(s.lower_prob), float(s.upper_prob)
            return (lo, hi) if positive else (1.0 - hi, 1.0 - lo)

        roots, rows, parents_of = {}, {}, {}
        for s in lcn.sentences.values():
            phi = lit(s.phi)
            if phi is None:
                return None
            x, pos = phi
            if s.psi is None:
                roots.setdefault(x, []).append(interval(s, pos))
                continue
            body = s.psi.strip()
            while body.startswith("(") and body.endswith(")"):
                body = body[1:-1].strip()
            lits = [lit(part) for part in body.split(" and ")]
            if any(v is None for v in lits):
                return None
            S = tuple(sorted(v for v, _ in lits))
            if len(set(S)) != len(S) or x in S:
                return None
            if parents_of.setdefault(x, S) != S:
                return None
            cfg = tuple(b for _, b in sorted(lits))
            rows.setdefault(x, {}).setdefault(cfg, []).append(
                interval(s, pos))
        if set(roots) & set(rows):
            return None
        for x, cfgs in rows.items():
            if complete and len(cfgs) != 2 ** len(parents_of[x]):
                return None
            for ivs in cfgs.values():
                if max(lo for lo, _ in ivs) > min(hi for _, hi in ivs):
                    return None
        for ivs in roots.values():
            if max(lo for lo, _ in ivs) > min(hi for _, hi in ivs):
                return None
        return roots, rows, parents_of

    def _interval_on_positive(self, phi: str, var: int, lo: float, hi: float):
        """Map a bound [lo, hi] on P(phi) to the implied interval on P(xVAR=1).

        For phi = xVAR this is [lo, hi]; for phi = !xVAR, P(x=1)=1-P(!x), so it
        is [1-hi, 1-lo]. Used to accumulate a consistent per-atom marginal."""
        if self._phi_is_negated(phi, var):
            return (1.0 - hi, 1.0 - lo)
        return (lo, hi)

    def _nested_bounds_for_phi(self, phi: str, var: int, pos_interval):
        """Draw a random sub-interval of ``pos_interval`` (an interval on
        P(xVAR=1)) and return it as a bound on P(phi), respecting phi's polarity.

        Guarantees the resulting sentence is jointly satisfiable with the
        existing marginal on ``var``: the drawn interval is contained in the
        current feasible interval for P(xVAR=1), so the intersection is nonempty.
        """
        plo, phi_hi = pos_interval
        # Degenerate/near-empty feasible interval: just reuse it verbatim.
        if phi_hi - plo <= 1e-6:
            a, b = plo, phi_hi
        else:
            u1 = self.rng.uniform(plo, phi_hi)
            u2 = self.rng.uniform(plo, phi_hi)
            a, b = (u1, u2) if u1 <= u2 else (u2, u1)
        # Map the sub-interval [a, b] on P(x=1) back to a bound on P(phi).
        if self._phi_is_negated(phi, var):
            lo, hi = 1.0 - b, 1.0 - a
        else:
            lo, hi = a, b
        return round(lo, 6), round(hi, 6)

    def _build_random_lcn(self, num_vars: int, num_sentences: int,
                          max_vars: int, epsilon: float) -> LCN:
        """
        Build a random LCN by generating m sentences of the form P(q) or
        P(q|r) over n variables.

        Each sentence is randomly (50/50) either:
        - Type 1 P(q) with tau=False
        - Type 2 P(q|r) with tau=True, where q and r use disjoint variables

        Args:
            num_vars: Number of variables (n).
            num_sentences: Number of sentences (m).
            max_vars: Maximum number of variables per formula.
            epsilon: Half-width of probability intervals.
        """
        lcn = LCN()
        all_vars = list(range(num_vars))
        atoms = [Atom(f"x{i}") for i in range(num_vars)]
        lcn.add_atoms(atoms)

        for sid in range(num_sentences):
            lo, hi = self._make_bounds(epsilon)
            is_conditional = self.rng.uniform() < 0.5

            if is_conditional and num_vars >= 2:
                # Type 2: P(q | r) with disjoint variable sets, tau=True
                total = min(2 * max_vars, num_vars)
                chosen = list(self.rng.choice(all_vars, size=total, replace=False))
                split = self.rng.randint(1, total)
                q_vars = chosen[:split]
                r_vars = chosen[split:]
                phi = self._make_random_formula(list(q_vars), max_vars)
                psi = self._make_random_formula(list(r_vars), max_vars)
                sentence = Sentence(
                    label=f"s{sid}",
                    phi=phi,
                    psi=psi,
                    lower=lo,
                    upper=hi,
                    tau=True,
                )
            else:
                # Type 1: P(q), tau=False
                phi = self._make_random_formula(all_vars, max_vars)
                sentence = Sentence(
                    label=f"s{sid}",
                    phi=phi,
                    psi=None,
                    lower=lo,
                    upper=hi,
                    tau=False,
                )

            lcn.add_sentence(sentence)

        return lcn

    def _build_lcn(self, scopes: List[List[int]],
                   components: List[List[int]],
                   num_vars: int, epsilon: float, max_vars: int,
                   num_extras: int,
                   extras_on_roots_only: bool = False,
                   full_parents: bool = False,
                   all_rows: bool = False) -> LCN:
        """
        Build an LCN instance from scopes and chain components.

        Args:
            scopes: list of [parents..., child] for Type 2 and [var] for Type 1.
            components: list of multi-variable lists for Type 1 undirected
                        clique sentences (chain graph components). Empty for
                        non-chain-graph topologies.
            num_vars: total number of variables.
            epsilon: half-width of probability intervals.
            max_vars: max variables per formula.
            num_extras: extra marginal sentences to add.
            extras_on_roots_only: when False (default) the extra marginals are
                drawn from all atoms (original behavior); when True they are
                restricted to root atoms so every sentence is family-realizable
                (the "-fr" tree/polytree classes). See the loop below.
            full_parents: when False (default) each Type-2 conditioning formula
                psi is a random subformula over a max_vars subsample of the
                parents (original behavior); when True psi is the full
                ``and``-conjunction of ALL parents (via
                ``_make_conjunction_formula``). Used by the "ktree" topology,
                where conditioning on every clique-parent is what keeps the
                induced junction-tree treewidth equal to k.
            all_rows: when True, every Type-2 scope gets one interval sentence
                per FULL parent configuration (psi = the signed conjunction of
                all parents for that configuration), instead of a single
                sentence on one configuration. Each sentence pins exactly one
                CPT row (form R2), so the instance stays family-realizable, and
                the rows are independent, so the midpoint product witness
                satisfies every sentence. Without it every other row of a CPT
                is vacuous and most exact marginal intervals are close to
                [0, 1] (review C2); default False keeps the RNG stream.
        """
        lcn = LCN()
        atoms = [Atom(f"x{i}") for i in range(num_vars)]
        lcn.add_atoms(atoms)

        sid = 0

        # Type 1 multi-variable sentences for chain graph components
        for comp in components:
            phi = self._make_random_formula(comp, max_vars=len(comp))
            lo, hi = self._make_bounds(epsilon)
            sentence = Sentence(
                label=f"s{sid}",
                phi=phi,
                psi=None,
                lower=lo,
                upper=hi,
            )
            lcn.add_sentence(sentence)
            sid += 1

        # Track, per atom, the interval on P(atom=1) implied by an existing
        # single-atom Type-1 marginal (root prior). Used below so a family-
        # realizable extra on that same atom draws a CONSISTENT sub-interval
        # instead of an independent (and often contradictory) one.
        marginal_on_atom: Dict[int, tuple] = {}

        # Scopes: Type 1 singletons and Type 2 directed sentences
        for scope in scopes:
            if len(scope) == 1:
                # Type 1: P(phi)
                child = scope[0]
                phi = self._make_random_formula([child], max_vars)
                psi = None
            elif all_rows:
                # Type 2 on EVERY parent configuration (form R2 per row).
                child = scope[-1]
                parents = scope[:-1]
                for bits in itertools.product((1, 0), repeat=len(parents)):
                    lits = [f"x{v}" if b else f"!x{v}"
                            for v, b in zip(parents, bits)]
                    psi = lits[0] if len(lits) == 1 else \
                        "(" + " and ".join(lits) + ")"
                    phi = self._make_random_formula([child], max_vars)
                    lo, hi = self._make_bounds(epsilon)
                    lcn.add_sentence(Sentence(label=f"s{sid}", phi=phi,
                                              psi=psi, lower=lo, upper=hi))
                    sid += 1
                continue
            else:
                # Type 2: P(phi | psi)
                child = scope[-1]
                parents = scope[:-1]
                phi = self._make_random_formula([child], max_vars)
                if full_parents:
                    # Condition on ALL parents (k-tree: preserves treewidth k).
                    psi = self._make_conjunction_formula(parents)
                else:
                    psi = self._make_random_formula(parents, max_vars)

            lo, hi = self._make_bounds(epsilon)
            sentence = Sentence(
                label=f"s{sid}",
                phi=phi,
                psi=psi,
                lower=lo,
                upper=hi,
            )
            lcn.add_sentence(sentence)
            if psi is None:
                marginal_on_atom[child] = self._interval_on_positive(
                    phi, child, lo, hi)
            sid += 1

        # Add extra marginal sentences P(x_i).
        #
        # By default (``extras_on_roots_only=False``) the extra marginals are
        # drawn from ALL atoms -- the original generator behavior. Note that a
        # Type-1 marginal P(x) on a NON-root child x is an *effective*
        # cross-family constraint: the child's marginal is
        # sum_{pa} P(x | pa) P(pa), which couples the family P(x | parents) with
        # its parents' marginals across families. No single per-family local
        # credal set can enforce it, so the strong-extension engines (Credal VE,
        # Interval BP) can inflate that marginal beyond the LCN bound -- a Gap B
        # blowup -- even though the atom-scope cross-family test (which sees only
        # the single atom {x}) reports the sentence as family-local. Such
        # instances are legitimate (and exactly solved by CredalJT / ARIEL);
        # they are simply not "family-realizable".
        #
        # When ``extras_on_roots_only=True`` the extras are restricted to ROOT
        # atoms (children of a length-1 scope), whose family P(x) *is* the
        # marginal, so the bound is enforced in-family and no Gap B blowup
        # occurs -- yielding a fully family-realizable instance on which the
        # strong-extension engines are exact. This is the "-fr" tree/polytree
        # class. See docs/strong_extension_exactness.tex, docs/cve_exactness.tex,
        # docs/ibp_exactness.tex.
        if extras_on_roots_only:
            extra_vars = sorted({scope[0] for scope in scopes
                                 if len(scope) == 1})
            if not extra_vars:  # defensive: fall back if no plain root
                extra_vars = list(range(num_vars))
        else:
            extra_vars = list(range(num_vars))
        extras_added = 0
        attempts = 0
        while extras_added < num_extras and attempts < num_extras * 10:
            attempts += 1
            var = extra_vars[self.rng.randint(len(extra_vars))]
            phi = self._make_random_formula([var], max_vars)
            # If this atom already carries a Type-1 marginal (e.g. a root prior,
            # which is always the case for the family-realizable classes where
            # extra_vars are exactly the roots), draw a CONSISTENT sub-interval
            # of that existing marginal instead of an independent one. Otherwise
            # two random P(x) intervals on the same atom routinely fail to
            # overlap -> an inconsistent instance (see the tree_fr_n20_1 bug).
            # The sub-interval is nested in the existing bound (on P(x=1)) and
            # then mapped back to phi's polarity, so both sentences are jointly
            # satisfiable by construction.
            if var in marginal_on_atom:
                lo, hi = self._nested_bounds_for_phi(
                    phi, var, marginal_on_atom[var])
            else:
                lo, hi = self._make_bounds(epsilon)
            sentence = Sentence(
                label=f"s{sid}",
                phi=phi,
                psi=None,
                lower=lo,
                upper=hi,
            )
            lcn.add_sentence(sentence)
            sid += 1
            extras_added += 1
            # Fold the new (consistent) bound into the running interval so a
            # further extra on the same atom stays consistent with both.
            new_pos = self._interval_on_positive(phi, var, lo, hi)
            prev = marginal_on_atom.get(var)
            if prev is None:
                marginal_on_atom[var] = new_pos
            else:
                marginal_on_atom[var] = (max(prev[0], new_pos[0]),
                                         min(prev[1], new_pos[1]))

        return lcn

    def _check_and_build(self, lcn: LCN, consistency_restarts: int = 40,
                         verbosity: int = 1,
                         consistency_mode: str = "product") -> bool:
        """Check consistency of an instance. Returns True if consistent.

        Every instance is checked -- the fast product-distribution witness is
        O(n) and sound, so there is no size at which we blindly accept (an
        earlier version skipped the check for n > 10, which let inconsistent
        large instances -- e.g. contradictory duplicate root marginals -- ship
        silently). Any failure during the check is treated as inconsistent
        (reject), so an inconsistent instance can never be silently accepted.

        Three modes (``consistency_mode``):
        - ``"product"`` (default): the fast SOUND product-distribution witness
          (``check_consistency_product_witness``). It searches per-atom marginals
          only (n vars) and relies on the fact that any product distribution
          satisfies every Local Markov Condition independence automatically, so
          it does NOT build the primal/structure graph or the LMC here. ~0.2s at
          n=10 (and still cheap at larger n) vs ~minutes for the full check.
          Conservative (rejects consistent-but-non-product instances), which
          rejection sampling absorbs.
        - ``"full"``: the exact joint-LMC oracle (``check_consistency``), which
          builds the graphs + LMC. Slower (~minutes at n=10) but accepts any
          consistent instance. Only feasible for small n.
        - ``"structured"``: the structure-exploiting junction-tree feasibility
          check (``is_consistent_structured``). Decides consistency over JT
          clusters of size ``2^treewidth`` rather than the ``2^n`` joint, so it
          is both SOUND and COMPLETE (accepts every genuinely consistent
          instance, unlike the conservative product witness) and scales to any n
          whose moralized treewidth is bounded -- which every generator topology
          is by construction (dag via ``max_treewidth``, ktree via ``k``,
          chain/tree/polytree are low-width). Uses the fast local solver (ipopt)
          here: a feasible point is a sound consistency certificate, which is all
          a rejection-sampling gate needs; an UNDETERMINED result (e.g. tree
          wider than the cluster budget) is treated as reject and resampled.

        For ``"product"``/``"full"`` at n > 10 both the unscoped product witness
        and the full oracle build a 2^n table and are intractable, so we fall
        back to the SCOPE-LOCAL product witness
        (``check_consistency_product_witness_scoped``): the same sound,
        complete-for-product-consistency search, but evaluating each sentence over
        its own bounded atom scope so there is no 2^n term. This covers every
        topology (tree/polytree/dag/chain/random), catching multi-atom clique and
        cross-scope contradictions -- not just single-literal marginal collisions.
        (``"structured"`` has no 2^n term at any n, so it does not use this
        fallback.)

        ``consistency_restarts`` caps the restart budget of the product/full
        searches (ignored by ``"structured"``).
        """
        try:
            n = len(lcn.atoms)
            if consistency_mode == "structured":
                # Junction-tree feasibility: sound + complete at bounded
                # treewidth, any n. None (UNDETERMINED) -> reject and resample.
                return is_consistent_structured(lcn, solver="ipopt") is True
            if n <= 10:
                if consistency_mode == "product":
                    # No graph/LMC build needed: the product witness satisfies
                    # the LMC by construction.
                    return check_consistency_product_witness(
                        lcn, restarts=consistency_restarts)
                # Full joint-LMC oracle (small instances only).
                lcn.build_primal_graph()
                lcn.build_structure_graph()
                lcn.local_markov_condition()
                # check_consistency emits diagnostics; silence unless verbose.
                if verbosity > 1:
                    return check_consistency(
                        lcn, max_slsqp_restarts=consistency_restarts)
                with contextlib.redirect_stdout(io.StringIO()):
                    return check_consistency(
                        lcn, max_slsqp_restarts=consistency_restarts)
            # n > 10: the unscoped product witness and the full oracle both build
            # a 2^n table, so neither scales here. Use the SCOPE-LOCAL product
            # witness, which evaluates every sentence over its own (bounded) atom
            # scope -- no 2^n term -- so it scales to any n while keeping the same
            # sound, complete-for-product-consistency guarantee. This catches not
            # just contradictory single-literal marginals (the tree_fr_n20_1 bug)
            # but also multi-atom clique / cross-scope contradictions that a
            # single-literal structural screen would miss (chain / random). Never
            # blindly accepts.
            return check_consistency_product_witness_scoped(
                lcn, restarts=consistency_restarts)
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Controlled non-realizability: perturb a family-realizable instance
    # ------------------------------------------------------------------

    NR_KINDS = ("nr1", "nr2", "nr3")

    def perturb(self, base: LCN, ms=(1, 2, 4, 8), kinds=NR_KINDS,
                delta: float = 0.1, base_name: str = "",
                cjt_exact: Optional[str] = None, cjt_max_width: int = 12,
                max_tries: int = 20, verbosity: int = 0) -> Dict[int, LCN]:
        """
        Move a family-realizable, DAG-structured instance away from
        family-realizability by adding non-realizable sentences, one kind at a
        time in round-robin order over ``kinds``:

        * ``nr1`` -- non-root marginal: Type-1 ``P(l)`` with ``l`` a literal of
          an atom that has parents (realizable only on a root, lem:invariance i);
        * ``nr2`` -- mixture conditional: Type-2 ``P(l | psi)`` with ``l`` a
          literal of the child and ``psi`` a formula over its parents satisfied
          by at least two but not all parent configurations (it bounds a
          P(pa)-weighted mixture of rows, lem:invariance ii); needs >= 2
          parents;
        * ``nr3`` -- cross-family: Type-1 ``P(phi)`` over two atoms that share
          no family scope, with tau = False (no structure edges), so no family
          holds it and the compiled credal network ignores it.

        None of the kinds changes the structure graph or the LMC (checked by the
        tests), so the base instance's product witness -- which satisfies every
        sentence and every LMC assertion -- stays a witness: each new sentence
        gets the bounds ``[v - delta, v + delta]`` (clipped to [0, 1]) around its
        value ``v`` under the witness, and every perturbed instance is consistent
        by construction. ``delta`` controls how binding the new sentences are.

        Returns ``{m: LCN}`` for every ``m`` in ``ms``; the instances are
        NESTED (the one for ``m`` holds the first ``m`` sentences of a single
        drawn sequence), so a sweep over ``m`` changes nothing else. Each LCN
        carries ``nr_report`` (written as header comments by ``save``). With
        ``cjt_exact="structural"`` (or ``"certified"``) every returned instance
        must pass ``cjt_exactness_report`` (the reference stays exact); the
        sequence is redrawn up to ``max_tries`` times otherwise.
        """
        assert kinds and all(k in self.NR_KINDS for k in kinds), kinds
        assert cjt_exact in (None, "structural", "certified"), cjt_exact
        ms = sorted(set(int(m) for m in ms))
        assert ms and ms[0] >= 0
        fam = self._families_of(base)
        q = find_product_witness_scoped(
            base, restarts=40, seed=int(self.rng.randint(2 ** 31)),
            random_start=True)
        if q is not None:
            witness = dict(zip(base.atoms.keys(), q))
        else:
            # A dense (all-rows) base has no fully independent product witness
            # (its CPT rows differ), and on a sparse k-tree / DAG base the
            # random search can miss one; use the Bayesian-network witness
            # (rows pinned by a sentence at their interval midpoint, the
            # others at 1/2).
            tables = self._all_rows_tables(base, complete=False)
            if tables is None:
                raise ValueError("perturb: no product witness for the base "
                                 "instance")
            witness = self._BNWitness(base, tables)
        for _ in range(max_tries):
            seq = self._draw_nr_sequence(fam, witness, ms[-1], kinds, delta)
            if seq is None:
                raise ValueError(
                    f"perturb: kinds {kinds} cannot produce {ms[-1]} "
                    "non-realizable sentences on this instance")
            out = {m: self._with_extra_sentences(base, seq[:m], delta,
                                                 base_name) for m in ms}
            if cjt_exact is None:
                return out
            ok = True
            for m, lcn in out.items():
                rep = cjt_exactness_report(
                    lcn, max_width=cjt_max_width,
                    certify=(cjt_exact == "certified"))
                if not rep["exact"]:
                    ok = False
                    if verbosity > 0:
                        print(f"[perturb] m={m}: CJT gate failed "
                              f"({rep['reason']}); redrawing")
                    break
                lcn.cjt_report = rep
            if ok:
                return out
        raise RuntimeError(f"perturb: CJT gate failed {max_tries} times")

    @staticmethod
    def _families_of(lcn: LCN) -> Dict[str, List[str]]:
        """{atom: parent atoms} of a DAG-structured generator instance, read
        off its Type-2 sentences (psi atoms are the parents of the phi atom).
        Raises if a Type-1 sentence couples several atoms with tau = True (a
        multi-atom chain component)."""
        parents = {a: set() for a in lcn.atoms}
        for s in lcn.sentences.values():
            phi_atoms = set(s.phi_formula.atoms.values())
            if s.type == SentenceType.Type1:
                if s.tau and len(phi_atoms) > 1:
                    raise ValueError("perturb: the base instance must be "
                                     "DAG-structured (no multi-atom chain "
                                     "component)")
                continue
            if len(phi_atoms) != 1:
                raise ValueError("perturb: Type-2 sentences must condition a "
                                 "single child atom")
            (child,) = phi_atoms
            parents[child] |= set(s.psi_formula.atoms.values())
        return {a: sorted(p) for a, p in parents.items()}

    class _BNWitness:
        """A Bayesian-network witness of an ``all_rows`` instance: every CPT
        row at the midpoint of the intersection of its intervals, every root at
        the midpoint of its intervals' intersection. It satisfies every base
        sentence and, the instance being DAG-structured, the LMC (see
        ``_all_rows_tables``). Values of new formulas come from exact
        inference (pyAgrum LazyPropagation)."""

        def __init__(self, lcn: LCN, tables):
            import pyagrum as gum
            roots, rows, parents_of = tables
            def mid(ivs):
                return 0.5 * (max(lo for lo, _ in ivs)
                              + min(hi for _, hi in ivs))
            bn = gum.BayesNet("witness")
            for a in lcn.atoms:
                bn.add(gum.LabelizedVariable(a, a, 2))
            for x, pa in parents_of.items():
                for u in pa:
                    bn.addArc(u, x)
            for a in lcn.atoms:
                if a in parents_of:
                    pa = parents_of[a]
                    bn.cpt(a).fillWith(0.5)       # unpinned rows: 1/2
                    for cfg, ivs in rows[a].items():
                        p1 = mid(ivs)
                        bn.cpt(a)[dict(zip(pa, cfg))] = [1.0 - p1, p1]
                else:
                    p1 = mid(roots[a]) if a in roots else 0.5
                    bn.cpt(a).fillWith([1.0 - p1, p1])
            self.bn = bn

        def joint(self, atoms):
            """{assignment tuple over ``atoms``: probability}."""
            import itertools

            import pyagrum as gum
            ie = gum.LazyPropagation(self.bn)
            atoms = list(atoms)
            if len(atoms) == 1:
                ie.addTarget(atoms[0])
            else:
                ie.addJointTarget(set(atoms))
            ie.makeInference()
            pot = ie.posterior(atoms[0]) if len(atoms) == 1 else \
                ie.jointPosterior(set(atoms))
            out = {}
            for vals in itertools.product((0, 1), repeat=len(atoms)):
                out[vals] = float(pot[dict(zip(atoms, vals))])
            return out

    @staticmethod
    def _witness_value(formula, witness, given=None) -> float | None:
        """P(formula) (or P(formula | given)) under the witness: a product
        distribution (dict of marginals) or a ``_BNWitness``."""
        if not isinstance(witness, Generator._BNWitness):
            return Generator._product_value(formula, witness, given)
        atoms = sorted(set(formula.atoms.values())
                       | (set(given.atoms.values()) if given else set()))
        num = den = 0.0
        for vals, w in witness.joint(atoms).items():
            t = dict(zip(atoms, vals))
            if given is not None and not given.evaluate(
                    table={a: t[a] for a in given.atoms.values()}):
                continue
            den += w
            if formula.evaluate(table={a: t[a] for a in formula.atoms.values()}):
                num += w
        if given is None:
            return num
        return num / den if den > 1e-12 else None

    @staticmethod
    def _product_value(formula, witness, given=None) -> Optional[float]:
        """P(formula) (or P(formula | given)) under the product distribution
        with marginals ``witness``; None if P(given) = 0."""
        import itertools
        atoms = sorted(set(formula.atoms.values())
                       | (set(given.atoms.values()) if given else set()))
        num = den = 0.0
        for vals in itertools.product((0, 1), repeat=len(atoms)):
            t = dict(zip(atoms, vals))
            w = 1.0
            for a, v in t.items():
                w *= witness[a] if v else 1.0 - witness[a]
            if given is not None and not given.evaluate(
                    table={a: t[a] for a in given.atoms.values()}):
                continue
            den += w
            if formula.evaluate(table={a: t[a] for a in formula.atoms.values()}):
                num += w
        if given is None:
            return num
        return num / den if den > 1e-12 else None

    def _draw_nr_sequence(self, fam, witness, m, kinds, delta):
        """A list of ``m`` (kind, phi, psi, tau, lo, hi) tuples, round-robin over
        the applicable ``kinds``; None if no kind applies."""
        import itertools

        from lcn.core.model import Formula
        atoms = sorted(fam)
        nonroots = [a for a in atoms if fam[a]]
        multi = [a for a in atoms if len(fam[a]) >= 2]
        scopes = [set([a]) | set(fam[a]) for a in atoms]
        adj = {a: set() for a in atoms}
        for sc in scopes:
            for u, v in itertools.combinations(sorted(sc), 2):
                adj[u].add(v)
                adj[v].add(u)
        # pairs sharing no family scope; prefer distance 2 in the moral graph
        far = [(u, v) for u, v in itertools.combinations(atoms, 2)
               if v not in adj[u]]
        near = [(u, v) for (u, v) in far if adj[u] & adj[v]]
        pairs = near or far
        usable = [k for k in kinds
                  if (k == "nr1" and nonroots) or (k == "nr2" and multi)
                  or (k == "nr3" and pairs)]
        if not usable:
            return None
        lit = lambda a: (f"!{a}" if self.rng.uniform() < 0.3 else a)  # noqa: E731
        seq, seen, i, guard = [], set(), 0, 0
        while len(seq) < m and guard < 200 * max(1, m):
            guard += 1
            kind = usable[i % len(usable)]
            if kind == "nr1":
                x = nonroots[self.rng.randint(len(nonroots))]
                phi, psi, tau = lit(x), None, True
            elif kind == "nr2":
                x = multi[self.rng.randint(len(multi))]
                pa = list(fam[x])
                k = self.rng.randint(1, len(pa) + 1)
                chosen = [int(c[1:]) for c in
                          self.rng.choice(pa, size=k, replace=False)]
                psi = self._build_formula(chosen)
                f = Formula(label="tmp_psi", formula=psi)
                sat = sum(bool(f.evaluate(table={a: dict(zip(pa, v))[a]
                                                 for a in f.atoms.values()}))
                          for v in itertools.product((0, 1), repeat=len(pa)))
                if not 2 <= sat < 2 ** len(pa):
                    continue                    # pins one config, or is a tautology
                phi, tau = lit(x), True
            else:
                u, v = pairs[self.rng.randint(len(pairs))]
                phi = self._build_formula([int(u[1:]), int(v[1:])])
                psi, tau = None, False
            if (phi, psi) in seen:
                continue
            fphi = Formula(label="tmp_phi", formula=phi)
            fpsi = Formula(label="tmp_psi", formula=psi) if psi else None
            val = self._witness_value(fphi, witness, fpsi)
            if val is None:
                continue
            lo = np.floor(max(0.0, val - delta) * 1e6) / 1e6
            hi = np.ceil(min(1.0, val + delta) * 1e6) / 1e6
            seen.add((phi, psi))
            seq.append((kind, phi, psi, tau, float(lo), float(min(hi, 1.0))))
            i += 1
        return seq if len(seq) == m else None

    @staticmethod
    def _with_extra_sentences(base: LCN, extra, delta, base_name) -> LCN:
        """A fresh LCN with the base sentences plus ``extra``."""
        lcn = LCN()
        lcn.add_atoms([Atom(a) for a in base.atoms])
        for s in base.sentences.values():
            lcn.add_sentence(Sentence(label=s.label, phi=s.phi, psi=s.psi,
                                      lower=s.lower_prob, upper=s.upper_prob,
                                      tau=s.tau))
        labels = []
        for j, (kind, phi, psi, tau, lo, hi) in enumerate(extra):
            label = f"nr{j}"
            lcn.add_sentence(Sentence(label=label, phi=phi, psi=psi,
                                      lower=lo, upper=hi, tau=tau))
            labels.append(f"{label}:{kind}")
        lcn.nr_report = {"base": base_name, "m": len(extra), "delta": delta,
                         "kinds": sorted({e[0] for e in extra}),
                         "labels": labels}
        return lcn

    @staticmethod
    def save(lcn: LCN, file_name: str):
        """
        Save an LCN instance to a file using the .lcn format.

        Args:
            lcn: LCN
                The LCN instance to save.
            file_name: str
                Path to the output file.

        If the instance was accepted by the ``cjt_exact`` gate, its
        CredalJT-exactness report is written as ``#`` header comments (ignored
        by the parser), so every shipped file records why CredalJT is exact on
        it.
        """
        lcn.save_lcn(file_name)
        nr = getattr(lcn, "nr_report", None)
        if nr:
            header = [
                "# Perturbed family-realizable instance (Generator.perturb): "
                f"base={nr['base']}",
                f"#   nr_m={nr['m']} nr_delta={nr['delta']} "
                f"nr_kinds={','.join(nr['kinds']) or '-'}",
                "#   non-realizable sentences: "
                + (", ".join(nr["labels"]) or "-"),
            ]
            with open(file_name) as f:
                body = f.read()
            with open(file_name, "w") as f:
                f.write("\n".join(header) + "\n" + body)
        rep = getattr(lcn, "cjt_report", None)
        if not rep:
            return
        h3 = rep.get("h3") or {}
        header = [
            "# CredalJT exactness (no-evidence marginals): "
            + ("CERTIFIED EXACT" if rep.get("certified")
               else "structurally exact (H1-H4 hold; solves not certified "
                    "at generation time)"),
            f"#   junction tree: mode={rep.get('mode')}, "
            f"max cluster={rep.get('width')} atoms",
            "#   LMC triage: " + ", ".join(
                f"{k}={h3[k]}" for k in ("n", "entailed", "implied", "hosted",
                                         "relaxed", "widened") if k in h3),
        ]
        with open(file_name) as f:
            body = f.read()
        with open(file_name, "w") as f:
            f.write("\n".join(header) + "\n" + body)


# ----------------------------------------------------------------------
# Difficulty analysis (global-solver hardness of an LCN instance)
# ----------------------------------------------------------------------

def estimate_difficulty(lcn: LCN) -> dict:
    """
    Estimate how hard an LCN is for the global (SCIP) marginal solver.

    The global model adds, for each Local Markov assertion (X _||_ Y | S),
    exactly ``2 ** (|Y| + |S|)`` bilinear equality constraints -- the only
    source of nonconvexity, and the dominant driver of SCIP's branch-and-bound
    cost. This sums those counts over all assertions.

    Builds the primal/structure graphs and the Local Markov Condition as a side
    effect (quietly; those builders print progress). Safe to call on a freshly
    parsed LCN.

    Returns a dict with:
        num_assertions: number of Local Markov independence assertions.
        total_bilinear: sum over assertions of 2^(|Y|+|S|) (the model load).
        max_single:     the largest single 2^(|Y|+|S|) (0 if no assertions).
        predicted:      "easy" if total_bilinear <= EASY_TOTAL_CAP else "hard".
    """
    with contextlib.redirect_stdout(io.StringIO()):
        lcn.build_primal_graph()
        lcn.build_structure_graph()
        lcn.local_markov_condition()

    per = [2 ** (len(a.event2) + len(a.event3))
           for a in lcn.independencies.get_assertions()]
    total = sum(per)
    return {
        "num_assertions": len(per),
        "total_bilinear": total,
        "max_single": max(per, default=0),
        "predicted": "easy" if total <= EASY_TOTAL_CAP else "hard",
    }


def is_globally_easy(lcn: LCN, time_limit: float = 5.0, gap_tol: float = 0.0,
                     den_floor: float = 1e-6) -> bool:
    """
    Ground-truth easy check: run the SCIP global solver and report whether every
    singleton marginal certifies (proven optimal) within ``time_limit`` seconds
    per solve.

    Requires the optional SCIP CLI on PATH; if SCIP is unavailable this returns
    False (the instance cannot be *certified* easy without the global solver)
    rather than raising, so callers degrade gracefully.
    """
    # Imported lazily so the generator does not pull in the inference stack (or
    # require SCIP) unless this check is actually used.
    from lcn.inference.marginal.exact import ExactInference

    with contextlib.redirect_stdout(io.StringIO()):
        lcn.build_primal_graph()
        lcn.build_structure_graph()
        lcn.local_markov_condition()
        algo = ExactInference(lcn=lcn)
        try:
            algo.run(evidence={}, solver="scip", verbosity=0,
                     progress_bar=False, time_limit=time_limit,
                     gap_tol=gap_tol, den_floor=den_floor)
        except RuntimeError:
            return False  # SCIP binary not found

    if not algo.feasible or not algo.status:
        return False
    return all(rec['min'][2] == "confirmed" and rec['max'][2] == "confirmed"
               for rec in algo.status.values())


def cjt_exactness_report(lcn: LCN, max_width: int = 12,
                         certify: bool = False,
                         time_limit: float = 60.0,
                         cert_tol: float = 1e-4) -> dict:
    """
    Decide whether CredalJT (the junction-tree engine) is EXACT on ``lcn`` for
    the no-evidence marginal queries, in the sense of its exactness theorem.

    Structural part (cheap, no solve): build the query-independent junction tree
    CredalJT itself would build and check
      * H1 -- running intersection (checked explicitly, ``jt.rip``),
      * H2 -- every sentence is hosted by some cluster,
      * H3 -- every LMC assertion is discharged (separator-entailed, reduced and
        hosted, or implied by the ordered rows) with nothing relaxed,
      * H4 -- every atom lies in some cluster (no evidence),
    and that the largest cluster has at most ``max_width`` atoms (so the cluster
    program is genuinely smaller than the 2^n joint).

    Certified part (``certify=True``, needs SCIP): additionally solve every
    marginal with CredalJT/SCIP under ``time_limit`` seconds per solve and
    require every endpoint to be certified (proven optimal, or primal/dual
    bounds within ``cert_tol``).

    Returns a dict with keys: structural (bool), certified (bool or None when not
    requested), exact (structural and certified-if-requested), width, mode,
    h3, reason, and -- when certified -- marginals {atom: (lo, hi)}.
    Never raises: any failure is reported as not exact with a reason.
    """
    from lcn.inference.marginal.cn import cjt as jn
    from lcn.inference.marginal.cn.vertices import CredalNetworkVertices

    rep = {"structural": False, "certified": None, "exact": False,
           "width": None, "mode": None, "h3": None, "reason": ""}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if lcn.primal_graph is None:
                lcn.build_primal_graph()
            if lcn.structure_graph is None:
                lcn.build_structure_graph()
            if lcn.independencies is None:
                lcn.local_markov_condition()
            cnv = CredalNetworkVertices.from_lcn(
                lcn, method="linear", solve_families=False,
                enumerate_vertices=False, cache=False, verbosity=0)
            jt, _sbh, _lbh, _qc, over, fallback = jn._build_jt_and_hosts(
                cnv, None, {}, max_width)
    except Exception as exc:  # noqa: BLE001 -- generator gate never raises
        rep["reason"] = f"build failed: {type(exc).__name__}: {exc}"
        return rep

    rep["width"] = jt.max_cluster_size()
    rep["h3"] = dict(getattr(jt, "h3", {}) or {})
    rep["mode"] = rep["h3"].get("mode")
    if over:
        rep["reason"] = f"width {rep['width']} exceeds budget {max_width}"
        return rep
    if fallback:
        rep["reason"] = "a sentence has no host cluster (H2 fails)"
        return rep
    if not getattr(jt, "rip", False):
        rep["reason"] = "the cluster tree violates running intersection (H1)"
        return rep
    if not rep["h3"].get("holds", False):
        rep["reason"] = "an LMC assertion could only be relaxed (H3 fails)"
        return rep
    atoms = {a for ats in cnv.cn.node_atoms.values() for a in ats}
    if any(jt.host([a]) is None for a in atoms):
        rep["reason"] = "an atom has no host cluster (H4 fails)"
        return rep
    rep["structural"] = True

    if not certify:
        rep["exact"] = True
        return rep

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            eng = jn.CredalJT(cnv)
            eng.run(evidence={}, solver="scip", max_cluster_atoms=max_width,
                    time_limit=time_limit, cert_tol=cert_tol, verbosity=0)
    except Exception as exc:  # noqa: BLE001
        rep["certified"] = False
        rep["reason"] = f"CredalJT solve failed: {type(exc).__name__}: {exc}"
        return rep
    rep["certified"] = bool(eng.certified)
    rep["exact"] = bool(eng.exact)
    rep["marginals"] = dict(eng.singleton_marginals)
    if not rep["certified"]:
        n_unc = sum(1 for st in eng.solve_status if not st["certified"])
        rep["reason"] = (f"{n_unc}/{len(eng.solve_status)} endpoints not "
                         f"certified within {time_limit}s")
    return rep


if __name__ == "__main__":

    gen = Generator(seed=42)

    for graph_type in ["random", "dag", "polytree", "tree", "chain"]:
        print(f"\n{'='*60}")
        print(f"Generating {graph_type} LCNs (5 variables, 2 instances)")
        print(f"{'='*60}")
        instances = gen.generate(
            num_vars=10,
            graph_type=graph_type,
            num_instances=2,
            max_vars_per_sentence=4,
            num_extras=2,
            epsilon=0.3,
            verbosity=1,
        )
        for i, lcn in enumerate(instances):
            print(f"\n--- {graph_type} instance {i+1} ---")
            print(lcn)
            fname = f"/tmp/lcn_{graph_type}_{i+1}.lcn"
            gen.save(lcn, fname)
            print(f"Saved to {fname}")

    # Easy instances (designed for fast SCIP global certification).
    print(f"\n{'='*60}")
    print("Generating EASY LCNs")
    print(f"{'='*60}")
    for strategy, kw in [("linear", {"coverage": 1.0}),
                         ("sparse", {"core": 3})]:
        print(f"--- strategy={strategy} {kw} ---")
        for n in [5, 8, 10]:
            easy = gen.generate_easy(num_vars=n, num_instances=1,
                                     strategy=strategy, epsilon=0.4,
                                     verbosity=0, **kw)
            for lcn in easy:
                d = estimate_difficulty(lcn)
                print(f"  {strategy} n={n}: assertions={d['num_assertions']} "
                      f"total_bilinear={d['total_bilinear']} "
                      f"max_single={d['max_single']} predicted={d['predicted']}")
