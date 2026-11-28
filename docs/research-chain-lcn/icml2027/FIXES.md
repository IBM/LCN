# Revision plan for the ICML 2027 submission

This plan fixes every Critical and Major issue in `REVIEW.md` and groups the Minor ones. IDs (`C1`, `M3`, `m7`, …) refer to `REVIEW.md`. Items marked **[ICLR]** were also raised by the ICLR 2027 reviewers (`../iclr2027/reviews.md`) and are still unresolved.

**Effort:** S ≤ 1 day · M 1–3 days · L 1–2 weeks; ⏱ = cluster compute.

## Strategy (decisions that shape everything else)

1. **Make CJT the single headline contribution.** Present compilation as a secondary, honestly scoped route. Compress the three CN algorithms in the body to one paragraph plus a single-column table, and drop "three algorithms" from the contribution list (M4, M10).
2. **Scope every claim to what is proved and measured.**
   - CJT's exactness does not need factorization, so it can keep the chain-graph scope, but only once compound instances are evaluated (C3).
   - The compilation guarantees are restated for **DAG-structured** LCNs (factorizing and product-Markov by Lemma 4), plus compound LCNs under a new checkable sufficient condition (C3-b).
   - "Treewidth cost" becomes "the width of the tree CJT builds", with a proven bound for DAG-structured LCNs (M1).
3. **Replace the degenerate benchmarks.** Use dense interval CPTs, a treewidth sweep, nonconvex non-realizable instances at scale, evidence, compound components and the full realistic collection. Validate the reference independently (C2, C3, M5).

If the new experiments cannot be finished in time, the fallback is the honest re-scoping alone: retitle around DAG-structured LCNs, mark the evidence and chain-graph results as theory-only, and remove every claim C2/C3 refutes. Expect the score to stay around 2–3 in that case.

---

## Phase 0 — Blocking text fixes (do first; no new results needed)

### C1. Page limit and resubmission artifacts — S
- Delete the "Note on this revision" paragraph (main.tex l.542).
- Delete the bug-history parenthetical (l.1261–1265).
- Grep for other leftovers ("earlier version", "revision", "submitted version", "(new)", "rebuttal") and remove them.
- Bring the body to ≤ 8 pages with the page-budget plan at the end of this file.
- **Accept when:** `end-of-main` resolves to page ≤ 8 in `main.aux`, and the grep for leftovers is empty.

### M3. Remove overclaims and contradictions — S
- **Abstract:**
  - replace "certifies every endpoint on trees, polytrees and 3-trees" with a statement that reports the LP/nonconvex split and the new benchmarks (after C2);
  - replace "the compiled methods match … within seconds" with per-method claims: IVBP is exact on polytrees; CDVE is inner; CVE is exact but runs out of memory on 3-trees;
  - replace "remain sound but loosen" with "CVE (and IVBP on polytree compilations) is provably outer on DAG-structured LCNs; ARIEL is tighter but unguaranteed".
- **Intro (l.129):** "match them at a fraction of the cost" must name IVBP/CDVE.
- **Summary (l.495):**
  - delete "CDVE and IVBP reach the exact bounds" for loopy sets;
  - state ARIEL's ~10× accuracy advantage off-class **[ICLR]**.
- **l.492:** "As predicted, CVE, CVE_ε and CDVE return the same intervals" → "In our runs, … coincide (no result predicts this for CDVE)".
- **"characterize the family-realizable LCNs …":** say "characterize realizable *sentences* (Lemma `lem:invariance`) and give sufficient conditions for P_SE = D_LCN".
- **"the global solver, not the formulation, is what makes the bounds trustworthy":** restrict to the nonconvex sets.
- **"Exact inference has so far required … all 2^n joint states":** qualify with the multilinear and factorized formulations (with M4).
- **Accept when:** every sentence in the abstract, intro, Summary and Conclusion maps to a theorem or a table cell. Check this with a claim-to-evidence table kept in this file (append it when done).

### M8. Fully specify D_LCN — S
- Define de_P explicitly in §2.2 (one line) and in App. A.3, matching `lcn/core/model.py::lcn_descendants`: Y ∈ de_P(X) iff some directed path X ⇝ Y in G_P has no intermediate node in pa_P(X).
- State that formula nodes are created **per sentence occurrence**, never shared, and add the shared-node counterexample to Lemma 4 as a remark.
- Replace "LMC(LCN) coincides with LMC(C)" (l.229, `rem:posclosure`, the App. E intro) with "the two are equivalent for strictly positive distributions (up to symmetry and semi-graphoid closure)". Add the C−D−E, E→F example as a footnote.
- **Accept when:** grep shows de_P defined before its first use. Lemma 4's proof cites the definition, not the code.

### Theorem-statement fixes (m3, m5, m6, m7, M5-part) — S
- **Thm 1 (`thm:cjt`), last sentence:** "Without H1, H2 and the second half of H3, the program's values are still outer bounds, provided H4 and the first half of H3 hold". Add that CJT's *output* falls back to an uncertified local solve when H2 fails.
- **Thm 2 (`thm:cjt-size`):**
  - state "#clusters ≤ m";
  - "suffice" instead of "are independent";
  - count the Charnes–Cooper rows y ≤ r and r ≥ 1;
  - relaxation imposes ≤ |Y_in| ≤ n consequences.
- **`rem:ipoptinner`:** "inner only when H1–H3 hold".
- **Prop. 3 (`prop:cn-guarantees`):** state that P̄ is over D_LCN for the outer clause and over D_SE for the compiled-set clauses.
- **Accept when:** the statements match the proofs line by line. Re-check with the R3/R4 per-result tables in `REVIEW.md`.

---

## Phase 1 — Code and theory fixes

### M2. Make CVE and IVBP numerically sound under strong evidence — M
- **CVE** (`lcn/inference/marginal/cn/pair_potentials.py`):
  - replace the dedup `np.round(N, 15)` (l.263) with an exact or relative duplicate test (hash of rows rescaled per coordinate);
  - make the rank cut in `hull_vertices` (`_HULL_RANK_TOL`, l.340/372) scale-aware: rescale each coordinate to max 1 before the SVD, or skip the rank reduction and use the LP vertex test `_lp_hull_vertices`;
  - use qhull with `QJ` or add a verification pass (m8);
  - any tolerance-based *removal* must become a *keep*.
- **IVBP** (`ivbp.py::_reduce`, l.79):
  - replace `np.round(M, 12)` with a relative merge that never rounds a positive entry to 0;
  - keep messages in log or relatively scaled form;
  - `exact` is True only if no merge changed a support.
- **Text:** rewrite the "Numerical tolerances" paragraph (App. F, l.3172–3190) and the `lem:cover`(2) parenthetical. Either the fallbacks are now provably keep-only, or the theorems state "exact in exact arithmetic; floating-point implementation verified against CDVE as below".
- **Regression tests:** add `/tmp/icmlreview/r5/star3.lcn` (80 aligned evidence atoms; truth P(A|e) = [0.04993, 0.92443]) and the 3-node 1e-14 CN to `examples/` with tests in `tests/`.
- **Runtime guard:** in `experiments/analyze_results.py`, flag any CVE/IVBP interval that does not contain the CDVE interval of the same instance. That is a certificate of this bug.
- **Accept when:**
  - CVE and IVBP return [0.04993, 0.92443] on star3;
  - IVBP returns the true [0.5, 0.667] on the 1e-14 CN;
  - the existing test suite (`uv run pytest tests/`) passes;
  - the guard reports zero cases on every set in Phase 2.

### M1. Bound the built width by the treewidth (DAG-structured LCNs) — M (theory) + S (code)
- **Code** (`lcn/inference/marginal/cn/cjt.py`, l.148): replace `nx.lexicographical_topological_sort` with greedy **min-fill restricted to the current sinks** (reverse topological elimination that, at each step, eliminates the sink with minimum fill). Prop. 4 already allows any reverse topological order.
- **Theory:**
  - prove w_ordered ≤ the minimum induced width over reverse topological orders;
  - relate that to the moral treewidth for DAG-structured LCNs (it equals treewidth when some optimal elimination order is reverse-topological). Otherwise report it as the "topological treewidth";
  - restate Thm 2 and the §3 title accordingly: "Exact LCN inference at topological-width cost".
- **Hybrid triage for compound LCNs:** use ordered rows on the DAG part and `reduce_assertion` only for the assertions that split a compound node, instead of rejecting the ordered tree globally (`_triage_ordered` l.1100, `_triage_lmc` l.1173, candidate selection ~l.1302–1316).
- **Regression tests:** add R3's ladder (`/tmp/icmlreview/r3/ladder2_k*.lcn`) and collider (`coll_k*.lcn`) instances. The width must be independent of atom names, and the collider must not collapse to one cluster.
- **Experiments:** report the moral treewidth next to the built w in `tab:reference`.
- **Accept when:**
  - ladder width is 4 under both namings;
  - the collider-plus-compound width is O(treewidth) at n = 7…17 with no relaxation;
  - the new bound is stated and proved in App. B.4.

### C3 (b). A checkable sufficient condition for "factorizing" — M
- **Theory:** prove a sufficient condition, for example:
  - (a) DAG-structured (already Lemma 4); or
  - (b) every compound-component atom X has N_X = ∅ in the LMC; or
  - (c) every member of D_LCN is strictly positive (an ε-margin certified by an LP lower bound on every atom configuration).

  Add R4's counterexample (`/tmp/icmlreview/r4/nonfact_fr.lcn`: Z→Y→{C,D}, P(C|Z=1) is [0, 1] in D_LCN but [0.3, 0.7] from CVE) to `sec:fr-counter`. Add a minimal DAG counterexample that isolates full realizability (a non-root marginal), so that "each hypothesis is needed" is shown hypothesis by hypothesis (R4 M4).
- **Code:** `realizability.py::realizability_report` must return `factorizing: True|unknown`. It is True only under the proven condition. The compile step must warn, and every exactness or outer claim must be gated on it.
- **Running example:** Fig. 1 `alarm.lcn` is non-factorizing. Either replace it with a factorizing example, or state the caveat in §4.1 and use it to illustrate the gap (with M9).
- **Accept when:**
  - the condition is proved;
  - the counterexample is added to `examples/` with a test;
  - `realizability_report(nonfact_fr)` returns `factorizing: unknown`.

---

## Phase 2 — New and corrected experiments

**Generator source for new realistic chain-graph LCNs.** The separate git repository `/Users/radu/git/IBM/lcn_chain_graph` (a sibling of `LCN/`, at commit `689d5bd`) contains the problem generators used in the experimental evaluation. When designing the Phase 2 experiments, use it to generate new "realistic" chain-graph LCNs with three properties:
- they are **not** family-realizable;
- CJT (SCIP) can still solve them, so the reference stays certified;
- their size can be controlled.

It has its own `uv` environment (`uv sync`; CLI `uv run lcn-chain-graph …`, see its `HOWTO.md` §7). Families and size controls:

| Family | Size control |
|---|---|
| `maintenance_escalation` | `num_stages` |
| `alarm_cascade` | `num_sites` (fixed local site component) |
| `clinic_referral_chain` | `num_stages`, `team_size` |
| `wildfire_evacuation_chain` | `num_zones` (fixed local zone component) |
| `specialist_board_chain` | `num_stages`, `board_size` (wide board component) |
| `alarm_response`, `clinic_triage` | fixed |
| `supreme_court_judicial_power` (`_smoke`, `_dual_source_credal`) | `variant`, `parameter_source` |

The "local component", "team" and "board" families carry multi-atom chain components, which is exactly what C3 (a) needs. `benchmark_scaling_directions` (the realistic `bsd` instances) is one of its suites (`export-lcn-benchmark --suite-id …`).

Generate with `generate-family <id> --instance-parameter k=v --seed S`. Check each instance with `structural-report` (chain-graph status, component sizes, width proxy) and `verify-problem`. Then confirm on the LCN side that it is non-realizable (`realizability_report`) and that CJT certifies it (`run_algorithm.py --run cjt_scip`).

It is the natural source for:
- C2 (b): non-realizable sets at scale (sweep `num_stages`, `num_sites` or `num_zones`);
- C2 (c): more realistic instances beyond the 26;
- C3 (a): compound components (sweep `team_size` and `board_size` to control the component width);
- M5: reference validation off the realizable class.

Record the generator commit, family, parameters and seed with every generated set.

All runs use the existing pipeline:
- `experiments/run_experiment.py --runs … --input-dir …`;
- `experiments/analyze_results.py --reference cjt_scip`;
- `experiments/plot_results.py`;
- the generators `lcn/benchmarks/gen_{trees,polytrees,ktrees,dags,nonrealizable}.py`;
- regenerated artifacts via `phase0/make_exp_artifacts.py` (copy it to `icml2027/` and drop the "ICLR" label).

### C2 (a). Non-degenerate family-realizable benchmarks — M + ⏱
- **Generator:** add an option to `lcn/benchmarks/generator.py` (e.g. `rows="all"`) that puts an R2 interval sentence on **every** parent configuration of every atom, so the instances remain fully realizable. Expose it as `--all-rows` in the `gen_*` CLIs. The default stays unchanged so that the RNG stream is preserved.
- **Regenerate** `{tree,polytree,ktree,dag}_{small,large}_fr_dense` (seed 42, ε = 0.3).
- **Sanity baselines:** add the vacuous [0, 1] answer and the independent product at interval midpoints to `analyze_results.py`.
- **Metrics:** report the reference-width distribution (median and IQR, fraction ≥ 0.8) for every set, plus width-normalized MAE.
- **Accept when:** median reference width ≤ 0.5 on the dense sets, and the vacuous baseline's MAE is reported alongside every method.

### C2 (b). Treewidth sweep and genuinely nonconvex sets at scale — L + ⏱
- **ktree sweep:** k ∈ {1,…,6} at n ∈ {20, 50} (`gen_ktrees.py --k`).
- **DAG width sweep:** `gen_dags.py --family-realizable --max-treewidth {4,5,6}`.
- **Almost-realizable sets at n ∈ {50, 100}:** `gen_nonrealizable.py` on dense bases, m ∈ {0, 2, 8, 16}.
- **Report** CJT's certification rate and time against w, the moral treewidth and the number of nonlinear rows (from `tab:reference`). Separate the LP-type instances from the nonconvex ones in every headline number.
- **Accept when:** the abstract's scalability claim is stated over nonconvex, non-realizable instances, with the number and n of instances that are fully certified.

### C2 (c). Report the full realistic collection — S + ⏱
- Include the nine judicial models (0% certified) and the three inconsistent chains (proven infeasible) in `tab:summary` and the body, not only in App. I.8.
- Run the 2^n program and CJT on them, and on `alarm`, with a long per-solve budget (see M7). Try a second global solver if available (Gurobi nonconvex / BARON / Couenne, with M6).
- Add `examples/smokers.lcn` and `factual.lcn` (LCNs from prior work).
- Document the provenance of the application LCNs. Replace the timeout-tolerant consistency oracle in `benchmarks/real/make_consistent.py` with a certified check (CJT with SCIP, infeasible ⇔ inconsistent) (m15).
- **Accept when:** the realistic-set certification rate is reported over all 26 instances (14 + 12), and the body states the exclusion criteria.

### C3 (a). Evidence and compound components — M + ⏱
- **Evidence:** rerun every set with `run_experiment.py --evidence-atoms K --evidence-seed 0` for K ∈ {1, 3, ⌈0.1·n⌉}. Report per K:
  - CJT certification;
  - how often H4 fails;
  - the augmented-route usage and its certification;
  - how often P̄(e) = 0 gives a vacuous answer;
  - all compiled methods.

  Include an "aligned evidence" stress set (many children observed in the same direction) to exercise the M2 fix.
- **Compound components:** generate a chain-graph set with τ = True multi-atom sentences, giving undirected components of size 2–4. Use a new generator topology, or perturb the DAG bases with `Generator.perturb`-style τ = True sentences. Include smokers, new3, `ivbp_compound_*` and `fr_counter_*`. Report:
  - CJT's triage outcome (ordered / min-fill / hybrid / relaxed), the width and certification;
  - `inexact_rows`;
  - the factorizing flag from C3 (b);
  - the outer gap of the CN route.
- **Accept when:** every claim "under evidence" and "chain-graph" in the paper cites a table from this item.

### M5. Independent validation of the reference — M + ⏱
- On every fully realizable set (where CVE is exact by Prop. 2 and Thm `thm:cve`), score CJT against CVE as a **second reference**. Check that every uncertified SCIP dual bound lies on the correct side of CVE's value, and report the gap distribution of the uncertified endpoints.
- List every non-outer CVE atom (nr_dag 0.1%; dag n=20, m=0: 0.5%) and every guarantee violation over 1e-4 (the three of 2.2e-4). For each, re-solve with tighter SCIP feasibility tolerances (`numerics/feastol` 1e-9) and **post-verify** the primal point against the LCN constraints in exact rational arithmetic, then attribute it: SCIP tolerance, LP tolerance, or a bug. Fix bugs; report tolerance-level cases with a single consistent "exact up to τ" statement (m1).
- Cross-check CJT against the 2^n program with a long budget on all `nr_*` instances with n ≤ 10.
- Flag compiled-method answers on inconsistent LCNs (D_LCN = ∅). Make CVE, IVBP and CDVE report "inconsistent" when the compile step's global feasibility check fails, or state the limitation.
- **Accept when:** zero unexplained violations, and the reference's agreement rate with CVE and the 2^n program is in the body.

### M6. Stronger baselines — M + ⏱
- **pyAgrum baselines** (already a dependency), on the compiled `.cn` via `credal_network.py`:
  - L2U/GL2U: `gum.CNLoopyPropagation`;
  - Monte-Carlo vertex sampling: `gum.CNMonteCarloSampling`.

  Register them in `experiments/runs.py`.
- **Exact factorized multilinear/MILP credal baseline** (de Campos & Cozman) on the DAG-structured sets, with SCIP and, if licensed, Gurobi nonconvex.
- **The joint 2^n program with CJT's ordered rows**, an ablation that separates "2^n variables" from "redundant LMC system" (`lcn/inference/marginal/exact.py`, a new option).
- **ARIEL:** report convergence, and run `ariel_it20` and an iteration sweep (m14).
- **Accept when:** each baseline appears in `tab:summary` or the appendix, with its time and accuracy.

### M7. Budget disclosure and statistics — S (+ ⏱ for reruns)
- **Disclose** in App. I.1 and the §5 setup sentence: each endpoint solve gets 0.9·3600/(2n) s (`experiments/run_algorithm.py::per_solve_limit`, l.232–245).
- **Rerun** the uncertified CJT endpoints and the exact-joint runs at n ≤ 10 with a fixed per-solve limit (e.g. 1800 s), and plot certification against the per-solve budget.
- **Statistics:**
  - per-instance bootstrap 95% CIs (instance as the unit, not the atom);
  - cactus plots for time;
  - paired Wilcoxon tests on common solved subsets;
  - mark survivor-only medians (e.g. CVE at dag n=100: 2/10);
  - one statistic (median) everywhere, or both.
- Put "median 19 s at m=0 → 168 s at m=8" in a table, or delete it.
- Explain or rerun the 100× dag_small and dag_large n=10 discrepancy (0.96 vs 91.7 s).
- **Hardware:** state the CPU model and node type; rerun `real` on the cluster for comparable times (m13).
- **Sweeps:** CVE_ε for ε ∈ {0.01, 0.1, 1}; CDVE R ∈ {0, 8} (`cdve_r0`) (m14).
- **Width ratio:** use the median of the ratios, or the ratio of the summed widths (m12).
- **Accept when:** every table cell with 10 instances carries a CI, and the per-solve limit is in the paper.

---

## Phase 3 — Positioning, structure and presentation

### M4. Novelty and related work — M **[ICLR]**
- **Rewrite Related Work** as three paragraphs:
  1. **Sparsity lifts:** the junction-tree / Vorob'ev theorem, correlative-sparsity SOS and moment hierarchies (Waki et al. 2006; Lasserre 2006), treewidth LP lifts (Bienstock & Muñoz 2018), chordal decomposition. State that CJT's reconstruction step is this classical result, and that the new parts are the LMC triage (exact reduction, ordered rows, separation by Z), non-local sentence hosting, and the exact Charnes–Cooper conditional form.
  2. **Credal-network and probabilistic-logic inference:**
     - de Campos & Cozman 2004/2005/2007 (multilinear / integer programming);
     - Cozman, de Campos & da Rocha 2008 (probabilistic logic with independence);
     - PSAT (Nilsson 1986; Georgakopoulos et al. 1988; Hansen & Jaumard);
     - Andersen & Hooker 1994; van der Gaag 1990;
     - Cozman IJAR 2024; Cozman et al. ISIPTA 2025 (LCN cycles and multilinear programs).
  3. **CN algorithms and specification:**
     - Cano, Delgado & Moral 1993; Cano & Moral 2002; da Rocha & Cozman 2002/2003 (convex-set propagation, precursors of IVBP);
     - Cano et al. 2007 (hill climbing, precursor of CDVE);
     - Antonucci & Zaffalon 2008 (separate vs. extensive specification; the auxiliary-node construction for mixture rows);
     - CREPO (benchmarks).
- **Per method in §4.3:** one "what is new" clause (compound nodes, evidence handling, transfer to D_LCN). Otherwise call them "existing algorithms run on the compiled network".
- **Family realizability:** state that a fully realizable DAG LCN is a separately specified CN, and that the contribution is the exact characterization (`lem:invariance`) and the gap analysis.
- **Optional, strengthens the paper:** implement the Antonucci–Zaffalon auxiliary-node construction for nr2 (mixture) sentences and measure how much of the nr2 gap it closes.
- **Verify** every citation recalled from memory in `REVIEW.md` (volume and pages) before adding it to `ref.bib`. Normalize the bibliography format (m20) **[ICLR]**.
- **Accept when:** every essential reference in `REVIEW.md` is cited and discussed, and the contribution list states exactly what is new.

### M9. A self-contained body, notation, figures — M **[ICLR]**
- **Inline definitions:** one-line definitions in the body of
  - g_s;
  - K_{v,π};
  - conditional bounds;
  - "outer/inner" (move before l.304);
  - N_v;
  - d-separation.

  Drop "no box fallback" from Prop. 2 (state it for single-atom children or DAG structure; the compound case goes to the appendix).
- **Numbering:** restate appendix results under their body numbers ("Theorem 1 (restated)"), so that Thm 1 is not also Thm 3.
- **Notation:**
  - rename the read-off map r_a;
  - write "constraint" for program rows and "row" only for CPT rows;
  - rename the example atoms (lower-case, or X1–X5), and rename the example (it collides with the `alarm` benchmark);
  - write N_v for elimination cliques versus bold N_X for non-descendants;
  - use M (not m) for the number of added sentences;
  - unify the parent notations.
- **Running example:** show the maximal-clique tree (or explain the subsumed clusters, m4). Add one line in §4.2 with CJT's and CVE's intervals on the example and the non-realizable sentences responsible.
- **Figures:**
  - redraw Fig. 1/2 as TikZ (vector);
  - regenerate Fig. 3 at its final size (~7 × 2 in, ≥ 7 pt fonts) with a symlog y-axis in (a), one line-style code across all figures, separable colours, error bands, and markers for partial coverage.
- **Tables:**
  - Table 2: split MAE and time; certification rates in their own row; superscripts explained in the header; 1e-4 precision visible.
  - Table 1: add a CJT row; make it single-column with explicit cost bounds (m8, m9).
- **Algorithm box:** a compact CJT algorithm box in §3, as a formal algorithm specification **[ICLR]**.
- **Appendix:**
  - remove code identifiers, file paths and bug history (move them to the supplementary README);
  - delete the duplicated CN background (App. F §F.1–F.3);
  - add a one-page appendix roadmap built from the dependency map;
  - merge the per-size tables into multi-panel tables, or move them to CSVs in the supplement (R1 M10).
- **Accept when:** a reader can follow §2–§4 with no appendix reference needed for a definition (count: zero appendix-only symbols used in the body).

### M10. Focus and ICML relevance — S–M
- **Restructure the body:**
  - §3 CJT, the main contribution, with the algorithm box, the width bound and an example;
  - §4 compilation, shortened to about 1 page: Prop. 1, the realizability definition, Prop. 2 and one guarantees table;
  - §5 experiments organized by claim;
  - the counterexample zoo and the algorithm details go to the appendix.
- **Motivation:** open with a concrete use case where bounds rather than point values matter, e.g. a neuro-symbolic pipeline with learned rule-confidence intervals, or the running example with semantics. Say who consumes LCN inference.
- **Accept when:** the introduction has one concrete ML-facing example, and the contributions list has at most three items.
- **Alternative, not recommended for this cycle:** split the paper into a CJT paper (ICML/UAI) and a compilation/realizability paper (IJAR/ISIPTA).

---

## Minor issues (grouped)

| ID | Fix | Effort |
|---|---|---|
| m1 | One tolerance statement ("exact up to τ = 1e-4 primal–dual, SCIP feastol 1e-6"), used consistently; MAE thresholds no tighter than τ | S |
| m2 | App. C (l.1641–1647): the Charnes–Cooper region is unbounded when min P(e) = 0; add r ≤ 1/ℓ_e when a positive ℓ_e is known (`lcn/inference/marginal/cn/cjt.py`, `model.cc_bounds`) | S |
| m3, m5, m6, m7 | Theorem statements (Phase 0) | S |
| m4 | Prune subsumed root leaves too, or delete the leaf-pruning provision; recount the example program | S |
| m8 | FPTAS: odds-symmetric statement and proof; explicit degree ≈ 2d^{w*+1}; hull-reduction cost and doubly exponential input size in Table 1 and `thm:cve-cplx`; qhull `QJ` | M |
| m9 | Record widened single-atom fallbacks in `CredalNetwork.inexact_rows`; state the 1e-7 inner-side tolerance on the row polytopes | S |
| m10 | Complete the Gap B description (cross-family LMC from part of a compound parent); prove or soften "no finite CN represents" (`lmc_path`) | S |
| m11 | Fix the six text/table mismatches listed in `REVIEW.md` | S |
| m12–m14 | Width-ratio statistic, hardware, parameter sweeps (with M7) | S |
| m15 | Provenance of the realistic set and a certified consistency check (with C2 (c)) | S |
| m16 | Title, e.g. "Credal Junction Trees: Exact Inference for Logical Credal Networks at Topological-Width Cost"; §4 title "Credal-Network Compilation" | S |
| m17 | Expand acronyms once (ARIEL, FPTAS, 2U/L2U/GL2U); define H1–H4 before use; rewrite the telegraphic l.148, 229, 387, 420 | S |
| m18 | Consistent CJT styling and "algorithm" vs. "engine"; list-format §4.3; number the CJT program's constraint families (a)–(d); Impact Statement "none of which" | S |
| m19 | Typos: `lem:vertexprod` "a"→h; CDVE compound-node output wording; §4.3 "every query-free potential" (input potentials excepted) | S |
| m20 | Bibliography: cite the uncited relevant entries; normalize the formatting **[ICLR]** | S |

---

## Cross-check against the ICLR 2027 reviews

| ICLR concern (reviewer) | Status in this submission | Covered by |
|---|---|---|
| Methodological novelty limited; CVE/IBP/CD close to existing techniques (A2AT, c7e5, JNVR) | Unresolved | M4, M10 |
| ARIEL more accurate on realistic instances; approximations don't generalize (A2AT, c7e5) | Unresolved; omitted from the abstract | M3, C2 (c) |
| CJT relies on ipopt; certification unclear (A2AT, c7e5) | Resolved (SCIP plus certificates), but the per-solve budget is undisclosed | M7, M5 |
| How often the CJT assumptions hold in practice (A2AT) | Reported (always ordered), but only on DAGs | C3 (a), M1 |
| CVE pruning and IBP exactness proofs questioned (A2AT, c7e5) | Proofs now correct in exact arithmetic; a numerical tolerance bug was found | M2 |
| Strong extension vs. factorizing set conflated (A2AT, c7e5) | Resolved (P_SE vs. D_SE, Lemma `lem:hull`); the factorizing hypothesis for compound LCNs is now the gap | C3 (b) |
| Controlled non-realizable experiments; isolate relaxation error (c7e5) | Resolved (almost-realizable sets), but n ≤ 20 | C2 (b) |
| Treewidth capped at 3; does it scale with treewidth? (JNVR) | **Unresolved** | C2 (b), M1 |
| Arithmetic circuits / determinism (JNVR) | Partly addressed in Related Work | M4 (keep, shorten) |
| No formal algorithm in the main text (JNVR) | **Unresolved** | M9 (CJT algorithm box) |
| Notation drift; undefined notation (JNVR) | Partly; new overloads found | M9, m17 |
| Inconsistent reference formatting; VE/RIP attribution (JNVR) | VE fixed; formatting unchecked | m20 |
| IBP name collision (JNVR) | Resolved (IVBP) | — |

---

## Page-budget plan (body ≤ 8 pages)

The body currently runs 8.65 pages (`end-of-main` on p. 9; about 1.3 columns over). Target: 7.9 pages.

| Change | Δ pages |
|---|---|
| §4.3: one paragraph plus a single-column Table 1 (with a CJT row); the algorithm details go to the appendix (M4, M10) | −0.50 |
| §5: one short paragraph per claim, numbers kept in the tables; merge Summary into the Conclusion | −0.45 |
| Fig. 2 (credal network + local set) and Example 3 to the appendix; one sentence remains | −0.25 |
| §2.3: chain-graph and positivity detail to App. A.4; keep the definitions the body uses | −0.20 |
| CJT triage paragraph (l.278–292) compressed; the details are in the algorithm box | −0.15 |
| Related Work: shorten the arithmetic-circuit discussion | −0.10 |
| **Savings** | **−1.65** |
| Inline definitions (g_s, K_{v,π}, outer/inner, conditional bounds) (M9) | +0.15 |
| CJT algorithm box (M9) | +0.25 |
| Width-bound statement (M1) and factorizing condition (C3 (b)) | +0.10 |
| New experiment results (evidence, compound, dense, treewidth sweep), replacing the current paragraphs, plus one new figure panel | +0.35 |
| Positioning sentences in Related Work (M4) | +0.15 |
| **Additions** | **+1.00** |
| **Net** | **−0.65 → about 8.0 pages** |

There is no margin, so if the body still overflows, move the almost-realizable ablation by kind to the appendix (−0.1) and compress Fig. 3 to two panels (−0.15).

## Execution order

1. **Phase 0** (C1, M3, M8, theorem statements): about 2 days. After this the paper is honest and format-compliant.
2. **Phase 1 code** (M2, M1 code, C3 (b) code), with tests: about 1 week. These must land before any Phase 2 rerun.
3. **Phase 2 generation** (dense, treewidth sweep, compound, evidence), then the cluster runs (C2, C3 (a), M5, M6, M7): 1–2 weeks of compute, in parallel with Phase 1 theory (the M1 width bound, the C3 (b) condition).
4. **Phase 3:** rewrite and restructure (M4, M9, M10), regenerate the tables and figures, apply the page budget: about 1 week.
5. **Final check:**
   - re-run the review checklist: every C and M item's acceptance criterion is met;
   - `latexmk` builds clean with `end-of-main` ≤ p. 8;
   - the grep for leftovers is empty;
   - the claim-to-evidence table is complete.

---

## Phase 0 status (done 2026-11-27)

Applied to `main.tex`. The build is clean: no errors, no undefined references, 0 overfull boxes. `end-of-main` is on **page 8** with about one line to spare, and all 33 bibliography entries are kept.

- **C1:**
  - deleted the "Note on this revision" and the bug-history parenthetical; the grep for leftovers is empty;
  - the body is back to 8 pages: deleted the §5 Summary; moved Fig. 2 and Example 3 to App. F.7 (one sentence stays in §4.1); single-column Table 1; compressed the triage, Related Work, §5 results, the paragraphs after Thm 1/Thm 2/Prop. 2/Prop. 3, the intro contributions and the Conclusion;
  - §3 retitled "Exact LCN Inference over Cluster Marginals" (no treewidth claim until M1), §4 retitled "Credal-Network Compilation".
- **M3:** abstract, intro, §5 and Conclusion rewritten; see the table below.
- **M8:**
  - de_P is defined in §2.2 (inline) and in App. A.3 (a new "Parents and descendants in G_P" paragraph), matching `lcn/core/model.py::lcn_descendants`;
  - formula nodes are per occurrence, with the shared-node counterexample;
  - "coincides with LMC(C)" → "equivalent for strictly positive distributions", with the C−D−E, E→F example added to Remark `rem:posclosure` (checked with the code).
- **Theorem statements:**
  - Thm 1 and `thm:d5`: "If only H4 and the first half of H3 hold, … outer"; the fallback (no host or over budget → local 2^n solve, no guarantee) is stated before Thm 1;
  - Thm 2: #clusters ≤ m stated; "suffice"; the Charnes–Cooper rows counted; relaxation ≤ |Y_in| ≤ n in App. B.4;
  - `rem:ipoptinner`: inner only under H1–H4;
  - Prop. 3: P̄_{D_SE}(e) > 0 for the compiled clauses, P̄_{D_LCN}(e) > 0 for the outer clause, and "in exact arithmetic" until M2 lands.
- **Not done in Phase 0, deliberately:**
  - the App. F "Numerical tolerances" paragraph and the `lem:cover`(2) parenthetical are still false; they are fixed with the code in M2;
  - code identifiers in the appendix (M9).

### Claim-to-evidence table (M3 acceptance)

| Claim (location) | Evidence |
|---|---|
| CJT program has O(n 2^{w+1}) variables, w+1 = largest cluster of the built tree (abstract, intro) | Thm 2 |
| Exact under mechanically checked conditions (abstract, intro, Conclusion) | Thm 1 / `thm:d5` |
| Certifies every endpoint on trees, polytrees, 3-trees, "linear or nearly so" (abstract, §5) | `tab:reference`: 17,700/17,700; nonlinear rows 0/0, median 0–2 |
| 82–99% on DAGs, 70% at n=100 (abstract, intro, §5) | `tab:reference` 98.6% / 81.6%; `results-dag-large.tex` n=100: 1398/2000 |
| Joint formulation certified up to six to eight propositions (abstract, §5) | App. I.3: tree 100% at n=5, 78% at n=6; ktree almost all up to n=8 |
| IVBP exact on the polytree-shaped sets (abstract, intro, §5) | Thm `thm:ibp`; per-set tables (tree/polytree MAE 0) |
| CDVE within 1e-4 on 98.8% of the endpoints, seconds at n=100 (abstract, intro, §5) | §5 numbers / `numbers.txt` (5.1–16.3 s) |
| CVE provably outer on DAG-structured LCNs (abstract, intro, §5, Conclusion) | Prop. 1 + Lemma 4. Observed 99.9% on nr_dag (unexplained; M5) |
| ARIEL an order of magnitude more accurate off-class (abstract, intro, §5) | `tab:summary`: nr_dag 0.004 vs 0.039, nr_tree 0.001 vs 0.041, real 0.011 vs 0.135 |
| Three family-realizable endpoints miss by up to 2.2e-4, above tolerance (§5) | `numbers.txt` guarantee violations |
| The joint program takes 0.6 s on toy, 612/988 s on cancer/earthquake (§5) | `real_by_instance.csv` |
| Realistic set = 4 of 16 application LCNs with ≥ 1 certified endpoint, plus 10 BN-based (§5) | App. I.8 |

---

## Phase 1 status (done 2026-11-27)

### M2: CVE and IVBP numerics (done)
- **CVE** (`pair_potentials.py`):
  - `hull_vertices` drops zero columns and scales every column to max 1 before the SVD or qhull (a positive diagonal map preserves vertices and extreme rays);
  - it keeps every row when a column's positive entries span more than 1e-9;
  - `prune_query_free` column-scales before normalizing rays and deduplicates at a relative precision of 2^-40 (`relative_round`, `unique_rows_relative`) instead of `np.round(N, 15)`.
- **IVBP** (`ivbp.py`):
  - relative merging instead of `np.round(M, 12)`;
  - binary vertices ordered by their odds x1/x0 (that was the second bug: vectors near (1e-20, 1) all have x1 == 1.0);
  - polytree sweeps stop when vertex sets are identical at relative precision, not at an absolute Hausdorff distance of 1e-12.
- **Results:**
  - `star3` (now `examples/cn_strong_evidence_star.lcn`): CVE and IVBP give [0.04992896517, 0.92442893477], the analytic truth, and IVBP's exact flag is correct;
  - the three 1e-14-mass cases (`examples/ivbp_tiny_mass.lcn`) match brute force, with no spurious empty belief;
  - on 4 benchmark instances × {0, 5} evidence atoms the outputs are identical to the old code (maximum difference 0) at ±7% time.
- **Analysis guard:** `analyze_results.py` reports a `lower-vs-cdve` / `upper-vs-cdve` violation whenever CVE (or IVBP flagged exact) fails to contain CDVE's interval.
- **Paper:**
  - App. F "Numerical tolerances" rewritten (scale-aware; the remaining thresholds are floating-point decisions, so the exactness statements hold in exact arithmetic and the implementation is checked against brute force and CDVE);
  - `lem:cover`(2) and `thm:cve` Step 7 reworded;
  - IVBP "Schedule" and its algorithm box updated;
  - Prop. 3 keeps "in exact arithmetic".

### M1: CJT width (code done; theory partial)
- **Code** (`cjt.py`):
  - the ordered tree uses `_reverse_topological_min_fill`: a reverse topological order chosen by min-fill among the current sinks, ties by cluster size in atoms, then name. Ladder (`examples/cjt_ladder_names_{a,b}.lcn`): width 4 under both namings (it was 6 vs 4).
  - **Hybrid triage:** `_triage_ordered` no longer rejects the tree when an LCN assertion splits a compound node or is not a whole-node d-separation. Such *residuals* are reduced (`reduce_assertion`) and entailed or hosted on the same tree. Collider plus compound (`examples/cjt_collider_compound.lcn`): ordered, H3 holds, width 3, 0 relaxed (it was min-fill with 8 relaxed).
- **Validation:** R3's randomized RIP-reconstruction check (seeds 0–9, compound nodes and evidence) gives no violation, and `alarm` gives the same certified endpoints on the new tree.
- **Paper:**
  - App. B.1 describes the order and the ladder;
  - App. B.2 describes the hybrid check (ii);
  - `prop:ordered`(d) and its proof are new;
  - §3's sentence is updated;
  - App. C.1 notes that CJT now selects the ordered tree for the running example (same size and endpoints);
  - the body example uses the new subsumed cluster {B,E}.
- **Not done:** a *bound* of the ordered width by the treewidth. The paper now states honestly that the ordered width is the induced width of the chosen reverse topological order, which is at least the treewidth, and that no general bound is claimed. A proof for a subclass (e.g. when an optimal elimination order can be made reverse-topological) remains open. §3 keeps the retitle "over Cluster Marginals".

### C3(b): checkable factorization (done)
- `realizability.factorizing_certified` is a sound sufficient test: DAG local Markov ⇔ factorization without positivity (Lauritzen et al. 1990, added to `ref.bib`), and each node statement must follow from one LMC assertion by symmetry, decomposition and weak union.
- It returns True or None, is reported as `realizability_report["factorizing"]`, and is recorded as `cn_factorizing` in every CN run record (`run_algorithm.py`).
- **Results:**
  - None on `alarm`, `fr_counter_factorizing` and the new `examples/fr_counter_nonfactorizing.lcn` (R4's counterexample);
  - True on DAG LCNs, `fr_counter_box`, `fr_counter_lmc_path` and `ivbp_compound_mid`.
- **New counterexample** `examples/fr_counter_nonroot.lcn` (R4 M4): DAG-structured, factorizing, product-Markov, locally feasible, exact local sets, but not fully realizable. D_LCN gives P(B) = 0.5, CVE gives [0.2, 0.8], so full realizability is needed on its own.
- **Paper:** App. E "Testing the hypotheses" documents the test, and `sec:fr-counter` gains the two new counterexamples.

### Tests
- New: `tests/test_review_regressions.py` (13 tests, all pass).
- Existing files touched by the changes, each test in its own process:
  - `test_cve.py` (22), `test_ivbp`, `test_cdve`, `test_cve_fptas`, `test_cjt`, `test_realizability` and `test_generator_cjt_exact` (127): all pass;
  - `test_generator_cross_family`, `test_generator_nonrealizable`, `test_harness` and `test_row_polytopes`: 113 of 114 pass. The exception, `test_generator_nonrealizable.py::test_structure_lmc_unchanged_and_nonrealizable`, builds several credal networks in one process and hangs identically on the unmodified code (the LRS issue below).
- **Known pre-existing issue found, and since FIXED (2026-11-28):** pyAgrum's `intervalToCredal` (LRS) hangs on the *second* vertex enumeration in a process. The fix: every enumeration after the first of a process runs in a fresh subprocess (`cn/_lrs_worker.py`). The full suite now runs in one `pytest` process: 473 tests, about 8 minutes, all passing. The original note follows. It reproduces on the unmodified code (HEAD worktree), so a single `pytest` process over several CN tests hangs. The experiment runner (one process per run) is unaffected. A fix (a subprocess per enumeration, or our own vertex enumeration for interval rows) belongs in a separate task.

### Paper build
Clean (0 errors, 0 undefined references, 0 overfull boxes); `end-of-main` is still on page 8; 34 bibliography entries.

---

## Phase 2 status (2026-11-28): everything ready for the cluster; no grid run yet

> **Superseded for running:** the grids, manifests and submission scripts below are replaced by `EXPERIMENTS.md` (Phase 1 / Phase 2 plan, task pool, `junkyu` dropped, CVE objective cut, Couenne).

### Code
- **Generator** (`lcn/benchmarks/generator.py`, `gen_benchmarks.py --all-rows`):
  - `all_rows` puts one R2 sentence on every full parent configuration;
  - `_all_rows_tables` / `_all_rows_witness` give a constructive consistency certificate (the midpoint Bayesian network);
  - `perturb` falls back to `_BNWitness` (exact pyAgrum inference) on dense bases;
  - the default random stream is unchanged.
- **Runner and registry** (`run_algorithm.py`, `runs.py`):
  - `--per-solve-limit S` (run names `cjt_scip_ps<S>`, `exact_*_ps<S>`), with `per_solve_limit` recorded in every exact/cjt record;
  - `--atoms` for CJT;
  - new runs `l2u` and `cnmc` (pyAgrum);
  - the `vacuous` pseudo-run;
  - `cn_factorizing` in CN records.
- **Re-solve:** `experiments/resolve_uncertified.py plan|run`, plus `analyze_results.py --resolved RUN` (M7).
- **Analysis** (`analyze_results.py`):
  - `--vacuous` baseline row;
  - columns `ref_w_med`, `ref_w_ge08`, `nmae`, `mae_ci_lo/hi` (instance-level bootstrap);
  - `--check-duals` (CVE as a second reference on `*_fr`; M5);
  - `*-vs-cdve` containment violations (M2 guard).
- **SLURM:**
  - `experiments/slurm/submit_manifest.sh` (one manifest per grid, lines `<dir> <run> [K]`);
  - `submit_resolve.sh`;
  - `run_job.sh` reads the K column;
  - `status.py --manifest`.
- **Tests:**
  - `tests/test_harness.py`: the registry tests updated, 5 new tests;
  - `tests/test_review_regressions.py`: 5 new generator tests;
  - all generator tests pass, one test per process (136 of 137; the exception is the known LRS hang, which predates these changes).

### Benchmark sets generated (1,608 new instances under `benchmarks/`)

| Set | Instances | Purpose |
|---|---|---|
| `{tree,polytree,ktree,dag}_{small,large}_fr_ar` | 8 × 60 | C2(a): dense, ε = 0.1 (mean exact width ≈ 0.2 at n = 10, against 0.86–0.97 for the shipped sets) |
| `{…}_fr_ar_e3` | 8 × 60 | the same at ε = 0.3 (width ≈ 0.55; comparable to the shipped generator setting) |
| `ktree_sweep_fr_ar` | 120 | C2(b): k = 1–6, n ∈ {20, 50} |
| `dag_tw_sweep_fr_ar` | 90 | C2(b): treewidth caps 4–6, ≤ 3 parents, n ∈ {20, 50, 100} |
| `nr_{tree,dag}_large_ar` | 2 × 120 | C2(b): non-realizable at scale, m ∈ {0, 2, 8, 16}, δ = 0.1, n ∈ {20, 50, 100}, CJT structural gate |
| `chain_graph` | 99 | `lcn_chain_graph` families (commit in `GENERATOR.txt`) as this repo parses them: all DAG-structured |
| `chain_graph_tau` | 99 | C3(a): the same with τ = True on multi-atom φ (the generator's semantics): compound components of 2–5 atoms, n = 5–64, CJT hybrid ordered tree with H3 on all 99, factorizing *unknown* |
| `real` + `junkyu` | 10 + 16 | C2(c): the full realistic collection (26) |

### Grid manifests (`experiments/slurm/`; 408 array elements)

| Manifest | Lines | Content |
|---|---|---|
| `phase2_dense.txt` | 116 | the dense sets × {cjt_scip, cjt_ipopt, ariel, cve, cve_eps_0.1, ivbp, cdve, l2u, cnmc, exact_scip (small only)}; the ε = 0.3 sets × 5 runs |
| `phase2_sweeps.txt` | 32 | sweeps and non-realizable at scale × 8 runs |
| `phase2_chain_graph.txt` | 44 | chain_graph, chain_graph_tau, real, junkyu × 11 runs |
| `phase2_evidence.txt` | 216 | K ∈ {1, 3, 10} × 12 sets × {cjt_scip, ariel, cve, cve_eps_0.1, ivbp, cdve} |

The upper bound is about 26k instance-runs at a 1 h cap each. Most finish in seconds, so expect a few thousand CPU-hours, roughly 1–2 days at 20 elements × 16 CPUs.

**How to run:**
1. Sync the repo and `benchmarks/` to the cluster.
2. `experiments/slurm/submit_manifest.sh experiments/slurm/phase2_dense.txt` (and the others).
3. When the grids finish: `python experiments/resolve_uncertified.py plan --results-dir results --per-solve-limit 1800 --tasks experiments/slurm/resolve_tasks.jsonl`, then `submit_resolve.sh`.
4. Analyze with `--vacuous --check-duals --resolved cjt_scip_ps1800`.

### Findings from the local smoke runs (to be confirmed at scale)
1. **CJT under evidence rarely certifies.** asia with X = 1: the upper bound of B stays uncertified after 300 s per solve, and SCIP reports dual 1.0 while CVE shows the truth is ≤ 0.333. On dense n = 5 instances with one evidence atom, 3/8 and 6/8 endpoints were certified at about 27 s per solve. Cause: the Charnes–Cooper scale r = 1/P(e) is unbounded when min P(e) = 0 (R3 m2). **Decision needed:** add a valid objective cut from CVE's outer bound on certified-factorizing instances, or report conditional certification as is.
2. **The compiled bounds are measurably unsound on realistic compound LCNs (C3).** On `chain_graph_tau/alarm_response_seed0001` with Call = 1, CVE gives Burglary ∈ [0.18, 0.90] and Earthquake ∈ [0.0096, 0.53]. CJT (certified) and the exact 2^n program (certified) both give min = 0 for both atoms.
3. **τ semantics mismatch.** `lcn_chain_graph` treats multi-atom φ as τ = True; this repo, absent a flag, as τ = False. So `benchmarks/junkyu` (the application LCNs in the paper) are DAG-structured here, not the chain graphs their generator intended. The paper's "all instances are DAG-structured" is true under this repo's semantics. Decide which semantics the paper adopts, and say so.
4. **pyAgrum baselines.** `cnmc` aborts whenever a sampled vertex gives P(e) = 0 (common with evidence), and `l2u` returns degenerate values with evidence on asia (S = [0, 0]). Both are recorded as they are.

### Not done in Phase 2 (needs your input or the cluster)
- The runs themselves (cluster).
- M6 exact baselines: the factorized multilinear/MILP credal formulation, other global solvers (Gurobi/BARON licences?), and the joint program with CJT's ordered rows (an ablation, which needs a new `exact.py` option).
- The ε sweep for CVE_ε, `cdve_r0` and `ariel_it20` (m14): add lines to a manifest once the main grids are in.

---

## Phase 2b plan: more realistic CJT-solvable benchmarks from `lcn_chain_graph`

### What the generator does now
- **Pipeline:** family structure graph → `chain_graph_to_lcn`. Each atom gets a prior P(x), *including non-roots*; each multi-atom component gets a conjunction sentence; each parent→child component link gets P(child conjunction | parent conjunction). Intervals come from fixed role ranges (`IntervalParameterizer`).
- **Realizability:** the instances are non-realizable by construction (non-root marginals, the most damaging kind).
- **Consistency:** only encouraged by clamping, never certified. Three of the 16 application LCNs are inconsistent.
- **τ semantics:** the generator treats every multi-atom φ as undirected (τ = True) but writes no flag, so this repo reads the components as singletons.
- **Calibration** (CJT/SCIP, 900 s, 22 τ = True instances, 5 to 64 atoms, components up to 5):

  | Measurement | Result |
  |---|---|
  | Endpoints certified | all, in ≤ 7 s |
  | Nonlinear rows | 0 (the program is a pure LP) |
  | Mean exact width | 0.12–0.14 (informative) |

  The families are chains of components with a single parent component, so every LMC assertion is implied by the ordered tree. They are realistic and good for showing the compiled route's unsoundness (C3), but they never exercise CJT's nonconvex core. The Supreme Court models are the opposite: 9 justices conditioned on full neighbour configurations make one large compound component, and CJT certifies nothing.

### Goal
Realistic (narrative families or real data), non-realizable, consistent and **certifiable by CJT**, with **controllable size and nonconvexity**, spanning the LP-easy end to the hard end.

### Plan
1. **Interop: τ and provenance** (small; in `lcn_chain_graph`, or an import script here).
   - `LCNSentence.to_lcn_line` writes `; True` for multi-atom φ and `; False` otherwise, so both repos read the same structure.
   - Add `tools/import_lcn_chain_graph.py` in this repo. It generates the instances through the CLI, copies `model.lcn` and `metadata.json`, and records the commit, family, parameters and seed in a manifest. This replaces the ad hoc `benchmarks/chain_graph_tau` conversion.
2. **Nonconvexity knobs for the scalable families** (`benchmark_family.py`):
   - `merge_every=k`: every k-th stage takes two upstream stages as parents (a collider), giving parent-independence assertions, i.e. bilinear CJT rows;
   - `cross_links=p`: random extra parent edges from earlier stages, bounded so that the moral width stays ≤ a cap (`max_width`);
   - `shared_cause=true`: one global root (e.g. a "Season" or "Budget" atom) that is a parent of several stages, giving long-range LMC.

   Sweep the number of nonlinear rows (0 → hundreds) at a fixed n, and n at a fixed knob.
3. **Random realistic chain graphs** (`ChainGraphGenerator` plus `IntervalParameterizer`; `generate-suite paper_scaling_directions` already exists):
   - extend the sizes to n ∈ {20, 50, 100};
   - vary `component_edge_prob` (fan-in) and `max_component_size` ∈ {1, 2, 3, 4};
   - keep a treewidth cap (rejection on CJT's ordered-tree width).
4. **Supreme Court at intermediate scope** (`supreme_court.py`): add `scope_profile=top_k` / `num_justices=k` for k = 3…9 (the induced subgraph of the learned graph, as the 3-justice smoke slice is built). Together with `variant` ∈ {point, bootstrap, credal} and `uncertainty_scale`, this is a real-data difficulty ladder from the solvable smoke slice to the uncertified full court.
5. **Gates applied in this repo** (a new `tools/gate_benchmarks.py`, reusing `cjt_exactness_report`, `factorizing_certified`, `realizability_report`), applied to every candidate:
   - (a) a chain graph, with this repo's parser equal to the generator's structure;
   - (b) CJT structural exactness (H1–H4) with width ≤ 12;
   - (c) consistency certified, either by a CJT solve with at least one certified endpoint (feasible) or by a witness (the midpoint-BN argument where the families allow it);
   - (d) a certification probe: every endpoint certified within 60 s per solve. Keep the probe-failing instances in a separate `_hard` set rather than dropping them, since they are the honest hard end (avoids the selection bias of review M2).
   - Record in each manifest the nonlinear-row count, the width, `factorizing` and the realizability counts.
6. **Realistic evidence:** the families ship query templates with evidence, e.g. P(Decision_k | Referral_1). Emit one `<instance>.evidence.json` per instance from `metadata.json` (single-atom targets only) and add `run_experiment.py --evidence-from-sidecar`, so the evidence runs use semantic queries next to the random-K ones.
7. **Sets to produce** (after the gates):
   - `cg_lp_{small,large}`: the current families at n = 10–100, the LP-easy end;
   - `cg_nonconvex_{merge,cross,shared}`: knob sweeps at n = 20, 50;
   - `cg_random_{n20,n50,n100}`;
   - `scotus_k{3..9}_{point,bootstrap,credal}`;
   - each with a `_hard` companion where the probe fails.

   Rough budget: 300–500 instances, about the size of the current Phase 2 grid; one more manifest (`phase2_cg_v2.txt`).

### Order
Items 1 and 5 first: they need no change in the generator's logic. Then 3, which only needs CLI parameters, then 2 and 4, which change `lcn_chain_graph`. Then 6. Then generate, gate and commit (7). Steps 2 and 4 touch another repository: confirm before changing it.

### Phase 2b status (2026-11-28): done, ready for the cluster
- **Generator** (`lcn_chain_graph`, branch `icml-benchmarks`, pushed as `252be08` and `dba903d`):
  - explicit τ flags;
  - structure knobs;
  - bounded random fan-in;
  - Supreme Court `num_justices=k` (code only; the court data is not available);
  - the **`synthetic_court`** family, which needs no data: an issue atom and k voters in one undirected component, each voter conditioned on every configuration of (issue, neighbours), with parameters from a seeded issue-dependent Ising model. It is consistent by construction, and a test checks this by enumerating the joint.
- **LCN side:**
  - `tools/cg_benchmarks.py` (generate, gate, import, manifest, evidence sidecars);
  - `run_experiment.py --evidence-sidecar` (`evq/`, K = `q` in SLURM manifests);
  - CJT `_implied_by_node_dsep` (weak-union / decomposition implication from node-level d-separation; paper App. B check (ii) and `prop:ordered`(d) updated; `examples/cjt_compound_exogenous.lcn` plus a test).
- **Sets** (all structurally exact for CJT; manifests in each directory):

  | Set | Instances | Content |
  |---|---|---|
  | `cg_lp` | 79 | the families, n = 5–100, LP-easy (0 nonlinear rows). Probed: 8 inconsistent candidates dropped |
  | `cg_nonconvex` | 78 | structure knobs, n = 22–59, width ≤ 10, every instance with imposed (bilinear) assertions; not probed |
  | `cg_random` | 19 | random chain graphs, n = 20–100, width 4–7; 26 candidates rejected as not structurally exact (all compound graphs at n ≥ 50); not probed |
  | `cg_court` | 54 | synthetic court, k = 3–9 voters, degree 2 / 4, credal (point for k ≤ 6); width k + 1; factorizing certified; consistent by construction |

- **Probing:** stopped for `cg_nonconvex` and `cg_random`. Locally it would take hours (up to 2n × 30 s per instance), and the grid's `cjt_scip` runs give the same information: the certified / hard split, plus inconsistency as an all-infeasible program. Score the inconsistent instances separately.
- **Measured on samples:**

  | Instances | Nonlinear rows | Result |
  |---|---|---|
  | knob instances | 6–352 | mostly certified exact within minutes |
  | `synthetic_court` k = 3 | 8 | certified in 1 s |
  | `synthetic_court` k = 5 | 128 | 7 of 12 endpoints at 60 s per solve |

  With evidence issue = 1, k = 4 certifies 0 of 8 in 433 s. The Charnes–Cooper scale is unbounded although P(issue) = 0.149 is known, so the bound r ≤ 1/0.149 (m2) would apply.
- **Findings for the paper:**
  1. CJT stays exact on compound components only while their elimination cliques contain parents alone. `shared_cause` / `cross_link` break this on families with internal compound components, because the block row then needs the intersection property.
  2. Random compound chain graphs at n ≥ 50 are not structurally exact.
  3. The generator produces inconsistent LCNs (8 of 87 in `cg_lp`).
- **Grid:** `experiments/slurm/phase2_cg_v2.txt` (62 lines), the 4 sets × 11 runs at ev0, plus `cg_lp` / `cg_nonconvex` / `cg_court` × 6 runs with the family queries (K = `q`).

### CJT evidence additions (2026-11-28)
- **`evidence_lower_bound` / `evidence_upper_bound`** (`cjt.py`): bounds on P(e) valid for every member, from single Type-1 sentences (φ ⊨ e, ¬φ ⊨ e, e ⊨ φ, e ⊨ ¬φ) and the Fréchet combination. A positive ℓ_e adds the valid Charnes–Cooper bound r ≤ 1/ℓ_e (review m2).
- **Fixed-P(e) route:** when ℓ_e = u_e = c > 0 (e.g. a point prior on an evidence atom), CJT solves the *unconditional* program with objective P(a ∧ e)/c. This is exact, since every member has P(e) = c. Records carry `cjt_evidence_route` ∈ {fixed, charnes-cooper}. Paper: `rem:evbounds`. Example `examples/cjt_fixed_evidence.lcn`, plus tests.
- **Measured:**
  - Synthetic court, k = 3, issue = 1: the fixed route is 4× faster and lies within 5·10⁻⁵ of the certified 2^n bounds. The Charnes–Cooper route reported a certified lower endpoint 3.3·10⁻⁴ too high, i.e. **outside the 10⁻⁴ certification tolerance**: the scaled rows carry SCIP's feasibility tolerance multiplied by r. This is the likely source of the 2.2·10⁻⁴ guarantee misses (M5/M8). Phase 2 analysis should re-check certified *conditional* endpoints from the Charnes–Cooper route, e.g. with `--check-duals`, a looser tolerance, or a re-solve with tighter `numerics/feastol`.
  - Synthetic court, k = 4, issue = 1: neither route certifies (0 of 8; 3–18% gaps), while the same model certifies 10 of 10 in 41 s without evidence. This is genuine hardness of the conditional objective.
  - Clinic referral with prior evidence (Charnes–Cooper route, r ≤ 1/0.155): no change on the near atoms (all certified in < 1 s either way).
