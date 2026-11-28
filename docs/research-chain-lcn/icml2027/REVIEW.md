# ICML 2027 Review: "Advances in Marginal Inference for Chain-Graph Logical Credal Networks"

**Reviewed:** `icml2027/main.tex`, `main.pdf` (72 pages: 9-page body, 63-page appendix), `outputs/*.tex`, `figs/`. Supporting code, benchmarks and result records were also examined.

**Process:** a lead review plus six independent aspect reviews:
- R1: presentation;
- R2: contribution and significance;
- R3: correctness of the CJT theory (§2–3, App. A–C);
- R4: correctness of the compilation and family-realizability theory (§4.1–4.2, App. A.4, D, E);
- R5: correctness of the credal-network algorithms (§4.3, App. F–H);
- R6: experimental evaluation (§5, App. I).

The aspect reviewers were briefed without the lead reviewer's opinions or the earlier ICLR reviews. The lead reviewer re-checked every Critical and Major item below against the source, the code or a re-run. **✓** marks an item verified that way; *(R#)* gives the reviewers who raised it. The aspect reports are condensed in Appendix A.

---

## Summary

The paper studies marginal (and conditional) inference in Logical Credal Networks: propositional sentences with interval probability bounds plus a local Markov condition (LMC) derived from a primal graph. It restricts attention to LCNs whose structure is a chain graph and offers two routes.

1. **Credal Junction Tree (CJT).** Junction-tree cluster marginals replace the 2^n joint, tied by separator-consistency constraints. Each sentence becomes linear rows on a host cluster. LMC assertions are either separator-entailed, reduced to a hostable equivalent, or replaced by one bilinear "ordered" row per node of a reverse-topological elimination. Theorem 1 states that, under mechanically checked conditions H1–H4, the global optimum of the resulting nonconvex program (solved per endpoint by SCIP) is the exact LCN bound. Conditional queries use a Charnes–Cooper form.
2. **Credal-network compilation.** Local fractional LPs produce the local credal sets of a credal network over the component DAG. The paper shows D_LCN ⊆ P_SE for factorizing LCNs (Prop. 1), and P_SE = D_LCN for "family-realizable" LCNs under further hypotheses (Prop. 2). It then adapts CVE with an FPTAS, IVBP and CDVE, with exactness and inner-bound guarantees.

The experiments use 740 synthetic instances: 480 family-realizable instances over the tree, polytree, 3-tree and DAG topologies, and 260 "almost-realizable" instances. They also use 14 realistic LCNs. Every method is scored against SCIP-certified CJT endpoints.

---

## Claims and Evidence

| Claim | Assessment |
|---|---|
| CJT is exact under H1–H4 (Thm 1) | **Supported.** The proof is correct in exact arithmetic (R3). Certified optima on 38 atoms of 10 random 5-atom LCNs (compound nodes and evidence included) reconstruct to members of D_LCN with no violation. |
| The program is "exponential only in the width of a junction tree", "exact inference at treewidth cost" (§3 title, l.241–243, abstract) | **Not supported.** The bound is in the width *w of the tree CJT builds*, and nothing relates w to the treewidth. There are verified counterexamples where w = Θ(n) at treewidth 3 (M1). |
| "CJT certifies every endpoint on trees, polytrees and 3-trees" for n ≤ 100 (abstract) | **Technically true, but misleading.** On `tree_*` and `ktree_*` the CJT program has 0 nonlinear rows, i.e. it is an LP (`tab:reference`); polytree has a median of 0–2. The intervals are near-vacuous (C2). |
| "82–99% of them on DAGs" | **Supported but optimistic.** At n=100: 1398/2000 endpoints (70%) and **0/10** instances fully certified, each endpoint with an undisclosed ~16 s budget (M7). |
| The joint 2^n formulation is certified only up to n ≈ 6 | **Partially supported.** The baseline is naive and gets a short per-solve budget; certification reaches n=8 on ktree (M6). |
| Compiled methods "match the certified bounds within seconds" on family-realizable LCNs | **Partially.** CVE takes 792 s at dag n=100 (2/10 solved) and solves nothing at ktree n=100. Loopy IVBP is neither inner nor outer (90–97% outer). The match is measured on near-vacuous intervals (C2). |
| Off the class the compiled methods "remain sound but loosen" (abstract, Summary, Conclusion) | **Overclaimed.** Soundness is a theorem only for CVE (and IVBP on polytrees) on *factorizing* LCNs. For CVE_ε, CDVE and loopy IVBP the paper itself says there is "no determined relation" (M3). |
| Exactness and inner guarantees "under evidence" (intro, Prop. 3, Table 1) | **Unsupported empirically**, since no experiment uses evidence (C3). **Fails numerically for CVE/IVBP under strong evidence** (M2). |
| Chain-graph generality (title, §2.3, §4.1 row polytopes) | **Never exercised:** all 754 instances are DAG-structured. For compound LCNs the "factorizing" hypothesis is uncheckable and fails readily (C3). |

---

## Methods and Evaluation Criteria

- Using a certified global optimum as the reference, and scoring only certified endpoints, is principled. But:
  - it makes the paper's own method the ground truth;
  - it drops the hardest endpoints (selection bias);
  - an exact independent reference (CVE on the realizable sets) goes unused for the 30% of uncertified dag n=100 endpoints (M5).
- MAE is uninformative when the reference intervals are close to [0, 1]. Answering [0, 1] for every atom already scores MAE 0.014–0.09 (C2). The paper needs width-normalized errors, a vacuous-answer baseline and the distribution of reference widths.
- The benchmark design suits the theory (built so that the compiled methods are provably exact) rather than measuring practical performance. All synthetic sets cap treewidth at 3, so the O(n·2^{w+1}) scaling claim is never tested against w (C2, M1).

---

## Theoretical Claims (per result)

The verdicts merge R3, R4 and R5, each of whom checked every proof step in their scope.

| Result | Verdict | Note |
|---|---|---|
| Def. 1 `def:lmc-lcn` | correct with gaps | de_P is used but **never defined** (✓, l.163 points to App. A.3, which does not define it). Whether formula nodes are per occurrence is ambiguous, and Lemma 4(i) fails if they are shared (M8). |
| Lemma 1 `lem:semigraphoid`, Lemma 2 `lem:locality` | correct | Zero cells handled. |
| Lemma 3 `lem:hull` | correct | |
| Lemma 4 `lem:dag` | correct with gaps | Relies on the undefined de_P and on per-sentence formula nodes. |
| Remark 2 `rem:posclosure` | correct, conditional | The phrase "LMC(LCN) coincides with LMC(C)" (l.229) is false as stated; the two are equivalent only for positive distributions or up to symmetry (✓, R3 m6, R4 M5). |
| Lemma 5 `lem:helly`, Lemma 6 `lem:rip`, Lemma 7 `lem:reduce` | correct | No positivity needed; leaf induction with an arbitrary kernel on null separators. |
| Prop. 4 `prop:ordered` | correct | Holds for *any* reverse topological order, but the code uses a lexicographic one (M1). The leaf-pruning provisions never fire (m). |
| **Thm 1/3 `thm:cjt`/`thm:d5`** | **correct** | Both inclusions and the Charnes–Cooper bijection hold; r ≥ 1 and y ≤ r cut nothing. The "still outer without H1, H2…" sentence must also require H4 and the first half of H3. |
| Thm 2 `thm:cjt-size` | correct with gaps | Σ 2^{\|C\|} ≤ m 2^{w+1} needs #clusters ≤ m (unstated). "Independent rows" is unproven ("suffice" is what is shown). The y ≤ r rows are not counted. No bound relating w to treewidth. |
| Remark 4 `rem:ipoptinner` | correct with gaps | "Local solver ⇒ inner bound" requires H1–H3. |
| Prop. 1 `prop:inclusion`/`prop:incl` | correct | Correctly requires *factorizing*, but that hypothesis is untestable for compound LCNs (C3). |
| Def. 3 `def:realizable`, Lemma `lem:invariance`, Lemma `lem:noGapA`, Lemma `lem:marg` | correct | `lem:invariance` is a genuine, implementable characterization of sentence realizability. |
| **Prop. 2 `prop:suff`/`prop:suff-app`** | **correct, with a scope gap** | The proof is valid. The claim that "each hypothesis is needed" is not shown for full realizability or factorization separately (the `fr_counter_factorizing` example fails three hypotheses at once). |
| Counterexamples `sec:fr-counter` (box, lmc_evidence, lf, factorizing) | correct | Numbers re-derived analytically. `lmc_path`'s "no finite credal network represents it" is asserted without proof. |
| Prop. 3 `prop:cn-guarantees`, Table 1 | correct with gaps | The "outer for D_LCN" clause needs P̄_{D_LCN}(e) > 0. The cost column hides hull-reduction cost and doubly exponential input potentials. |
| Def. `def:hullprune`, Lemma `lem:cover`, Lemma `lem:cve-induction`, Lemma `lem:vertexprod` | correct in exact arithmetic | The lem:cover(2) parenthetical "each fallback keeps rows" is **false** for the stated tolerances (M2). |
| **Thm `thm:cve`** | **correct in exact arithmetic; incorrect as specified** | ✓ counterexample (M2). |
| Prop. `prop:cve-fptas` | correct | The guarantee is multiplicative on R = x/(x+y), weak near 1; an odds version is available. |
| Thm `thm:cve-cplx` | correct with gaps | The polynomial has degree ≈ 2d^{w*+1}, and the hull cost is excluded. |
| **Thm `thm:ibp`**, `lem:proj` | **correct in exact arithmetic; incorrect numerically** | ✓ IVBP returns [1, 1] with `exact=True` where the truth is [0.0499, 0.9244] (M2). |
| Thm `thm:ibp-cplx`, Thm `thm:cdve-cplx`, the CDVE inner claim | correct | Dinkelbach is exact (separable over rows); every move keeps p(e) > 0. |

**Net:** no mathematical error in the main theorems. The soundness problems lie in what the theorems are claimed to deliver (treewidth cost, chain-graph generality, soundness off-class) and in the algorithms as specified, with their floating-point tolerances.

---

## Experimental Designs or Analyses

See C2, C3, M5, M6 and M7. Bookkeeping is accurate: nearly every number in §5 matches `numbers*.txt` and the tables (R6). The few mismatches are listed in the minor issues.

## Supplementary Material

The appendix is thorough (dependency map, notation table, hand-checkable examples) but reads as software documentation. It contains:
- private function names and repository paths;
- bug history (l.1261–1265);
- duplicated background (App. F §F.1–F.3);
- nine near-empty single-table pages.

It also contains a **stale revision note addressed to the previous venue's reviewers** (C1). The synthetic raw run records are not in the repository (`results/` holds only `real/ev0`), and the artifact script is labelled "for the ICLR paper".

## Relation to Broader Literature and Essential References Not Discussed

CJT's core, that locally consistent marginals on a running-intersection tree extend to a joint, is the classical junction-tree / Vorob'ev result, used as the correlative-sparsity and chordal lift in polynomial optimization. The compiled-route algorithms are existing algorithms run on the compiled network. The closest exact precursors are not cited (M4):
- de Campos & Cozman, *Inference in credal networks using multilinear programming*, STAIRS 2004; *… through integer programming*, ISIPTA 2007.
- Cozman, de Campos & da Rocha, *Probabilistic logic with independence*, IJAR 2008.
- Cozman, *Markov conditions and factorization in LCNs*, IJAR 2024; Cozman, Marinescu et al., *Dealing with cycles … the case of LCNs*, ISIPTA 2025 (reduces LCN inference to multilinear programs).
- Vorob'ev 1962; Wainwright & Jordan 2008; Waki et al. 2006; Lasserre 2006; Bienstock & Muñoz 2018 (junction-tree and correlative-sparsity lifts).
- Lauritzen, Dawid, Larsen & Leimer 1990 (ordered Markov property ⇔ DAG factorization; the basis of `prop:ordered`).
- Cano, Delgado & Moral 1993; Cano & Moral 2002 (convex-set propagation; the precursor of IVBP; the latter is in `ref.bib` but uncited); da Rocha & Cozman 2002/2003.
- Cano, Gómez, Moral & Abellán 2007 (hill climbing; the precursor of CDVE).
- Antonucci & Zaffalon 2008 (separate vs. extensive specification; directly relevant to family realizability and to mixture-row sentences).
- Nilsson 1986; Georgakopoulos, Kavvadias & Papadimitriou 1988; Hansen & Jaumard (probabilistic satisfiability and its bounded-treewidth tractability); Andersen & Hooker 1994; van der Gaag 1990.
- Cabañas et al., CREPO (ISIPTA 2021), a standard credal-network benchmark repository.

---

## Strengths

1. **Rigorous mathematics.** The definitions are careful: the cleared form of sentences, regular conditioning with an explicit vacuous convention, and no hidden positivity. The CJT exactness proof handles zero separator marginals and evidence via an exact Charnes–Cooper bijection. Every proof checked by three independent theory reviewers holds in exact arithmetic.
2. **The LMC triage is a real idea.** The exact reduction lemma (`lem:reduce`) and the ordered-row construction keep independence assertions from inflating the program (a Markov chain stays at width 2). H1 is *checked*, not assumed.
3. **Sound-by-design reporting.** Uncertified endpoints are reported by their dual bound and never as an incumbent. There is per-endpoint certification bookkeeping, automated guarantee checks, and honest negative results (ipopt local optima, CVE memory blow-up, loopy IVBP, ARIEL's accuracy on `real`).
4. **Useful theory of the compilation gap.** `lem:invariance` gives an exact, implementable characterization of sentence realizability. The counterexample suite shows the failure modes concretely, including that the compiled route is not even outer for non-factorizing compound LCNs.
5. **A well-designed controlled experiment.** The almost-realizable sets (nested in m, consistent by construction, with an ablation by kind) measure the compilation gap cleanly; non-root marginals emerge as the dominant loss.
6. **Strong reproducibility intent:** code, generator, instances, a run registry, and scripts that regenerate the tables.

---

## Weaknesses

### Critical (each alone justifies rejection in the current form)

**C1. Format violations: over the page limit, plus a resubmission note that breaks anonymity.** ✓ *(R1, R2)*
- `end-of-main` resolves to page 9. The body runs about 1.3 columns (about 0.65 page) past the 8-page limit, a desk-reject risk.
- Appendix A opens (l.542) with **"Note on this revision. The appendix has been rewritten throughout … Sections marked (new) have no counterpart in the submitted version; text in blue is new or changed."** It is addressed to reviewers of a previous submission, it is false in this PDF (there is no blue text and no "(new)" markers), and it signals a recycled submission.
- Changelog-style bug history (l.1261–1265) points the same way.

**C2. The headline empirical claims rest on degenerate, in-class benchmarks.** ✓ *(R2 C1, R6 C1, R6 M6)*
- **Near-vacuous reference intervals.** Every non-root atom gets one sentence on one full parent configuration, so the other 2^{|pa|}−1 rows of its table are free. Measured mean reference width:

  | set | mean width |
  |---|---|
  | tree n=10 / n=100 | 0.84 / 0.97 |
  | ktree n=10 / n=50 | 0.89 / 0.97 |
  | dag n=10 / n=100 | 0.82 / 0.93 |

  On ktree, 61% of atoms are exactly [0, 1]. Answering [0, 1] everywhere scores MAE 0.014–0.09, only about 10× worse than ARIEL, and is "outer" on 100% of atoms. Two reviewers measured this independently (from certified reference records and from CDVE runs); the lead reviewer re-ran the width script.
- **LP instances.** `tab:reference` shows 0 nonlinear rows on all `tree_*` and `ktree_*` sets, so the 17,700 "certified" endpoints there are LP optima. The only genuinely nonconvex set (`dag`, median 36 and up to 528 bilinear rows) has 70% of endpoints certified at n=100 and 0/10 instances fully certified.
- **In-class.** The family-realizable sets are exactly the class where the compiled methods are proven exact, so agreement with CJT is a correctness test, not a performance evaluation.
- **Treewidth is capped at 3** everywhere, so the O(n·2^{w+1}) claim is never tested against w (also raised at ICLR).
- **Where CJT is needed** (non-realizable sentences), the evidence stops at n ≤ 20 (synthetic) and n ≤ 24 (realistic). CJT certifies nothing on 11-atom `alarm`. It also certifies nothing on nine 10-atom judicial models, which are excluded from the realistic set: "the ones of a larger collection that the reference can certify" (l.477). With them included, realistic-set certification is 51%, not 86%.

**C3. The claimed generality (chain graphs, evidence) is untested, and partly fails.** ✓ *(R1 M3, R2 M2–M3, R6 C2, R6 M1, R4 M1)*
- **No evidence anywhere:** "All queries are marginals without evidence" (l.477). Yet the introduction advertises "exactness and inner-bound guarantees under evidence", Table 1 says "any evidence", and the body spends space on the Charnes–Cooper form, H4 and augmented trees. The harness already supports `--evidence-atoms`.
- **No chain-graph component:** all 754 instances are DAG-structured, and every one uses the ordered tree with no relaxed assertion (App. I.2). The min-fill / reduce / widen / relax machinery described in l.278–287 is never exercised.
- **For compound LCNs the "factorizing" hypothesis of Prop. 1/2 cannot be checked and fails readily.** Verified counterexample (`/tmp/icmlreview/r4/nonfact_fr.lcn`): structure Z→Y→{C, D}, with C–D undirected.
  - All sentences are R1/R2.
  - `realizability_report` returns fully_realizable, product_markov, locally_feasible and exact_local_sets all True.
  - The member Z~Bern(½), Y⟂Z, C=D=¬Z satisfies every sentence and every LMC assertion (re-run ✓) and gives P(C|Z=1) = 0.
  - CVE gives [0.3, 0.7], so the compiled bound is **not outer**.
  - The paper's own running example (Fig. 1, `alarm.lcn`) is also non-factorizing (factorization residual 0.030).
- **Net:** the compound and chain-graph half of the compilation theory has no checkable sufficient condition, and the conditional half of every method has no empirical support.

### Major (must be fixed for acceptance)

**M1. "Exact inference at treewidth cost" is not guaranteed.** ✓ *(R3 M1)*
- Thm 2 bounds the program by the width w of the tree CJT builds, and no result relates w to the moral treewidth. Verified counterexamples run through the paper's own procedure:
  - **DAG ladder of treewidth ≤ 3:** the ordered-tree width is 6 at n=11 and 10 at n=19 (k+1). Renaming the atoms gives width 4 at both sizes (re-run ✓), because the code breaks ties with `lexicographical_topological_sort`. Tractability thus depends on atom names. The min-fill route widens to n−1 and at n=19 relaxes 17 assertions, so H3 fails.
  - **Collider chain plus one compound node:** the ordered tree is rejected globally, and min-fill widens to a single cluster of all n atoms (the 2^n program) for n = 7…13. Beyond the budget, CJT relaxes and is no longer exact, at treewidth 3.
- The §3 title, l.241–243, the abstract and the introduction all overstate this.

**M2. CVE and IVBP, as specified with their stated tolerances, are not exact under strong evidence.** ✓ *(R5 Issues 1–2)*
- The "Numerical tolerances" paragraph (l.3172–3190), cited by the proofs, says "each fallback keeps rows, and keeping a row is always sound". This is false. These steps *remove* genuine extreme points when a potential spans more than about 12 orders of magnitude:
  - the 15-decimal ray rounding and the absolute 1e-12 SVD rank cut in hull pruning;
  - IVBP's 12-decimal vertex merge.
- Counterexample (`/tmp/icmlreview/r5/star3.lcn`): a fully realizable tree satisfying every hypothesis of Prop. 2, with 80 aligned evidence atoms. Truth P(A|e) ∈ [0.0499, 0.9244] (analytic; CDVE attains both endpoints). **CVE returns the point 0.4185; IVBP returns [1, 1] with `exact=True`** (re-run ✓).
- A 3-node CN with root vertices of about 1e-14 also makes IVBP report an empty belief although P̄(e) = 2e-14 > 0, contradicting thm:ibp Step 5.
- The reported experiments have no evidence and are unlikely to be affected, but the "any evidence" guarantee is false for the algorithms as specified.

**M3. Overclaiming and internal contradictions in the abstract, introduction, Summary and Conclusion.** ✓ *(R1 M2, R4 M2, R6 M5, R2 M7)*
- "They remain sound" off-class: Prop. 3 itself says CVE_ε and CDVE have "no determined relation" there. Loopy IVBP has no guarantee and is outer on only 90.5% (nr_dag) and 99.1% (real) of atoms.
- "CDVE and IVBP reach the exact bounds in seconds at n=100" (l.495) contradicts l.486, which says loopy IVBP "is neither an outer nor an inner bound".
- "The compiled methods match the certified bounds within seconds": CVE takes 792 s at dag n=100 (2/10 solved) and solves nothing at ktree n=100.
- "As predicted, CVE, CVE_ε and CDVE return the same intervals" (l.492): no result predicts CDVE = CVE off-class.
- The abstract omits that the prior method ARIEL is about 10× more accurate than every compiled method off-class:

  | set | ARIEL MAE | CVE MAE |
  |---|---|---|
  | nr_dag | 0.004 | 0.039 |
  | nr_tree | 0.001 | 0.041 |
  | real | 0.011 | 0.135 |

  (Also raised at ICLR.)
- "Characterize the family-realizable LCNs on which this preserves the exact bounds": only sentence realizability is characterized (`lem:invariance`); Prop. 2 is a sufficient condition.
- "The global solver, not the formulation, is what makes the bounds trustworthy": on tree and ktree ipopt is also exact because the programs are LPs.

**M4. Novelty is overstated, and positioning against the closest prior work is missing.** *(R2 M1, R2 M4, R2 M5, R1 M4; also raised at ICLR by all three reviewers)*
- CJT's reconstruction step is the junction-tree / Vorob'ev theorem, as used in correlative-sparsity lifts. Lemma `lem:reduce` is the global Markov property plus semi-graphoid axioms. `prop:ordered` is the ordered Markov property ⇔ DAG factorization. The genuinely new part is the LMC triage, which the paper should foreground.
- CVE is Mauá et al. (2012/2020). IVBP is convex-set propagation (Cano–Moral), reducing to 2U for binary nodes. CDVE is ApproxLP with Dinkelbach steps. Compound nodes add nothing beyond an ordinary multi-valued CN. The paper never says which part of each method or proof is new.
- Family realizability is close to definitional: a fully realizable LCN is essentially a separately specified credal network. Its relation to separate vs. extensive specification (Antonucci & Zaffalon 2008) is not discussed.
- Cite and position against the references listed above. The statement "exact inference has so far required a nonconvex program over all 2^n joint states" ignores the multilinear and factorized formulations.

**M5. Validation of the reference is thin, and some observed guarantee violations are unexplained.** ✓ *(R6 M2, R6 M8, R4 M3, R2 M6)*
- The paper's own method is the ground truth. Independent confirmation covers only the 2^n program up to n ≈ 6 and the three smallest realistic LCNs.
- Uncertified endpoints are dropped. On the family-realizable sets CVE is provably exact, so it could score the 920 uncertified dag_large endpoints and check that every SCIP dual bound lies on the correct side. This is not done.
- Three family-realizable endpoints miss by up to 2.2e-4, more than twice the 1e-4 certification tolerance, yet are called "of the order of the tolerance".
- CVE is outer on only 99.9% of the nr_dag atoms, where Prop. 1 guarantees 100% for DAG-structured LCNs. At n=20, m=0 (fully realizable) CVE is outer on 99.5% and CDVE on 98.9%. These cases are presented as confirming the theory and are not explained.
- The compiled methods return non-trivial intervals on the three *inconsistent* application chains (D_LCN = ∅). The text notes this, but it means the compiled route can silently answer an empty model.

**M6. Weak or missing baselines.** *(R6 M4, R2 minor)*
- The exact 2^n baseline is formulated naively: dense raw LMC equalities, SCIP only, a short per-solve budget. SCIP takes 466 s on dag n=5 (32 variables) but 0.56 s on `toy`, which points to model scaling rather than inherent hardness. There is no ablation of the joint program with CJT's ordered rows, which would separate "2^n variables" from "redundant LMC system".
- Missing exact baselines: a factorized multilinear/MILP credal formulation (de Campos & Cozman) on the realizable sets, and other global solvers (Gurobi nonconvex, BARON, Couenne).
- Missing approximate baselines: L2U/GL2U and Monte-Carlo vertex sampling, both available in pyAgrum, already a dependency (`gum.CNLoopyPropagation`, `gum.CNMonteCarloSampling`), and the original ApproxLP.
- ARIEL runs with a 10-iteration cap and its convergence is not reported.

**M7. Undisclosed budget split and weak statistics.** ✓ *(R6 M3, R6 M7)*
- `experiments/run_algorithm.py::per_solve_limit` gives each SCIP/ipopt endpoint solve 0.9·3600/(2n) s: 16 s at n=100, 162 s at n=10. App. I.1 states only "3600 seconds per run" (✓). "Every solve reaches the time limit" therefore means 16–162 s, and the joint baseline got the same treatment.
- 10 instances per cell, no confidence intervals, and SDs over correlated atoms (pseudo-replication).
- CVE's dag n=100 median is over 2/10 solved instances and is plotted unmarked.
- The nr tables use means while everything else uses medians.
- "Median 19 s at m=0, 168 at m=8" appears in no table, and the reported means at n=20 are flat (≈ 290 s).
- dag_small n=10 and dag_large n=10, drawn from the same distribution, differ about 100× in median reference time (0.96 vs 91.7 s), which is unexplained.

**M8. The target set D_LCN is not fully specified.** ✓ *(R3 M2, R4 m1–m2, R4 M5, R3 m6)*
- de_P is never defined (✓).
- "A formula node per formula" is ambiguous. If identical formulas share a node, then P(X|Y∧Z) and P(Y∧Z|U) make U a parent of X, and Lemma 4(i) fails. The code uses per-sentence nodes, which the definition must state.
- "LMC(LCN) coincides with LMC(C)" (l.229) is false as stated. Example: in C−D−E, E→F, the code's LMC(LCN) gives (C⟂E,F|D) and (D⟂F|C,E), while LMC(C) gives (C⟂E|D) only.

**M9. The body is not self-contained, the notation is overloaded, and the figures are hard to read.** *(R1 M1, M5, M6, M7, M10; notation drift also raised at ICLR)*
- 53 of the 79 references in the body point into the appendix. Objects used in the body but defined only in the appendix:
  - g_s;
  - K_{v,π} (Def. 9);
  - conditional bounds (Def. 5);
  - the "box fallback";
  - N_v.
- Appendix results are renumbered (Thm 1 = Thm 3, Prop. 1 = Prop. 5, …).
- Overloaded symbols:
  - ρ: the read-off map vs. joints on the family scope;
  - C: a cluster, an atom, and the number of pairs;
  - E: the evidence set vs. the earthquake atom;
  - m: the number of components vs. the number of added sentences;
  - D: the CN DAG, the component DAG, and an atom;
  - five "parent" notations;
  - "row": a CPT row, a constraint, and an independence constraint.
- The running example's junction tree lists clusters {E,A} and {E} that are subsets of {B,E,A}, so it looks wrong. The example never shows a CJT-vs-compiled result, although it is non-realizable and would illustrate §4.2 perfectly.
- Fig. 3 is scaled ×0.52, so its fonts print at 4–5 pt, and on its linear axis four methods are "hidden on the zero line".
- Table 2 mixes MAE over all sizes with time at n=100, and puts certification percentages in an MAE column.
- There is no formal algorithm in the main text (also raised at ICLR).

**M10. Significance and venue fit; the paper does too much.** *(R2 M8–M9, R1 M9)*
- Two contributions (CJT; compilation, realizability and three algorithms) plus a counterexample zoo make the message diffuse, and the paper leans on 63 appendix pages.
- The motivation for ML is one generic sentence. The "realistic" LCNs are small (≤ 24 atoms) hand-built or templated models. There is no learning component and no downstream decision is affected.
- ICML reviewers outside imprecise probability will read this as a UAI/IJAR/KR paper unless the case is made concretely.

### Minor

- **m1. Tolerances:** certification is at an absolute gap of 1e-4, accuracy is reported as "MAE < 1e-5", and SCIP's 1e-6 feasibility tolerance applies on bilinear rows. Use one consistent "exact up to τ" statement. *(R2, R3 m7, R6)*
- **m2. Charnes–Cooper boundedness:** the region stays unbounded whenever min P(e) = 0 (r = 1/P(e)), so spatial branch-and-bound need not close the gap. Say so; use r ≤ 1/ℓ_e when a positive lower bound on P(e) is known. *(R3 m2)*
- **m3. Thm 2 wording:** "suffice", not "are independent". Count the y ≤ r rows. Relaxation imposes ≤ |Y_in| (≤ n, not ≤ w) consequences. State #clusters ≤ m. *(R3 m3, R1 m11)*
- **m4. Leaf pruning (§B.1) never fires:** subsumed root leaves are kept (e.g. C4 = {E} ⊆ C3). Either prune root leaves too or drop the provision. *(R3 m4)*
- **m5. Thm 1's last sentence:** "still outer" also needs H4 and the first half of H3. If H2 fails, the algorithm falls back to the local Direct solver, which is not outer. Distinguish the program from CJT's output. *(R3 m5)*
- **m6. `rem:ipoptinner`:** a local solver gives an inner bound only when H1–H3 hold. *(R3 m1)*
- **m7. Prop. 3:** say over which set P̄(e) > 0 is taken; the "outer for D_LCN" clause needs P̄_{D_LCN}(e) > 0. *(R1 m8, R4 m7, R5)*
- **m8. FPTAS:**
  - it is a theoretical guarantee whose polynomial degree is about 2d^{w*+1}, and in practice the grid merges almost nothing;
  - state an odds-symmetric version;
  - add the hull-reduction cost and the doubly exponential input-potential size to Table 1 and `thm:cve-cplx`;
  - qhull's default options may also drop near-coplanar vertices.

  *(R5 Issues 3–5)*
- **m9. `exact_local_sets` is incomplete:** single-atom fallbacks that widen an interval are not recorded in `inexact_rows`, and polytope rows are accepted within 1e-7 on the inner side. State this as a tolerance on K^true ⊆ K. *(R4 m6)*
- **m10. Gap B description (App. A.4)** omits cross-family LMC from children of part of a compound parent. `lmc_path`'s "no finite CN represents it" needs a proof or softer wording. *(R4 m3–m4)*
- **m11. Text/table mismatches:**
  - "within 3e-3" (Fig. 3 caption) vs. "2e-3" (text);
  - "matches every certified endpoint" followed by "three miss";
  - "hundreds of times slower" but `toy` is faster with the joint program (0.56 vs 0.81 s);
  - "within 90 s" vs. 90.4 s;
  - "every endpoint on trees" but nr_tree is 99.7%;
  - "CJT_ipopt degrades with m" is false at dag n=20.

  *(R6)*
- **m12. Width ratio:** a mean of per-atom ratios with a 1e-12 floor is dominated by tiny reference widths; use a median or the ratio of sums. *(R6)*
- **m13. Hardware and limits underspecified:** no CPU model; heterogeneous nodes; the realistic set ran on a different machine; RLIMIT_AS penalizes numpy/qhull. *(R6)*
- **m14. No parameter sweeps:** ε (only 0.01), CDVE's R (`cdve_r0` exists), ARIEL iterations (`ariel_it20` exists). *(R6)*
- **m15. Realistic-set provenance:**
  - "application-style … maintenance and referral chains" is never sourced;
  - the BN-based LCNs were "made consistent by widening", using a local-solver oracle that treats a timeout as consistent;
  - LCNs from prior work (`factual`, `smokers`) are unused.

  *(R6, R1 M8)*
- **m16. Titles:**
  - "Advances in …" is uninformative;
  - §3 "at Treewidth Cost" is an overclaim (M1);
  - §4 "Approximate Inference via …" contradicts the content, since CVE is exact.

  *(R1 m1–m3)*
- **m17. Forward references and opaque sentences:**
  - forward references: H1–H4 are used before Thm 1; "relaxed", "outer" and "inner" are used before they are defined;
  - undefined acronyms: ARIEL, FPTAS, 2U/L2U/GL2U;
  - telegraphic sentences: l.148, 229, 387, 420.

  *(R1 m4, m6)*
- **m18. Style:** CJT/\textsc{CJT}; "engine" vs. "algorithm"; the long §4.3 and result paragraphs; the cramped CJT program display; the Impact Statement grammar ("none which"). *(R1 m5, m7, m13, m14)*
- **m19. Typos and small errors:**
  - `lem:vertexprod` proof uses "a" for the indicator h;
  - CDVE's "per-state range of posteriors" for compound nodes is inconsistent with the per-atom objective;
  - §4.3 says every query-free potential is reduced, but input potentials are not.

  *(R5 Issue 6)*
- **m20. Bibliography:** only 33 references are cited; several relevant `ref.bib` entries (Cano & Moral 2002, de Campos & Cozman 2005, Nilsson, Andersen & Hooker, Lukasiewicz, the authors' own credal MAP papers) are uncited; the formatting is inconsistent (also raised at ICLR). *(R2)*

---

## Questions for Authors

1. What is the distribution of reference widths on the family-realizable sets, and how do the conclusions change with an interval on *every* parent configuration?
2. Excluding the LP cases (tree and ktree), how many instances with a genuinely nonconvex CJT program and non-realizable sentences are fully certified, at what n, and with what per-solve budget?
3. On the family-realizable DAGs, do the SCIP dual bounds of the 920 uncertified endpoints lie on the correct side of CVE's exact values? Why not use CVE as the reference there?
4. Which atoms make up CVE's non-outer 0.1% (nr_dag) and 0.5% (dag n=20, m=0), and how large are the misses? Is it tolerance, or a bug?
5. Why are there no experiments with evidence or with compound components? How often does H4 fail, and is the augmented route ever certified exact?
6. Is there a bound on the built width w in terms of the moral treewidth, at least for DAG-structured LCNs? Why is the reverse topological order lexicographic rather than min-fill?
7. Can you give a checkable sufficient condition for "factorizing" on compound LCNs, and how does the reported counterexample, which passes every check of `realizability_report`, fit your claims?
8. Will the absolute rounding and rank tolerances in CVE and IVBP be replaced by scale-aware tests, or will the theorems be restricted to exact arithmetic?
9. How does CJT compare with de Campos & Cozman's VE-structured multilinear programs and with a junction-tree-level Sherali–Adams or moment relaxation?
10. Why were the nine judicial models excluded rather than reported as failures? Does any global solver certify them, or `alarm`?
11. What is de_P exactly, and are formula nodes shared across sentences?
12. Which parts of the compilation and of CVE, IVBP and CDVE are new relative to Marinescu et al. 2022/2023, Mauá et al. 2012/2020, Cano–Moral, 2U and ApproxLP?

---

## Overall Recommendation: **2: Weak reject**

The mathematics is unusually careful. Three independent theory reviews found no error in any main theorem in exact arithmetic, and the LMC triage and the realizability analysis are worthwhile contributions to LCN inference.

The paper as submitted does not support its headline claims:
- the format problems (C1) risk a desk rejection;
- the scalability and accuracy evidence comes from LP-type, near-vacuous, in-class benchmarks (C2);
- the advertised generality (chain graphs, evidence, treewidth cost) is untested or demonstrably fails (C3, M1);
- the compiled algorithms are not exact under strong evidence as specified (M2);
- the abstract claims soundness the theorems do not deliver (M3);
- the novelty relative to junction-tree / correlative-sparsity lifts and to existing credal-network algorithms is not established (M4).

**What would change the score:**
- Fixing C1 and M3, plus the definitional gaps in M8, gives a correct, honest paper. Still a 2–3, limited by C2 and M4.
- New experiments (C2: dense CPT intervals, treewidth sweeps, nonconvex non-realizable sets at scale, all realistic instances; C3: evidence and compound components), the tolerance fix (M2), and explicit positioning against de Campos–Cozman and correlative sparsity (M4) would move it to **3 (Weak accept)**.
- A proven width bound for DAG-structured LCNs (M1), or a focused CJT paper with a hard nonconvex benchmark, could reach **4**.

**Confidence: 4.** The review is backed by checked proofs, reproduced counterexamples and cross-checked numbers. Some of the related-work citations were recalled from memory and should be verified.

---

## Appendix A: Aspect reports (condensed)

Scratch artifacts for every verified item are in `/tmp/icmlreview/` (`r3/`, `r4/`, `r5/`, `r6/`). They are scratch files, not part of the repository.

### R1 — Presentation (score 2/4)
- **Critical**
  - The page limit is exceeded by about 1.3 columns.
  - The stale and false "Note on this revision" (l.542) and the bug-history text (l.1261–1265).
- **Major**
  - The body is not self-contained: 53/79 references point into the appendix, and g_s, K_{v,π}, Def. 4–5, the box fallback and N_v are appendix-only.
  - Overclaims in the abstract, Summary and Conclusion against Table 2.
  - Chain-graph, evidence and min-fill machinery never exercised.
  - Contributions not separated from prior work; missing PSAT and multilinear credal literature.
  - Overloaded notation (ρ, N, C, E, A, m, D, five parent notations, "row").
  - The running example's non-maximal clusters, its raster figures with ~5 pt numbers, and its name colliding with the `alarm` benchmark.
  - Fig. 3 and Table 2 hard to read and not standalone; no CJT row in Table 1.
  - The evaluation design (self-reference, the 0.1% violations, the `real` exclusions) is not explained in the body.
  - The ICML relevance case is thin.
  - The appendix reads as software documentation (about 20 code identifiers, repository paths, duplicated background, nearly empty pages, no roadmap).
- **Minor**
  - Titles: the paper title, and the §3 and §4 titles.
  - Forward references.
  - The cramped program display.
  - Telegraphic sentences.
  - Long paragraphs.
  - Prop. 3's P̄(e).
  - The terse Table 1.
  - The IVBP name.
  - Thm 2's hidden #clusters ≤ m.
  - Fig. 1 placement.
  - Styling, and the Impact Statement grammar.
  - The appendix figure legends.

### R2 — Contribution and significance (significance 2/4, originality 2/4, overall Weak reject)
- **Critical**
  - The scalability headline is LP solving on near-vacuous benchmarks (0 nonlinear rows on tree/ktree; median reference width 0.91–1.00).
  - Where CJT scales it is not needed (CDVE matches in 5.7 s versus CJT's 787 s on realizable DAGs), and where it is needed it does not scale (fails on 10–11-atom models; excluded judicial models).
- **Major**
  - CJT's exactness is the standard junction-tree / correlative-sparsity argument, and de Campos & Cozman 2004 is uncited.
  - The chain-graph generality is never exercised and degenerates on compound components (smokers gives one 9-atom cluster).
  - No experiments with evidence.
  - CVE, IVBP and CDVE are existing algorithms (Mauá; Cano–Moral; ApproxLP / hill climbing).
  - Family realizability is close to definitional (separate specification; Antonucci & Zaffalon 2008).
  - Reference validation is thin, and the 0.1% CVE outer misses are unexplained.
  - Overclaims ("exact bounds in seconds", "certifies every endpoint on 3-trees", "only 2^n so far").
  - Packaging: 72 pages, a stale revision note, two papers in one.
  - Significance and venue fit: one group's niche formalism; toy realistic models.
- **Minor**
  - Tolerance mismatch.
  - Cleared vs. ratio semantics across baselines.
  - Strawman 2^n baseline.
  - Solve count is unstated.
  - Table 1's CDVE time bound and C(ε).
  - Thin bibliography.
- Also provided the essential-reference list above.

### R3 — CJT theory (soundness 3/4)
- **Verdict:** all main results are correct.
  - Lemma 6 (reconstruction with null separators), Lemma 5 (Helly), Lemma 1(v) (factorization ⇒ G*-separation), Lemma 7 (exact reduction without positivity), Prop. 4, and Thm 1/3 (both inclusions; the Charnes–Cooper bijection; r ≥ 1 and y ≤ r valid).
  - Empirically: SCIP-certified optima on 38 atoms of 10 random 5-atom LCNs, with compound nodes and evidence, reconstruct to members of D_LCN with no violation at 1e-5.
  - Reproduced the worked example (4 clusters, 22 variables, 24 constraints, the endpoints) and `ex:dropped` (0.022727).
- **Major M1 (verified):** no width-to-treewidth bound.
  - Ladder DAG: width 6/10 vs. 4 by atom renaming; the cause is the lexicographic tie-break.
  - Collider chain plus a compound node: a single n-atom cluster; relaxation beyond the budget.
  - Fixes: a min-fill reverse topological order, a hybrid triage, a proven bound for DAG LCNs.
- **Major M2 (verified):** de_P undefined; formula-node identity ambiguous.
- **Minor m1–m7:** ipopt-inner remark; Charnes–Cooper unboundedness at min P(e) = 0; Thm 2 wording; leaf pruning never fires; Thm 1's "still outer" conditions; LMC(LCN) vs. LMC(C) only up to symmetry; tolerance-level certificates.

### R4 — Compilation and family realizability (soundness 3/4)
- **Verdict:** no false theorem. Lemma hull, dag, marg, invariance and noGapA, and Prop. inclusion and suff, all follow from their hypotheses. The counterexamples were re-derived (box P(C) = [0.32, 0.58]; lmc_evidence [0.5196, 0.9182]; fr5 P(x4) = [0.001414, 0.9212]; loopyexact).
- **Major M1 (verified):** the "factorizing" hypothesis cannot be checked and fails readily for compound LCNs. Counterexample `nonfact_fr.lcn`: every `realizability_report` check is True, yet CVE gives [0.3, 0.7] against SCIP's [0, 1] for P(C|Z=1). The running alarm example is non-factorizing.
- **Major M2 (verified):** "sound" is claimed beyond what is proved (CVE_ε, CDVE, loopy IVBP).
- **M3 (suspected):** the non-outer rates contradict the propositions they are said to confirm.
- **M4:** "each hypothesis is needed" is not shown separately for realizability and factorization.
- **M5:** LMC(LCN) ≠ LMC(C) as assertion sets.
- **Minor:** de_P undefined; formula nodes per occurrence; Gap B incomplete; `lmc_path` overstated; "characterize" too strong; `exact_local_sets` incomplete; Prop. 3's P̄(e).

### R5 — Credal-network algorithms (soundness 3/4)
- **Verdict:** the exact-arithmetic theory holds (covering calculus, the projectivity sandwich, the Dinkelbach step, the CDVE inner guarantee, the N count matching `_count_quotients`). A randomized brute-force check over 36 vertex re-draws (alarm, compound and polytree/dag/ktree n=5, 0–3 evidence atoms) found no mismatch for CVE, IVBP (where it claims exact) or CVE_ε, and CDVE was always inner.
- **Major Issue 1 (verified):** CVE hull pruning (15-decimal rounding, absolute 1e-12 rank cut) removes extreme rays. On `star3.lcn` (a realizable tree with 80 aligned evidence atoms) CVE gives the point 0.4185 against the truth [0.0499, 0.9244]; removing the tolerances restores exactness.
- **Major Issue 2 (verified):** IVBP's 12-decimal merge zeroes positive mass. It gives [1, 1] with `exact=True` on star3; [0, 0] with `exact=True` on a 3-node CN with 1e-14 masses; and a spurious empty belief when P̄(e) = 2e-14 > 0.
- **Minor:**
  - qhull default options;
  - hidden exponential factors in the complexity statements;
  - the FPTAS is asymmetric and should be stated on odds;
  - statement gaps and typos.

### R6 — Experimental evaluation (score 2/4)
- **Critical C1 (verified):** the family-realizable benchmarks are nearly vacuous. Mean width is 0.82–0.97, 70% of ktree n=10 atoms span about [0.01, 0.99], and the trivial [0, 1] answer scores MAE 0.014–0.09.
- **Critical C2:** no evidence experiments; only `results/real/ev0` exists.
- **Major**
  - No chain-graph structure tested.
  - Selection bias: uncertified endpoints dropped (dag n=100: 70% of endpoints certified, 0/10 instances); realistic-set certification 51% with the excluded judicial models.
  - An undisclosed per-solve limit of 0.9·3600/(2n).
  - Weak baselines: naive 2^n formulation, no L2U/MC/ApproxLP/multilinear exact, ARIEL untuned.
  - Off-class, ARIEL is about 10× more accurate, and "sound" is overstated.
  - "Certifies at scale" rests on LP instances, and treewidth is never above 3.
  - Weak statistics (n=10 per cell, pseudo-replication, survivor medians, the flat means vs. the claimed median growth).
  - The tolerance does not justify "exact by construction" (misses of 2.2e-4).
- **Minor**
  - Text/table mismatches.
  - Table 2 ambiguity.
  - The width-ratio statistic.
  - Hardware details.
  - No parameter sweeps.
  - Realistic-set provenance and the consistency oracle.
  - Raw synthetic records missing from the repository.
  - Figure scales.
- A claim-by-claim table, summarized in "Claims and Evidence" above.
