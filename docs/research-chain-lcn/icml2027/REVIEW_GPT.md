**Third ICML review — 9 December 2026**

Paper: “Advances in Marginal Inference for Chain-Graph Logical Credal Networks.”

This review examines the revised manuscript, its 83-page PDF, theoretical arguments, generated tables/audit CSVs, and relevant implementation and analysis code. Three specialist reviewers independently examined theory, experiments, and presentation. The second review is preserved in REVIEW_GPT_ROUND2.md; the completed four-issue implementation plan is preserved in FIXES_GPT_ROUND2_IMPLEMENTED.md. FIXES_GPT.md contains the remaining recommendations from this review.

Scope follows the author's decisions: retain ARIEL and the previous full-joint methods; exclude L2U and CN-MC. The dedicated treewidth sweep and remote results remain outside this review. The ordinary instance-description table is reviewed because it supports the main evaluation. No manuscript, inference code, or publication artifacts were changed during this pass, and no experimental grid was rerun.

**Overall assessment**

My recommendation is now **weak accept (6/10)**. The four principal objections from the second review have been addressed. I found no new blocking flaw in the inspected CJT exactness proof, compilation inclusion/sufficiency arguments, or ideal CVE/IVBP/CDVE guarantees. The numerical claims now have substantially clearer scope.

The remaining concerns are a concrete missing-data bug in the instance table, insufficient presentation of the existing sensitivity results, separation of measured and current software, and several localized formal/editorial corrections. These should be fixed, but they do not presently overturn the central formulation contribution or the no-evidence comparison. Confidence is high in the source/data findings and moderate in the overall ICML significance assessment. This is not formal verification or an exhaustive novelty survey.

**Disposition of the previous four main issues**

| Previous issue | Current disposition | Evidence checked |
|---|---|---|
| R2.1: residual checks described as exact feasibility | Resolved within the numerical-results policy | Explicit tolerance/completeness metadata; separate encoded-zero classification; numerical forensic language at main.tex:4721 and :4752–4756 |
| R2.2: unpaired cut comparison | Resolved | Certification table and prose consume the same matched-task summary, including failures and actual evidence/request identity |
| R2.3: nonbinding cuts treated as independent | Resolved | Application-based provenance, separate binding diagnostic, and conservative `--distrust-cuts` treatment of applied/unknown cuts |
| R2.4: bound transfer from an empty LCN set | Resolved | Nonempty-model/positive-evidence conditions in the main and appendix propositions; feasible-root qualification and explicit inconsistency counterexample |

The reconciled evidence comparisons are **59/300 versus 169/300** for dense trees and **39/300 versus 170/300** for dense polytrees. The extra 120 cut-only attempts in each class are reported separately. Of 164,308 numerically certified evidence endpoints in the main-class cut runs, 82,770 received a cut and 81,538 did not; the 4,477 nonbinding applied cuts remain in the dependent category.

The forensic audit contains 1,644 selected checks: 1,525 numerical passes, 94 above tolerance, and 25 unknown. All 1,212 eligible numerical-reference checks have positive residuals and are no longer called exact feasibility certificates. The reference audit retains the same 542 exclusions across 93 instance–evidence pairs. Closing R2.1 means that the evidence is now accurately described; it does not independently validate the archived solver duals.

**Strengths**

1. **The primary technical contribution is clear.** CJT replaces full-joint state variables with cluster marginals and combines separator reconstruction with locally enforced logical and independence constraints. The sufficient exactness conditions and assertion-discharge construction give more than an implementation heuristic. The paper now distinguishes constructed-width formulation size from nonconvex optimization runtime.

2. **The central proof structure is credible.** The CJT proof establishes equality of cluster projections without assuming that every original LCN member factorizes over the chosen junction tree. It addresses zero separators and the Charnes–Cooper transformation. The compilation argument separates local-set widening, independent row choices, factorization, and product-Markov conditions. Its conditional local sets are shown closed through a polyhedral projection, and the revised empty-set treatment is correct.

3. **The credal inference guarantees are appropriately scoped and attributed.** CVE's covering invariant preserves both endpoints and definedness; the positive-evidence FPTAS argument is sound. IVBP's disjoint parameter blocks justify projective hull propagation on a forest. CDVE's positive-evidence starts and accepted coordinate moves support its ideal inner-bound claim. Established CVE, belief propagation, and ApproxLP ideas are credited rather than presented as wholly new inference principles.

4. **The main empirical advantage remains meaningful.** On the common 480 small synthetic instances, CJT completes 467, compared with 109 for full-joint SCIP and 232 for the ordered-row joint variant. The paper correctly treats that ablation as evidence of improved solved coverage rather than a decomposition of runtime. Where both full-joint and CJT solves finish, their reported optima agree closely.

5. **The analysis is more transparent and conservative.** Failed attempts remain in denominators, missing records are distinguished from failures, invalid outputs are rejected, and questioned references are masked consistently. Numerical tolerances and applied-cut dependencies are explicit. No-evidence and conditional solver validation are distinguished, and difficult compound models appear in a separate stress analysis.

6. **The available sensitivity data support a useful qualitative result.** On common endpoints, ARIEL is more accurate than CVE without evidence in all four realistic classes, while CVE is more accurate with evidence at both endpoints. That reversal also persists on fixed query support across evidence levels. This strengthens the interpretation, although the surviving fixed-support population is small and needs to be shown in the paper.

**Remaining weaknesses and repairs**

**R3.1 — The ordinary instance table loses every constructed-width statistic. Moderate reporting/analysis bug; high confidence. Newly identified.**

Table 9 (`outputs_v2/class-instances.tex`, caption at main.tex:4714) promises mean/range statistics for CJT's constructed width, but both width entries are `--` for every one of its 16 subclasses. The generator at make_class_artifacts.py:826–830 takes `POPULATION.get(k)` before the CJT reference record and then reads `nlp_stats` from that generic exemplar. The exemplars are commonly ARIEL records, which do not contain CJT program statistics.

The widths are available in the archive for **all 2,071 no-evidence tasks represented by these rows**. For example, realizable/dense trees have width 1, their k-tree counterparts width 3, and the almost-realizable k-trees range from 3 to 7. The application ranges are 2–9 for Emergency, 2–5 for Healthcare, and 2–3 for Operations. Thus the dashes are an analysis omission, not missing experiments.

This matters because the paper explains performance through constructed width, hosted scopes, and bilinear constraints, and explicitly directs readers to this table for structural characteristics. This is the ordinary class-description table, not the deferred dedicated sweep. I do not attribute the bug specifically to the most recent four fixes.

**Repair:** retain the population-based instance counts, but obtain CJT width metadata from the matching CJT record independently of which method supplied the population exemplar. Keep failed/no-reference tasks in the population; mark genuinely unavailable widths separately and expose their count. Regenerate the table and add a focused regression with a non-CJT exemplar plus available CJT metadata.

**R3.2 — The strongest existing sensitivity result and its small support are still outside the paper. Moderate evidence/presentation limitation; high confidence. Carries forward R2.5.**

main.tex:572, :4662, and :5006 refer readers to CSVs without stating their main results. This leaves the conditional-accuracy interpretation dependent on tables/figures whose scored populations change with method and evidence. The text acknowledges this selection effect, but the reader should also see the available matched-support evidence and how little of the original population survives it.

| Fixed-support panel across displayed evidence levels | Lower endpoints / base models | Upper endpoints / base models | Original model files |
|---|---:|---:|---:|
| Dense synthetic | 45 / 26 | 54 / 34 | 240 |
| BN-derived/application-inspired | 70 / 23 | 76 / 25 | 243 |

On the fixed realistic lower endpoints, CVE/ARIEL MAE changes from **0.10693/0.00376** without evidence to **0.04109/0.18899** with three evidence atoms. On the fixed upper endpoints, it changes from **0.33950/0** to **0.07981/0.56312**. The reversal therefore survives unchanged query support, but rests on only 23–25 base models. The main evidence figure has just 4% retained realistic upper-reference coverage at three evidence atoms.

**Repair:** generate a compact appendix table with common-support and fixed-support MAEs, endpoint counts, and base-model counts, and summarize the restricted result in one main-text sentence. Keep the different lower/upper populations explicit. This is an existing-data reporting fix, not a request for a full rerun. The small intersection limits external generalization even after it is reported correctly.

**R3.3 — Measured software and the supplied current implementation need an explicit boundary. Moderate reproducibility issue; high confidence. Carries forward R2.6.**

The manuscript's Software and Data statement (main.tex:664–666) only says code and instances are included. Setup describes per-family HiGHS compilation (:4650), while the supplied compiler now defaults to direct interval extraction on eligible binary DAGs (`credal_network.py:303`, :438–440). The current CJT also includes revised conservative conditional safeguards. These changes were not used to produce the historical grid's runtimes and outputs.

Historical provenance is available: `data/README.md:3–13` identifies the frozen archive, tag `icml2027-grid-2026-12-01`, phase-3 commit `7a8f291`, and evidence-fix commit `02d5ea3`. The problem is failure to connect those measured versions to the current source in the paper, not an absence of all historical provenance. A current smoke check also confirmed that an ordinary CVE run can use `direct_dag_intervals` without emitting `compilation_method` in its result; only the separate compile/enumerate branches currently record that field (`experiments/run_algorithm.py:616`, :694, versus :785–802).

There is a separate stale sentence in `docs/research-chain-lcn/icml2027/data/README.md:18–19`: it says Supreme Court instances are excluded from the paper, although they now appear in the stress table.

**Repair:** identify the measured snapshots and reanalysis commands in the manuscript/artifact documentation, explicitly distinguish unmeasured implementation changes, and record the actual compiler mode in future ordinary inference results. Correct the stress-set description. Preserve archived timings; do not label them as measurements of the new compiler, or require a new grid merely to document the distinction.

**R3.4 — A small formal consistency pass remains. Moderate definition issue plus minor proof/bookkeeping omissions; high confidence. Mostly carries forward R2.7.**

- **Chain components (main.tex:323–328).** The partition definition does not require connected blocks. The empty graph on A,B admits both singleton blocks and the block {A,B}, so the stated definition does not determine a unique component DAG. The appendix pipeline correctly contracts connected components of the undirected subgraph. Use that canonical definition in the main text and qualify the claim that an undirected graph has one component by connectedness. This does not invalidate the proofs for their fixed constructed tree/DAG.
- **Compound-query CVE cost (:3755–3757, :3787; main table :540–541).** The theorem gives a per-query-node elimination bound, but the algorithm scans each atom of a compound query node separately (:3617–3620). With A_Z atoms, the described read-off adds O(A_Z C d). For m=1, C=1 and d=2^{A_Z}, separate atom scans cost O(d log d), while the displayed expression is O(d). Add the term, change the stated scope, or give a shared aggregation argument. This is bookkeeping, not an inference-correctness counterexample.
- **FPTAS proof (:4014–4025).** It chooses an extremizing positive-denominator pair immediately, although the proposition also covers impossible evidence. Add the empty-positive-pair case: both algorithms return [0,1], and the inequalities hold. The nonempty-case argument can stay unchanged.
- **Scope/wording details.** Qualify introductory attainment by consistency (:343–346); say the *parent marginals* have full support in the characterization proof (:2797); close the HiGHS parenthesis (:2982); use 0 < delta <= 1 in the probability perturbation example (:3231). Reconcile “factorizing property is not tested” for compound components (:1239–1240) with the sufficient true/unknown test described at :3244–3255. Qualify the “sound fallback” summary (:1018) by exact or validated outward coordinate bounds, consistently with :2990–2999.

**Repair:** make these targeted definition, proof-branch, complexity, and terminology corrections together. They should not be reported as a newly discovered failure of the central CJT or compilation results. Existing boundary-case tests should be reused; prose/notation corrections do not require new implementation-mirroring tests.

**R3.5 — The abstract's speed statement is too broad, and the main accuracy table is hard to scan. Minor/editorial; high confidence in the concrete comparison. Carries forward R2.8.**

The abstract (:133–135) says compiled inference is faster “on the evaluated instances.” Table 2 is heterogeneous: realistic CVE averages 277 s with 67% completion, CDVE 90 s with 90% completion, and CJT 72 s among completed certified runs. These are different completion subsets, so they also do not establish a paired speed ranking. Several synthetic classes clearly favor compiled inference; name that scope instead of suggesting uniform improvement.

Table 2 has 19 columns and pools R and D, despite their median reference-interval widths being 1.00 and 0.27. Many rounded-zero errors in the nearly vacuous regime make pooled accuracy less informative. The current table is readable when enlarged and is not clipped, but a dense-focused or visibly separated R/D summary would communicate the accuracy result better.

**Repair:** narrow the speed sentence. Optionally simplify the main table or emphasize dense results, keeping sparse instances as a certification regime and retaining the detailed appendix results. This optional redesign is not necessary to repair the mathematical claims.

**Validation and limits of this review**

- A fresh integrated run passed **177 tests** covering artifact analysis, reference auditing, residual checks, inference safeguards, theory regressions, the harness, and the existing residual-point regression.
- The generated reference/pairing/cut audits reconcile with the figures above. An archive audit found no cross-method actual-evidence mismatches or duplicate run/task keys in the current main-class population; the concern about task identity is not an observed remaining mispairing of these records.
- The existing PDF build log has no unresolved references/citations, overfull boxes, or oversized floats. The presentation reviewer inspected rendered main-text pages 7–9; the main text ends on page 9. No claim about compliance with unpublished/final venue page limits is made.
- Current main.tex SHA-256: `f8517fbfd2a9c7f6771b2952d0cc5d9acdcd933b7654953ff5e8c736932c88bc`. Current main.pdf SHA-256: `d3f4e0c95d8399985141f50addc01a36bb7a7d7a5b6973fb409cf3e1dcbfd6c5`. Source locations refer to this snapshot.
- No demand is made to restore excluded baselines, retrieve remote results, or revise the dedicated treewidth sweep. All necessary reporting/formal corrections above can use the existing local records.
