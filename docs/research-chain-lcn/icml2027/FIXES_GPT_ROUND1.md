**Revision plan — 9 December 2026**

This plan addresses W1–W12 in REVIEW_GPT.md. The implementation status below supersedes the original recommendations where the author narrowed the scope. REVIEW_GPT.md preserves the original assessment; it is not a review of the revised manuscript.

**Implementation status — 9 December 2026**

The authorized revision focuses on theory, analysis, and tables. L2U and CN-MC are excluded from the reported evaluation, with a brief explanation in the paper. ARIEL and the previous full-joint exact method remain. The treewidth-sweep appendix, figure, table, data, and generator are preserved for the author's later update; no Blue Vela results were retrieved.

| Fixes | Implemented revision | Remaining scope or limitation |
|---|---|---|
| F1 | Validity/completeness checks at execution and analysis boundaries; invalid archived outputs retain their raw values and count as failures; removed L2U/CN-MC from publication tables and figures. | CN-MC repair/reruns are superseded by the author's exclusion decision. Invalid records do not establish poor intrinsic inference accuracy. |
| F2 | Chose the numerical-results path: qualified certificates, corrected incumbent/dual forensic reasoning, deterministic graphical product-Markov checking, explicit cut/dual validation metadata, and cut-sensitivity CSV. The reference audit masks 542 questioned endpoints across 93 instance–evidence pairs. | Retained references are numerical, not independently verified exact optima. Unresolved re-solves remain unresolved; no new full solver grid was run. |
| F3–F5 | Corrected the impossible-evidence outer-bound theorem and both proofs/restatements; added a four-atom counterexample and rational regressions; aligned sufficient hypotheses and constructed-width claims; repaired projective affinity, assertion counting, scaling, and Dinkelbach arguments. | The exact-arithmetic results do not provide a uniform floating-point posterior error bound or a polynomial global-solver runtime. |
| F6–F7 | Populations include all archived attempted tasks, including reference failures; conservative formula-preserving deduplication; endpoint/completeness checks; actual percentile intervals clustered by base model; audited coverage, common-support and fixed-evidence-support CSVs. | The archive does not establish which wholly absent tasks were originally planned. Reported denominators therefore describe archived attempts; optional planned-record input is supported. Conditional coverage remains limited. |
| F8 | Main/class tables, numerical macros, figures, and audit CSVs regenerated from the available local archive. | Full archival packaging and recovery of additional sweep records are deferred at the author's request. |
| F9 | Removed the unsupported runtime-cost decomposition; retained the directly observed ordered-row improvement. Added exact binary-family interval extraction with a generic-LP comparison path. | Historical runtimes remain the archived measurements; a local compiler comparison is a diagnostic, not a new paper benchmark. |
| F10–F11 | Described application-inspired models and exclusions accurately; added a separate court-family attempted/finished stress table; credited prior inference machinery and explained CJT's operational steps. | No new application study or broader novelty claim is introduced. |
| F12 | Revised main/appendix tables, separated time units in the algorithm comparison, preserved asymmetric confidence limits, qualified rounded zeros, and rebuilt the manuscript. | Submission-format compliance still depends on the final venue instructions and the author's later result update. |

Generated analysis files are in outputs_v2/csv: reference_audit.csv, population_audit.csv, common_support.csv, cut_sensitivity.csv, fixed_evidence_support.csv, and court_stress.csv. Accuracy scoring excludes audited reference endpoints without changing their historical solver statuses or timings.

Validation includes the theory counterexamples, runtime safeguard regressions, reference-audit/analysis regressions, existing compiler/realizability/CVE/CJT checks, and the experiment harness. The final build and layout checks are recorded at the end of this document.

**Original revision recommendations (with the scope changes above taking precedence)**

The central CJT formulation and most exact-arithmetic results should be retained. First correct result validity and the evaluation population, then rebuild the evidence, and finally rewrite claims against that evidence.

Priority meanings: **P0** blocks reliance on the present evaluation; **P1** is needed for a defensible revised submission; **P2** improves clarity, significance, and presentation. These priorities concern the present claims, not a requirement to implement every conceivable improvement.

| Fix | Review issue | Priority | Concrete output |
|---|---|---|---|
| F1 | W1: invalid/incomplete baseline outputs | P0 | Validated result schema, repaired CN-MC integration, corrected runs and tables |
| F2 | W2: numerical and hypothesis guarantees | P0 | Accurate certificate taxonomy, corrected forensics, cut sensitivity analysis |
| F3 | W3: impossible-evidence theorem exception | P1 | Corrected theorem/corollaries and explicit regression example |
| F4 | W4: assumptions and width overclaims | P1 | Consistent abstract, introduction, theorem summaries, and conclusion |
| F5 | W5: local proof/counting gaps | P1 | Repaired proofs and precise complexity statements |
| F6 | W6: population and reference selection | P0 | Manifest-defined denominators and common-support evaluation |
| F7 | W7: uncertainty estimates | P1 | Correct clustered bootstrap and actual percentile intervals |
| F8 | W8: incomplete artifact snapshot | P1 | Complete versioned archive and clean regeneration procedure |
| F9 | W9: runtime/compilation interpretation | P1 | Paired timing analysis and compiler-cost ablation |
| F10 | W10: application grounding and exclusions | P1 | Accurate scope, disclosed exclusions, and an LCN-specific significance analysis |
| F11 | W11: novelty and algorithm explanation | P2 | Contribution comparison and concise main-paper CJT explanation |
| F12 | W12: final presentation | P2 | Rebuilt, checked submission and reproducibility entry point |

**Recommended execution order**

1. Freeze the current source and record provenance for the existing results. Correct the theorem exception and obvious claim errors immediately, but defer final numerical prose.
2. Implement F1 and F6 together: output validity and the evaluation population must be settled before regenerating metrics.
3. Complete F2, then F7. Separate unresolved numerical questions from established results and recompute uncertainty on the corrected population.
4. Run only the experiments needed by F1, F2, F6, and F9, plus targeted theory/numerical regressions. Restore the missing artifact records through F8.
5. Apply the remaining proof and presentation changes, regenerate all artifacts once, reconcile every claim, and perform the final checks.

**F1 — Repair baseline validation before interpreting CN-MC (W1).**

Start with experiments/run_algorithm.py:_run_pyagrum_cn and the conversion to per-atom results. Reproduce the small invalid record cited in the review. Inspect which targets the pyAgrum engine actually computes, its stopping/status behavior, and the meaning of its uninitialized marginal values. The observed records establish invalid output; the backend root cause still needs diagnosis.

Add a validation boundary before any run can be labeled solved:

- Every requested non-evidence atom has an explicit result or a documented unsupported/failure status.
- Every reported endpoint is finite and lies in [0,1], within a clearly specified numerical tolerance.
- Every interval satisfies lower <= upper. Do not silently swap reversed endpoints or clamp a grossly invalid result into validity.
- Binary complement bounds agree to tolerance where both states are reported. Check vector-level consistency for multivalued outputs.
- For atoms inside compound nodes, compute bounds for the atom event correctly. Separate state-marginal extrema cannot generally be summed to obtain exact event extrema. If the wrapper cannot answer those queries, record them as unsupported and use the correct denominator.
- “Inner” is a guarantee attached to a valid interval from the appropriate inference procedure; it is not inferred merely from two containment inequalities against a reference.

Rerun CN-MC on the affected reported classes after the integration is repaired. In the interim, mark the existing invalid records as failed and exclude their endpoints from accuracy calculations while retaining them in attempted-run denominators. If repair is out of scope for this revision, withdraw the CN-MC accuracy claims and document the unsupported comparison.

**Completion checks:** a precise Bayesian-network case returns its known probabilities; a tiny credal network agrees with explicit sampled joint evaluations and approaches enumerated extrema with sufficient samples; impossible evidence and unsupported compound evidence receive explicit statuses. The reproduced reversed-output example no longer passes validation. A scan of the final reported population finds no successful invalid or incomplete run. Regenerate CN-MC MAE, timing, solved rates, inner/outer percentages, captions, and prose.

**F2 — Make the implemented guarantee precise (W2).**

Separate at least these concepts in the manuscript and result records:

1. Structural/theoretical applicability: H1–H4, factorization, product-Markov, local feasibility, exact local-set representation.
2. Numerical optimizer outcome: primal value, dual value, gap, feasibility tolerance, termination status, and whether an objective cut binds.
3. Independent validation: what was checked, in what arithmetic, and whether it establishes feasibility, a bound, or optimality.
4. Unresolved or heuristic status: approximate hull decisions, empirical hypothesis checks, and endpoints with no usable re-solve.

Keep the exact-arithmetic theorems as mathematical statements. In the experiments, use “numerically certified to the stated solver tolerances” unless a stronger verified certificate is actually available. Do not describe a 1e-4 gap as equality, or a small row-polytope error as a uniform posterior-error bound.

Repair the forensic classifications:

- A verified feasible point establishes an attainable value and one side of an optimality bracket.
- A valid dual bound establishes the other side.
- Agreement with an incumbent alone is “consistent with an attained value,” not “no feasible point goes beyond.”
- Preserve the four unchecked conditional endpoints and any others without a decisive certificate as unresolved. Do not absorb them into a category described as fully explained.
- Re-score references outside the nominal tolerance using the corrected bracket or an explicit unresolved status.

Treat the three random product-Markov checks as empirical tests. Reserve certified positive status for the DAG shortcut or another sound symbolic/graphical implication test. An empirical pass becomes unknown for theorem-based guarantee transfer; a numerical failure should retain its witness and residual information.

For CVE cuts, show results with and without cut-dependent certificates, including the number of binding cuts. The main uncut reference should remain distinct. The fixed 1e-6 padding is an engineering choice without the claimed uniform error guarantee. Either validate the outward bound used in each cut, or label cut-dependent numerical results accordingly and do not treat them as independent validation of CVE.

Two defensible implementation paths are available:

- **Numerical-results path:** accurately limit claims to the ideal algorithms and numerically validated implementations; expose tolerance sensitivity, unresolved cases, and heuristic geometry decisions.
- **Stronger certificate path:** use validated outward local bounds/polytopes and conservative pruning, and validate the relevant optimization bounds. Rational primal checking alone is insufficient to certify a global optimum. If retaining a claim of rigorous implemented outer bounds, this stronger path is required.

**Completion checks:** an audit can reconstruct why each endpoint has its label. No random hypothesis test is treated as proof. No unresolved endpoint is described as globally resolved. Rerun selected discrepant endpoints and a small near-zero-evidence suite, including the delta example in W2. Report both uncut and cut-dependent results. Any asserted numerical error bound has a derivation or an explicit empirical qualification.

**F3 — Correct the impossible-evidence exception (W3).**

Amend the outer-bound clause of Theorem 1 and its appendix restatement to distinguish marginal and conditional queries. A suitable conditional statement is:

“If H4 and the first half of H3 hold, and upper P_LCN(e)>0, the conditional values are outer bounds.”

Keep full H1–H4 exactness and the empty-positive-evidence-set conclusion unchanged. Update the corresponding projection-only proof, SCIP/relaxation remarks, summaries, and guarantee labels. A relaxed program's feasible positive-evidence point does not establish that the original LCN admits the evidence.

Add the four-atom example from REVIEW_GPT.md to the appendix or an accompanying regression: true LCN answer [0,1] under the chosen impossible-evidence convention; relaxed answer [1/2,1/2]. Explain that this is a convention-sensitive limit of the outer-bound statement, not a failure of the full exact formulation.

**Completion checks:** analytically establish P(U)=0 from the original constraints and LMC; verify both witness distributions exactly; verify the relaxed program's [1/2,1/2] value. Search all conditional outer-bound claims for the positive-upper-evidence qualification. When evidence feasibility is unknown on a relaxed route, the software must not silently claim the excluded case is covered.

**F4 — Align every summary with the actual assumptions (W4).**

Revise the abstract, contribution paragraphs, experimental method descriptions, headlines, and conclusion using the same distinctions:

- CJT has an exact formulation under H1–H4; the experimental implementation supplies numerical optimizer outcomes.
- The variable count is O(n 2^(w+1)), where w is the width of the constructed junction tree.
- Tree construction, hosting/widening, and evidence augmentation can increase w. No polynomial global-solving-time guarantee follows.
- Compilation yields an outer model when the LCN factorizes, with the conditional-query qualification from F3 where relevant.
- Invoking Proposition 2's exact-compilation guarantee requires verifying all its hypotheses, including exact local sets. They are sufficient conditions, not necessary conditions for every exact instance; family realizability alone is insufficient for the general guarantee.
- CVE is exact for the ideal compiled strong extension, IVBP is exact on the stated polytree regime, and CDVE/CVE_epsilon remain inner approximations there.

Suggested compact replacement language:

“CJT uses O(n 2^(w+1)) cluster-marginal variables, with w the width of the constructed junction tree, and is exact under checkable sufficient structural conditions. The compiled strong extension contains the LCN distribution set when the LCN factorizes; the two have equal query bounds under additional sufficient conditions including family realizability.”

For empirical statements, append the numerical tolerance qualification and name the evaluated subset where reference coverage is incomplete.

Replace “not certified to factorize” by “factorization status unknown” where appropriate. Use the mathematical counterexample, rather than empirical misses in an unknown group, to establish that the assumption cannot be dropped.

**Completion checks:** a claim-to-assumption table maps every abstract/introduction/conclusion claim to its theorem and empirical support. None of those passages implies exact CDVE or loopy IVBP. No statement identifies constructed width with optimal graph treewidth without justification.

**F5 — Patch the local proof gaps without overstating their impact (W5).**

1. Extend the projective-image lemma to separately affine maps on the relevant convex domains, preserving nonnegativity and the positive-mass restriction. Its convex-combination proof still works. Alternatively, treat the complete CPT as one argument. Restrict homogeneity and zero-input claims to incoming messages.
2. State the CJT size theorem for the described construction. Count ordered atomwise assertions and residual LMC assertions separately. Use the safe bound n+|Lambda| <= 2n unless a proof supports n. Retain the asymptotic O(n 2^w) result and state the relaxed-route count separately.
3. Replace the claim that redundant scale inequalities bound the Charnes–Cooper feasible region with the narrower explanation that explicit constraints can improve solver propagation. Only introduce an upper bound on r when a positive lower bound on P(e) has been established.
4. Give an analytic justification for a nonpolytope claim or remove it. Explain the marginal-sentence counterexample as loss of coupling between separately projected rows. Align IVBP precision descriptions, the forest case in its proof, and the signs of the Dinkelbach residual for minimization.

**Completion checks:** each proof uses the corrected hypotheses; theorem dependencies and main-text summaries match. Check assertion counts on examples with both ordered rows and residuals, but use a proof for the general count. Add targeted mathematical regressions only where they test a substantive behavior or edge case, rather than tests that merely mirror the revised wording.

**F6 — Rebuild the evaluation population independently of CJT success (W6).**

Construct the evaluation universe from the benchmark/run manifest, requested queries, evidence assignments, and a documented consistency policy. Deduplicate using an explicit model identity/isomorphism policy before consulting solver outcomes. Report proven-inconsistent cases separately; retain unknown-consistency cases unless a scientifically justified exclusion policy says otherwise.

Do not create class metadata only from reference records with marginals. For every planned instance–evidence–method combination, record attempted, not run, failed, partial, complete, and unsupported outcomes independently of reference availability.

For each accuracy table or figure, expose at least:

- Planned and retained instance/evidence/query counts.
- Reference endpoints available and their certificate class.
- Method endpoints returned and valid.
- Endpoints actually scored, including their lower/upper split.
- Solved rates over the full eligible attempted population.

Recompute comparisons in three complementary forms:

1. Per-method accuracy with explicit availability counts, to describe what the method returned.
2. Paired comparisons on common valid method/reference endpoints, to compare methods on the same tasks.
3. Reference-bracket error ranges for other endpoints where justified numerical brackets exist; leave cases without valid brackets explicitly unknown.

For the evidence figure, show the current changing-support result with coverage, plus a fixed-support sensitivity analysis restricted to queries evaluable at every displayed level and never observed themselves. Report how small that intersection becomes. If it is too small to support a robust conclusion, state that limitation and add a modest independently checkable conditional suite.

Useful independent checks include tiny DAG credal networks with enumerated vertex products, LP cases with independently checked solutions, and analytic compound examples. Agreement between implementations sharing a compiler or pruning routine is useful but not fully independent evidence.

**Completion checks:** adding a reference crash with no marginals changes missing-reference counts but cannot remove the task from the evaluation denominator. The omitted Healthcare/Emergency/Operations cases cited in the review are represented. All methods have reconcilable attempted/solved/valid/scored counts. Conditional conclusions are restricted to the support actually evaluated.

**F7 — Recompute uncertainty with the correct sampling unit (W7).**

Change the pooled-evidence bootstrap to sample base LCN identities, carrying all associated evidence assignments and query endpoints together. Use the same sampled base identities across methods in paired comparisons. Decide explicitly how renamed equivalents, shared generator seeds, and nested non-realizable variants are grouped; at minimum report sensitivity to grouping variants by their shared base.

Choose and name the estimand. Endpoint-weighted MAE is defensible, but larger models then contribute more; instance-weighted MAE answers a different question. Reporting both is useful when size distributions vary materially.

Return the actual 2.5th and 97.5th percentile values from the bootstrap and render an asymmetric interval when needed. Do not recenter their half-width on the empirical mean and call it the percentile interval.

Retain base-instance pairing in the evidence Wilcoxon analysis. State the tie rule and whether the collection of hypothesis tests is confirmatory or exploratory; use an appropriate multiple-testing treatment for confirmatory claims.

**Completion checks:** repeated evidence assignments from one base remain in one resampling cluster. A deliberately skewed example renders the computed asymmetric percentile limits exactly. Recompute tables and significance prose after F1/F6, and report material changes rather than preserving earlier rankings by wording.

**F8 — Publish a complete, reproducible result snapshot (W8).**

Locate and include the k=7,8 and k=9,10 raw records, offline compilation records, generator parameters, software/solver versions, and run provenance used for the current width results. If they cannot be recovered, remove or mark those claims unverified until rerun; do not reconstruct raw observations from the summary tables.

Update data/README.md to list all macro files and all three artifact generators, including make_tw_sweep_artifacts.py. Provide one documented entry point that unpacks the intended snapshot and generates the reported tables, figures, and macros. State which resources need licensed/optional solvers and which artifact steps need no solver.

Add a manifest with checksums, expected record counts, model identities, evidence identifiers, and exclusions. Make missing expected sets fail the reproduction check visibly rather than quietly yielding incomplete figures.

**Completion checks:** from a clean temporary extraction, regenerate the full artifact set without reading the author's unrelated local result directories. Compare numerical table/CSV/macro contents; document any nonsemantic PDF metadata differences. Every reported width and timing has a traceable record. The source and final PDF agree.

**F9 — Support the runtime interpretation and isolate compiler overhead (W9).**

Replace “about half of its cost” with the directly supported observation that ordered rows increase the number of solved joint instances. If a cost decomposition is desired, collect paired formulation-build time, solve time, variables, linear rows, bilinear rows, and termination status on the same instances. Handle censored runs explicitly instead of treating solved counts as additive runtime components.

For dense binary family-realizable instances, implement or evaluate a direct row-interval extraction path where equivalence to the generic local program can be established. Intersect all applicable row restrictions correctly; retain generic compilation for cases that do not meet the fast-path assumptions.

Report end-to-end runtime, compilation/runtime breakdown, and inference after a shared precompiled model. Continue to include compilation in the primary practical comparison. Distinguish the exponential number of parent configurations from avoidable overhead in solving generic LPs for already explicit row intervals.

Use the existing dense-DAG and nonconvex classes to show how width and bilinear-row count relate to certification. A small matched analysis is preferable to expanding the grid without a specific hypothesis.

**Completion checks:** direct-extraction intervals agree with generic LP results on covered cases and agree exactly on rational toy examples. The updated width discussion distinguishes input-size, compiler, potential-growth, and solver limitations. Any speed claim states its workload and whether compilation is included.

**F10 — Make the application claim accurate and the LCN-specific value visible (W10).**

Rename the generated domains “application-inspired synthetic chain graphs” in the main paper. Describe BN-derived benchmarks separately. Explain how interval widths, logical constraints, component sizes, and consistency were chosen, and retain the disclosed deduplication of renamed models.

Audit and disclose every excluded benchmark family and its rationale. In particular, the code attributes exclusion of the archived Supreme Court models to widespread compound-node enumeration failures. Verify that failure count and include the set as a failure/stress analysis if the paper retains broad compound-network scalability claims, or explicitly delimit the scope. Do not remove a hard attempted class from the narrative solely because the methods fail on it.

Add a compact analysis of cases where ordinary family-row inference loses information: non-realizable sentences or compound LMC constraints for which CJT is structurally exact. Show a concrete logical constraint, the compilation gap, and CJT's validated result. Quantify how frequently this regime occurs in the reported population.

A grounded case study is optional if the contribution remains about inference algorithms. If added, explain the provenance of the probabilities and the meaningful reasoning query; do not present another renamed random generator as external validation.

**Completion checks:** readers can distinguish generated, BN-derived, and externally grounded models without consulting the appendix. Exclusions and their effect on claimed scope are visible. Claims of practical significance are supported either by the actual case study or by clearly stated structural benchmark evidence.

**F11 — Sharpen novelty and explain CJT operationally (W11).**

Add a compact comparison against the closest cited work:

| Part | Existing machinery to acknowledge | Specific contribution to establish |
|---|---|---|
| CJT | Junction-tree calibration and LCN factorization | LCN cluster formulation, assertion discharge, sufficient exactness checks, and evidence treatment |
| Compilation | Credal-network local sets and strong extensions | LCN inclusion conditions and family-realizability/exactness analysis |
| CVE/CVE_epsilon | Credal elimination and the existing approximation scheme | Precisely identify the adaptation, representation, and proof obligations |
| IVBP | 2U and set-valued propagation | Precisely identify treatment of compound nodes, evidence, and full message hulls |
| CDVE | ApproxLP-style coordinate optimization | Precisely identify the VE implementation, family steps, and restart evaluation |

Verify these distinctions against the cited sources before retaining “first” claims. An exhaustive survey is unnecessary, but the strongest priority claims need a precisely defined scope.

In the main paper, show the CJT steps: build candidates; host sentences; discharge assertions; check structural conditions; augment for query/evidence; solve; report the applicable guarantee and numerical status. Annotate the running example with a separator-entailed assertion and one explicitly imposed independence. Explain H3 as a semantic sufficient condition supported by finite checks for the accepted construction.

**Completion checks:** a reviewer can identify the new contributions and reconstruct the main algorithm from the main paper. Prior algorithms are credited as such. The compact explanation does not remove essential assumptions to save space.

**F12 — Complete the final presentation pass (W12).**

Define g_s at first use, correct the identified typographical errors, align IVBP tolerance descriptions, and make algorithm complexity units comparable. Show sufficient numerical precision around the certification threshold; use “below the displayed precision” instead of equating 0.000 with zero.

Improve figure coverage labels and table denominators after the statistical rebuild. Reconcile the “up to 64 atoms” application description with the generated class maxima. Replace the generic software statement with the artifact entry point and provenance summary. Rebuild the current source, inspect warnings and references, and check the actual ICML 2027 submission rules rather than assuming a page limit.

**Completion checks:** theorem/appendix references resolve; captions agree with the aggregation code; every displayed number is generated from the final snapshot; the PDF corresponds to the submitted source; and the abstract makes no stronger claim than the corrected theory and evidence support.

**Minimum evidence needed before resubmission**

Under the revised scope, the repaired CN-MC comparison is excluded. Targeted unresolved/discrepant endpoints are removed from reference scoring unless the existing audit supports retention. Further solver reruns and an independent conditional-query stress suite would strengthen the empirical evidence, but are not claimed as completed here. Population and bootstrap corrections use reanalysis of the archived attempts. Additional treewidth records and their packaging remain with the author.

The revised review should be able to answer four questions without ambiguity: Are all scored outputs valid? What exactly does each certificate establish? Which population supports each empirical claim? Can the supplied snapshot reproduce it? Once those questions are settled, the paper can make a substantially stronger case for its central CJT contribution.

**Final validation**

- The combined analysis/reference-audit/harness run passed 115 tests. The focused theory, inference-safeguard, reference-audit, and artifact-analysis run passed 38 tests (the two runs overlap). After extending the audit populations to all retained methods, the 19 analysis/reference-audit regressions passed again.
- Earlier targeted compiler/realizability and CVE/CJT regression runs also passed. No full experimental solver grid was rerun; all published timings remain historical observations.
- Both artifact generators completed. Audit CSVs include CVEε in common/fixed-support comparisons and all retained exact/CJT variants in population accounting.
- latexmk rebuilt main.pdf with synchronized source locations. No unresolved references/citations, overfull boxes, or oversized floats remain. The main algorithm/summary tables and representative appendix confidence-interval, per-class, and stress tables were visually inspected. Ordinary font/bookmark/float-placement warnings remain.
- Every active generated input was checked for excluded L2U/CN-MC entries. Dedicated treewidth assets are unchanged, and the treewidth-sweep subsection and separate width paragraph match the pre-revision snapshot byte-for-byte.
- git diff --check passes.
