**Remaining correction plan after the second review — 9 December 2026**

This plan addresses R2.1–R2.8 in the current REVIEW_GPT.md. It replaces the earlier active plan; that plan and its implementation history are preserved in FIXES_GPT_ROUND1.md. These second-round recommendations have **not** been implemented during the review.

Scope remains theory, analysis, and tables. Keep ARIEL and the previous full-joint methods; keep L2U/CN-MC excluded. Leave the dedicated treewidth sweep and remote results alone. The necessary corrections below can principally use existing records; a new full solver grid is not required.

| Priority | Review issue | Concrete correction |
|---|---|---|
| P0 | R2.1 | Replace exact-feasibility claims with accurately labeled rational residual checks at tolerance |
| P0 | R2.2 | Recompute cut/uncut comparisons on matched attempted tasks and expose each denominator |
| P0 | R2.3 | Separate applied-cut dependence from binding status and independent uncut certification |
| P1 | R2.4 | Add consistency/existence conditions to compilation bound transfer |
| P1 | R2.5 | Put the existing support-sensitivity results and sample sizes into a compact appendix table |
| P1 | R2.6 | State the measured implementation versions and identify unmeasured code changes |
| P1/P2 | R2.7 | Finish the component definition, proof boundary case, and complexity bookkeeping |
| P2 | R2.8 | Improve the main accuracy summary and qualify the broad speed statement |

P0 here means a claim should be corrected before the corresponding result is relied on. It does not mean the entire experiment archive or the central CJT theorem must be discarded.

**1. Correct the forensic certificate taxonomy (R2.1).**

Relevant files: lcn/inference/utils/global_solvers.py, make_artifacts.py, main.tex, and tests/test_icml_reference_audit.py.

- Preserve rational evaluation of constraint residuals, but label it as a residual check. Record the check tolerance, maximum residual, checked-row count, skipped-row count, and the coefficient representation being checked.
- Replace or clarify exact_primal_checked: zero violations above 1e-9 means a numerical residual check passed. It is not an exact-feasibility predicate. An independent exact-feasibility flag must require a zero-residual, fully checked witness or a separately justified feasible reconstruction.
- Label forensic categories as numerical agreement, numerical bracket compatibility, or unresolved. Retain the distinction between an incumbent and a dual; neither is upgraded to a proof by a tolerance check.
- Replace “establishes primal feasibility” and “establishes attainability” in the relevant paragraphs with the demonstrated statement: residuals evaluated rationally and no larger than the stated tolerance. Explain that associated brackets inherit numerical assumptions.
- Retain the current conservative reference exclusions unless a new, explicitly documented numerical retention rule changes them. Do not silently drop every reference merely by changing a helper name, or pretend that the present checks meet a zero-residual rule.

Completion checks: a one-variable equality violated by 5e-10 passes a 1e-9 residual check but is not marked exactly feasible. An exactly feasible rational example receives the stronger flag. Missing checks and skipped rows never count as independently verified. The manuscript and CSV labels match the implemented rule. The audit reports how many references are numerical and how many, if any, have independently feasible witnesses.

**2. Repair cut comparisons and provenance together (R2.2–R2.3).**

Relevant files: make_class_artifacts.py functions table_cert, _rate, analysis_audits and prose_numbers; main.tex certification/evidence sections; class-cert.tex and the generated cut-sensitivity CSV.

- Construct matched task keys from the intersection of recorded cut and uncut attempts, including evidence identity. Compute both success rates on that same intersection. Do not turn a missing record into an attempted failure.
- Report numerator/denominator directly for the paired comparison. Keep an additional all-attempted view with separate cut and uncut denominators when useful.
- Use the existing dense-tree result as a regression check: 300 matched tasks, 59 uncut completions, 169 cut completions; 120 extra cut-only tasks, none completed. Dense polytrees: 300 matched, 39 uncut, 170 cut; another 120 cut-only tasks with no completion.
- Track whether an endpoint actually received a cut from its archived cut field or explicit provenance. Merely having the run name cjt_scip_cut does not prove a cut was applied; a failed CVE prepass can leave an uncut solve. Conversely, a nonbinding applied cut remains a dependency.
- Distinguish at least: cut applied, cut binding, cut independently validated outward, and independent uncut solve available. Keep binding as a diagnostic, not a soundness test.
- Reconcile the evidence totals from the current snapshot: 164,308 certified endpoints in cut-run records, 82,770 with an applied cut, of which 78,293 binding and 4,477 nonbinding; 81,538 without a cut. Rename misleading cut_dependent fields or correct their computation. The 86,015 without-binding total is not the no-cut count.
- Regenerate the table, macros, CSVs, and captions together. Refer to numerical solver outcomes for the restricted cut program unless an independent justification permits transfer to the original model.

Completion checks: every paired column has identical task keys; every displayed denominator is reconcilable with the audit CSV; unknown application provenance stays unknown; a nonbinding-cut counterexample is classified as dependent; the no-cut count excludes all 4,477 applied-but-nonbinding endpoints. Confirm that the text reflects the actual matched improvement rather than the previous roughly 40% all-cut-population rate.

**3. Patch compilation boundary conditions (R2.4).**

Relevant locations: main.tex inclusion proposition, appendix inclusion proof, the inference-guarantees proposition, and introductory/concluding transfer claims.

- Keep distribution-set inclusion for any factorizing LCN, including the empty-set case.
- State the marginal bound consequence only for a consistent factorizing LCN.
- State the conditional consequence when there exists p in the original LCN set with p(e)>0. Given consistency, this can also be expressed as positive upper evidence probability. Avoid relying on that wording alone when the empty-model convention assigns [0,1].
- Replace “If the LCN set is empty there is nothing to prove” by a distinction between the set-inclusion statement and the bounds consequence.
- Qualify K_v=F_v for root local sets by feasibility; the infeasible fallback is the simplex.

Completion checks: the isolated-root counterexample P(A)=0, P(A)=1, P(B)=1/2 no longer satisfies the bound-transfer hypotheses. Preserve the existing consistent-but-impossible-evidence counterexample as a distinct case. Full H1–H4 CJT exactness and consistent-model compilation sufficiency should remain unchanged.

**4. Present the sensitivity result, including its restricted support (R2.5).**

Use the already generated common_support.csv and fixed_evidence_support.csv. Add a small appendix table; generate it from those same computations rather than hand-copying numbers.

Suggested columns: panel, comparison/evidence levels, common lower endpoints/base models, common upper endpoints/base models, and paired CVE/ARIEL MAEs. A wider or second panel may show the other retained methods if needed.

The key support counts are:

| Panel | Lower endpoints / base models | Upper endpoints / base models |
|---|---:|---:|
| Dense synthetic, all displayed evidence levels | 45 / 26 | 54 / 34 |
| Realistic, all displayed evidence levels | 70 / 23 | 76 / 25 |

Explain that the CVE/ARIEL ranking reversal persists on those fixed queries but does not establish broad robustness. The common-support comparison at each evidence setting supports the same reversal across the four realistic classes. Main text needs only a concise statement and table reference. Keep the different concepts of original files, deduplicated base models, evidence tasks, and endpoints distinct.

Completion checks: the table reproduces the CSV intersections exactly; paired MAEs use identical endpoints within each comparison; the small surviving sample is visible beside the result. Do not conflate a common lower-endpoint population with the different upper-endpoint population.

**5. Make implementation provenance explicit (R2.6).**

Add a short statement in Setup or Software/Data identifying the archived measured versions and explaining that the supplied revision additionally contains direct binary-family interval extraction, revised structural checking, and relaxed-conditional safeguards. These revisions are not measurements of runtime or accuracy in the historical grid.

Use actual recorded commit identifiers from the archive documentation; do not guess missing provenance. Include the two main/class artifact commands and distinguish reanalysis of archived outputs from running inference again. Correct data/README.md to say the court models are excluded from headline aggregates but included in the separate stress table.

Completion checks: a reader can identify which code produced the observations and which code regenerates the tables. No main-paper statement implies that the new compiler path's performance was measured in the archived grid. This is a local documentation correction, not a renewed demand to package the deferred sweep.

**6. Finish formal and editorial details (R2.7–R2.8).**

- Define chain components as maximal connected components of the undirected subgraph, including isolated vertices. State that an undirected graph can have multiple components.
- Handle impossible evidence explicitly at the beginning of the FPTAS proof, before selecting an extremizing positive-evidence pair.
- Make the per-node CVE complexity match compound-node read-off: include O(A_Z C d), state a per-atom bound, or justify shared aggregation. Keep bounded-domain FPTAS qualifications intact.
- Specify parent-marginal full support, close the HiGHS parenthesis, and restrict the probability perturbation parameter to 0<delta<=1.
- Qualify the abstract's broad compiled-speed statement. Consider emphasizing dense instances in the main accuracy table or visibly splitting R/D; the existing appendix already supports either choice. Treat that table redesign as editorial, not essential to mathematical correctness.

Completion checks: all theorem restatements agree, no proof assumes an extremizer when the positive-evidence set is empty, and the algorithm table names the scope of its runtime bounds. Inspect the main summary at normal PDF scale after any redesign.

**Suggested execution and final verification**

1. Correct the residual-check taxonomy and paired/cut-dependence analysis first; settle labels and denominators before generating prose.
2. Apply the localized theory edits and their substantive boundary regressions.
3. Add the sensitivity table and measured-version statement.
4. Regenerate affected main/class artifacts from the existing local records, rebuild the PDF, and check the captions, denominators, reference labels, and claim qualifications against the generated values.
5. Run focused analysis/theory regressions and any affected inference tests. Perform a diff/LaTeX/layout check; verify that the dedicated treewidth assets and excluded-baseline decision remain intact.

No full experimental rerun is a prerequisite for these corrections. New exactly feasible witnesses or an independent conditional benchmark would add evidence, but should be reported as additional work only when actually obtained.
