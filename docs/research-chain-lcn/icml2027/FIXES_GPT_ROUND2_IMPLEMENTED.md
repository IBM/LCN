**Implementation plan: four main findings from the second review — 9 December 2026**

This is the active plan requested after the second review. It covers R2.1–R2.4 in REVIEW_GPT.md. The broader second-round recommendations are preserved in FIXES_GPT_ROUND2_FULL.md; earlier implementation history remains in FIXES_GPT_ROUND1.md. Status: implemented and validated.

Use the numerical-results approach already adopted by the paper. Keep ARIEL and the previous full-joint baselines, and keep L2U/CN-MC excluded. Use existing local records; the dedicated treewidth sweep and remote results remain deferred. Additional sensitivity tables, general table redesign, and unrelated formal cleanups are outside this four-issue pass.

**1. Distinguish rational residual checks from exact feasibility (R2.1).**

Affected code: lcn/inference/utils/global_solvers.py:exact_violation; make_artifacts.py:exact_primal_checked, load_forensics, forensic_bracket, audit_reference and classify_forensics; related CJT/forensics documentation. Affected paper text: certification and forensic paragraphs in main.tex, especially the claims of primal feasibility and attainability.

Implementation decisions:

- Keep the existing exact_violation entry point and archived exact_check field readable for compatibility. Clarify their meaning: residuals are evaluated rationally, while acceptance is numerical at a specified tolerance.
- New check results will record the check tolerance, maximum residual, checked/skipped counts, whether any required variable is unset, and the coefficient representation. Derive a zero-residual flag from the exact Fraction result before conversion to float; a rounded float equal to zero is insufficient.
- Distinguish a residual check passing tolerance from zero residual for the encoded polynomial model. The latter still concerns the model's encoded coefficients; it does not by itself certify the nominal decimal-input problem or a global optimum. Do not introduce a generic exact-original-feasibility flag without an independently justified witness.
- Replace the misleading exact_primal_checked predicate with an explicitly numerical residual-check predicate. A usable checked incumbent requires a finite primal, a complete check, finite nonnegative residual, and a satisfied threshold. Missing or skipped checks remain unknown/unusable for checked-incumbent purposes.
- For the known historical forensic format, read the archived max_violation and document the checker default of 1e-9 as inherited metadata. This is distinct from SCIP's feasibility setting, which sometimes changed to 1e-8. Record whether the tolerance was explicit or inherited. Do not infer a tolerance for an unfamiliar record format.
- Rename the private forensic success category to make numerical agreement explicit. A passing residual check plus a numerical solver certificate may still support a numerical reference or bracket under the stated policy; it does not establish exact attainability or validate a dual.
- Preserve existing raw records, run statuses, and timings. Recompute the audit using the clarified numerical rule and compare endpoint IDs against the current exclusion set. The expected baseline is 542 exclusions over 93 instance–evidence pairs; investigate and document any change rather than forcing this count.
- Replace claims that exact checking establishes primal feasibility or attainability with the demonstrated statement: rationally evaluated residuals within the stated tolerance. Update generated forensic labels/macros and helper documentation consistently. Add a small forensic-check audit CSV recording the per-endpoint residual classification, tolerance source, and availability of a numerical certificate.

Acceptance checks:

1. An equality with residual 5e-10 passes a 1e-9 numerical check but fails the zero-residual classification.
2. An exactly feasible rational fixture receives zero-residual status for its encoded model; a skipped constraint, unset variable, missing check, or nonfinite residual cannot receive that status.
3. Legacy records without an explicit tolerance use the documented historical rule only when their provenance supports it.
4. The 1,212 selected historical checks with positive residuals are never described as exact feasibility certificates. Numerical reference/bracket treatment is explicit and auditable.
5. Tests continue to distinguish an incumbent from a global exclusion bound, and the archive remains unchanged.

**2. Make cut/uncut comparisons genuinely paired (R2.2).**

Affected code: make_class_artifacts.py:table_cert, analysis_audits, prose_numbers and their rate helpers. Affected outputs: class-cert.tex, numbers_class.tex, a new paired_cut_comparison.csv, and the main/appendix cut-improvement prose and captions.

Implementation decisions:

- Add one shared pairing helper for all tables, CSVs, and numerical prose. Match retained tasks by benchmark/model identity, evidence level, and actual evidence assignment. Verify that paired records request the same atoms. The current generic instance key omits the assignment itself, so do not rely on it without checking evidence equality.
- Form the intersection of actual cut and uncut attempts before consulting success. Keep failed and timed-out attempts in that intersection. A missing record remains not attempted/unknown, not a failure.
- Calculate both completion fractions on the same matched keys. Every improvement claim will use those paired fractions. Keep descriptive all-attempted engine results separate and show each method's own denominator.
- In the certification table, display matched N alongside the uncut and cut completed/N values. Make the no-evidence and prior-exact denominators explicit as well. Use the existing engine table and the new comparison CSV for full-attempt counts and cut-only/uncut-only tasks.
- The comparison CSV will include class, variant, evidence group, matched N, paired completions for each method, each method's total attempts, and counts/completions on unmatched tasks. Tables and prose will consume this shared summary rather than reconstructing rates separately.

Expected reconciliation with the current archive:

| Class | Matched N | Uncut completed | Cut completed | Additional cut-only attempts |
|---|---:|---:|---:|---:|
| Dense trees | 300 | 59 (19.7%) | 169 (56.3%) | 120, none completed |
| Dense polytrees | 300 | 39 (13.0%) | 170 (56.7%) | 120, none completed |

The current roughly 40% cut rates describe the larger 420-attempt populations. Replace them in paired-improvement statements; retain them only where explicitly labeled as all-attempted rates.

Acceptance checks: fixtures with missing attempts, failed attempts, different evidence assignments under the same level, and partial outputs produce the correct intersection and denominators. The paired table, CSV, and macros agree. Verify the archive counts above as integration checks, not hard-coded generator values.

**3. Classify dependence by cut application, independently of binding status (R2.3).**

Affected code: make_class_artifacts.py:analysis_audits and cut-related prose_numbers; CJT solve-record documentation and metadata where needed. Affected outputs: cut_sensitivity.csv and all cut-dependence statements in main.tex.

Implementation decisions:

- Give each reported endpoint separate fields for cut application, cut binding, outward validation of that cut, and availability of an independently certified uncut solve. Binding is a numerical diagnostic only.
- Recover application from the solve/attempt records that supply the reported value or dual. Use explicit provenance and the documented archived cut-field contract. Do not classify by run name alone: a cut-enabled run can finish without applying a cut. If contributing-attempt provenance or the writer's missing-field semantics are uncertain, classify application as unknown rather than independent.
- Every applied, unvalidated cut remains a dependency, including nonbinding cuts. A validated cut can justify transfer under its mathematical hypotheses but still does not make the run independent of CVE. A separately recorded uncut solve is separate supporting evidence.
- Replace the misleading cut_dependent computation with application-based accounting. Report mutually exclusive applied/no-cut/unknown totals, plus binding/nonbinding/unknown-binding breakdowns within applied cuts. If retaining a without-binding count, name it as a diagnostic and never use it as the independent count.
- Preserve the runtime distinction already present in independent_of_cve. Interpret it strictly as independence from CVE's objective cut, not independence from all numerical assumptions.
- State that cut-run solver certificates concern the cut-restricted program; transfer to the original program requires a valid cut. Keep all such outcomes separate from the primary uncut accuracy reference.

Expected reconciliation for currently audited evidence endpoints:

| Category | Count |
|---|---:|
| Numerically certified endpoints in cut-run records | 164,308 |
| Applied cut | 82,770 |
| Applied and marked binding | 78,293 |
| Applied and marked nonbinding | 4,477 |
| No cut applied, under the known archive schema | 81,538 |

The previous without-binding total of 86,015 includes 4,477 cut-dependent endpoints. These counts are archive checks; compute them from records and flag unexplained discrepancies.

Acceptance checks: a nonbinding applied cut is dependent; a failed prepass that adds no cut is classified as no-cut when provenance establishes that fact; unknown provenance is not independent; application checks use presence/value semantics rather than truthiness. Include the discrete feasible-objective example {0, 0.5} with invalid lower cut 0.1: its nonbinding optimum 0.5 must not be treated as an independent certificate. Totals reconcile without double-counting retry records.

**4. Correct compilation bound transfer at empty model sets (R2.4).**

Affected manuscript statements: main inclusion proposition, appendix restatement and proof, inference-guarantees proposition, introductory/concluding outer-bound summaries, and the root local-set identity. Related test: tests/test_icml_theory_regressions.py.

Use these precise distinctions:

- **Set inclusion:** for any factorizing LCN, including an inconsistent one, D_LCN is contained in P_SE and hence D_SE.
- **Marginal bounds:** if the LCN is also consistent, optimization over the larger compiled set yields outer marginal bounds.
- **Conditional bounds:** require the original positive-evidence set {p in D_LCN : p(e)>0} to be nonempty. Once consistency is explicit, positive upper LCN evidence probability is an equivalent shorthand. It is unsafe on its own under the convention that an empty model gives [0,1].

Split the inclusion proof's empty-set case: the set inclusion is trivial, while the bound consequences require their additional hypotheses. Qualify the identity K_v=F_v at a root by feasibility, since the infeasible fallback is the simplex. Propagate the qualifiers through all applicable summaries. Full CJT exactness already assumes consistency; retain that theorem and its established impossible-evidence exception.

Acceptance checks: add an exact-rational regression for isolated roots with P(A)=0, P(A)=1, P(B)=1/2. The original set is empty and its stipulated B interval is [0,1], whereas compilation gives [1/2,1/2]; this example must fall outside the amended bound-transfer hypotheses. Keep the distinct consistent-but-impossible-evidence regression. Check the statements for a nonempty model with possible evidence and ensure the ordinary inclusion argument is unchanged. This is a theorem-scope correction, not a new expensive consistency check in every runtime call.

**Execution order and deliverables**

1. Implement the numerical residual classification and archive compatibility, then its focused regressions.
2. Implement cut provenance and the shared paired-comparison summary together; validate them on small fixtures and the archived counts.
3. Apply the compilation hypothesis/proof corrections and their rational counterexample check.
4. Regenerate the main/class audit CSVs, affected tables and macros from local records. Update all connected captions and numerical prose using those generated values.
5. Run the theory, reference-audit, artifact-analysis, and affected inference-safeguard/harness tests. Build main.pdf with latexmk; check references, table layout, and git diff --check. Compare protected treewidth-source/asset checksums and confirm the baseline lists are unchanged.

Deliverables: corrected analysis/check metadata and tests; corrected main.tex and PDF; paired_cut_comparison.csv; revised cut_sensitivity.csv and forensic-check audit; regenerated certification table/macros; and an implementation-status update here documenting any changed reference exclusions or unexpected archive counts.

No full solver-grid rerun or remote data retrieval was performed. The dedicated treewidth sweep remains unchanged.


**Implementation record — 9 December 2026**

All four planned changes are implemented in the manuscript, analysis and focused regressions.

- **R2.1:** `exact_violation` keeps its compatibility name but now records the checker schema, numerical tolerance, exact rational residual, completeness, skipped rows/bounds and unset/nonfinite variables. Zero residual is classified before float conversion and is scoped to the encoded model. The numerical forensic policy recognizes only the documented historical writer when inheriting its 1e-9 checker threshold, independently of SCIP's feasibility setting. The manuscript and generated labels distinguish numerical agreement from exact feasibility. `forensic_check_audit.csv` records this classification.
- **R2.2:** A shared task intersection drives `class-cert.tex`, `paired_cut_comparison.csv` and numerical prose. Actual evidence and requested atoms are checked before statuses. Failed attempts remain in the matched denominator; missing or mismatched attempts remain unmatched. The certification table gives completed/attempted counts, with explicit matched N and separate no-evidence denominators for CJT and the prior exact method.
- **R2.3:** Cut provenance is shared between the audit and analyzer. Applied/no-cut/unknown categories are separate from binding and validation. New runtime records explicitly state cut application. `--distrust-cuts` rejects all applied or unknown cuts for both certificates and brackets. Merging a resolved endpoint preserves the replacement solve's full metadata, preventing stale cut provenance. Every applied cut remains dependent in the paper, including nonbinding cuts.
- **R2.4:** The main and appendix propositions retain unconditional set inclusion for factorizing LCNs, but require consistency for marginal bound transfer and an original positive-evidence member for conditional transfer. The proof handles the empty-set case explicitly, the root local-set identity requires feasibility, and an isolated-root inconsistency example demonstrates why the extra hypothesis is necessary.

Archive reconciliation:

| Check | Regenerated analysis |
|---|---|
| Dense trees, matched evidence tasks | 59/300 uncut; 169/300 with CVE assistance; 120 additional cut-only attempts, none completed |
| Dense polytrees, matched evidence tasks | 39/300 uncut; 170/300 with CVE assistance; 120 additional cut-only attempts, none completed |
| Main-class cut-run certified evidence endpoints | 164,308 total; 82,770 applied; 81,538 no cut; 0 unknown |
| Applied-cut binding diagnostic | 78,293 binding; 4,477 nonbinding |
| Reference exclusions | 542 endpoints across 93 instance–evidence pairs; exact same endpoint IDs as before |
| Selected forensic checks | 1,644 total; 1,525 pass the numerical residual check; 94 above tolerance; 25 unknown |
| Eligible forensic numerical-reference checks | 1,212; all have positive residuals; none establish exact encoded feasibility |

Validation: the integrated theory, reference-audit, artifact-analysis, inference-safeguard and harness suite plus the existing residual-point regression passed **168 tests**. The new residual-checker file passed **9 additional tests**, including positive residual within tolerance, exact encoded zero, skipped/unset/nonfinite data, variable bounds and float underflow. The protected five treewidth assets and both protected source passages match the pre-change snapshot. Both artifact generators completed successfully using local archived results. The final generated audit reproduces the counts above and the exact previous exclusion-ID set. The regenerated class accuracy tables are unchanged; the certification table, pairing/cut audits and their numerical macros contain the intended changes.


The final `latexmk` build succeeded (83-page `main.pdf`), with no unresolved references/citations, overfull boxes or oversized floats. The certification/engine tables and revised forensic/evidence passages were rendered and visually inspected. Existing font-substitution warnings remain. All 33 active generated table/macro inputs exclude L2U and CN-MC; ARIEL and the previous full-joint Exact baseline remain. Final protected-asset/source comparisons and `git diff --check` passed.

Validation commands:

```sh
.venv/bin/python -m pytest -q tests/test_icml_artifact_analysis.py tests/test_icml_inference_safeguards.py tests/test_icml_reference_audit.py tests/test_icml_theory_regressions.py tests/test_harness.py tests/test_revision_additions.py::test_exact_violation_measures_the_point
.venv/bin/python -m pytest -q tests/test_icml_residual_checks.py
MPLCONFIGDIR=/private/tmp/icml-gpt-mpl XDG_CACHE_HOME=/private/tmp/icml-gpt-cache .venv/bin/python docs/research-chain-lcn/icml2027/make_artifacts.py --output-dir /private/tmp/icml-gpt-four-fixes-artifacts
MPLCONFIGDIR=/private/tmp/icml-gpt-mpl XDG_CACHE_HOME=/private/tmp/icml-gpt-cache .venv/bin/python docs/research-chain-lcn/icml2027/make_class_artifacts.py --output-dir /private/tmp/icml-gpt-four-fixes-artifacts
# From docs/research-chain-lcn/icml2027:
/Library/TeX/texbin/latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error main.tex
```

The numerical reference remains subject to the stated solver and residual tolerances. This pass corrects those claims and their analysis; it does not construct exact dual certificates or rerun the solver grid. Recommendations beyond R2.1–R2.4 remain outside this implementation pass.
